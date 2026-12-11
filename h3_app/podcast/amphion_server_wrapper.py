"""H3 runtime wrapper around `amphionlive1.batched_server` adding Thinker sampling & anti-repetition penalties.

Upstream `AmphionLive-1.0` (`amphionlive1.batched_thinker.BatchedThinker`) hardcodes greedy
`logits.argmax(-1)` inside its CUDA graph with zero temperature, zero top-p/top-k sampling, and
zero repetition penalty. That works for human-vs-assistant QA calls (where the human injects fresh
prompts every turn), but causes two cross-wired AI podcast hosts to collapse into deterministic
greedy repetition loops regardless of prompt engineering.

This launcher patches `BatchedThinker` at startup (without modifying the upstream checkout):
  - All 32 Transformer / DeltaNet / Attention layers stay 100% inside the captured CUDA graph.
  - Control decisions (`<|pad|>`, `<|im_start|>`, `<|im_end|>`, `<tool_call>`, listening slots,
    and forced header tokens) stay 100% faithful to upstream turn-taking and yield heads.
  - Whenever an active reply row emits a spoken content token, logits are re-evaluated from the
    returned `hidden` state (~0.15 ms for 1-8 rows), then decoded with:
      * Repetition penalty (`H3_AMPHION_REPETITION_PENALTY`, default `1.15`)
      * Frequency penalty (`H3_AMPHION_FREQUENCY_PENALTY`, default `0.18`)
      * Exact n-gram blocking (`H3_AMPHION_NO_REPEAT_NGRAM`, default `5`) over the last 512 tokens
      * Temperature / Top-K / Top-P nucleus sampling (`0.72` / `40` / `0.90`)
"""

from __future__ import annotations

from collections import Counter, deque
import math
import os
import sys
from typing import Any


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class ThinkerSamplingConfig:
    """Sampling & anti-repetition parameters applied to AmphionLive Thinker content tokens."""

    def __init__(
        self,
        *,
        temperature: float = 0.72,
        top_k: int = 40,
        top_p: float = 0.90,
        repetition_penalty: float = 1.15,
        frequency_penalty: float = 0.18,
        no_repeat_ngram_size: int = 5,
        history_window: int = 512,
        penalty_window: int = 384,
    ) -> None:
        self.temperature = max(0.0, float(temperature))
        self.top_k = max(0, int(top_k))
        self.top_p = max(0.05, min(1.0, float(top_p)))
        self.repetition_penalty = max(1.0, float(repetition_penalty))
        self.frequency_penalty = max(0.0, float(frequency_penalty))
        self.no_repeat_ngram_size = max(0, int(no_repeat_ngram_size))
        self.history_window = max(32, int(history_window))
        self.penalty_window = max(32, min(self.history_window, int(penalty_window)))

    @classmethod
    def from_env(cls) -> "ThinkerSamplingConfig":
        return cls(
            temperature=_env_float("H3_AMPHION_TEMPERATURE", 0.72),
            top_k=_env_int("H3_AMPHION_TOP_K", 40),
            top_p=_env_float("H3_AMPHION_TOP_P", 0.90),
            repetition_penalty=_env_float("H3_AMPHION_REPETITION_PENALTY", 1.15),
            frequency_penalty=_env_float("H3_AMPHION_FREQUENCY_PENALTY", 0.18),
            no_repeat_ngram_size=_env_int("H3_AMPHION_NO_REPEAT_NGRAM", 5),
        )

    @property
    def enabled(self) -> bool:
        return (
            self.temperature > 0.0
            or self.repetition_penalty > 1.0
            or self.frequency_penalty > 0.0
            or self.no_repeat_ngram_size >= 2
        )


def _banned_ngram_tokens(history: list[int], ngram_size: int) -> set[int]:
    """Return all token IDs that would complete a repeated `ngram_size`-gram ending at `history`."""
    if ngram_size < 2 or len(history) < ngram_size:
        return set()
    prefix_len = ngram_size - 1
    prefix = history[-prefix_len:]
    banned: set[int] = set()
    limit = len(history) - ngram_size + 1
    for i in range(limit):
        if history[i : i + prefix_len] == prefix:
            banned.add(history[i + prefix_len])
    return banned


def sample_content_token(
    logits_1d: Any,
    *,
    history: list[int],
    control_ids: set[int],
    fallback_token: int,
    cfg: ThinkerSamplingConfig,
    torch_mod: Any,
) -> int:
    """Apply repetition/frequency penalties, n-gram blocking, and top-k/top-p sampling to a 1-D logit vector."""
    logits = logits_1d.float().clone()
    vocab = int(logits.shape[-1])

    # Mask protocol control tokens so content sampling never emits <|pad|>, <|im_start|>, etc. mid-word.
    valid_controls = [tid for tid in control_ids if 0 <= tid < vocab]
    if valid_controls:
        idx_c = torch_mod.tensor(valid_controls, dtype=torch_mod.long, device=logits.device)
        logits.index_fill_(0, idx_c, float("-inf"))

    # Apply repetition & frequency penalties over recent content tokens.
    recent = history[-cfg.penalty_window :] if history else []
    if recent and (cfg.repetition_penalty > 1.0 or cfg.frequency_penalty > 0.0):
        counts = Counter(tid for tid in recent if 0 <= tid < vocab and tid not in control_ids)
        if counts:
            tids = list(counts.keys())
            idx_r = torch_mod.tensor(tids, dtype=torch_mod.long, device=logits.device)
            vals = logits.index_select(0, idx_r)
            if cfg.repetition_penalty > 1.0:
                rp = float(cfg.repetition_penalty)
                vals = torch_mod.where(vals > 0, vals / rp, vals * rp)
            if cfg.frequency_penalty > 0.0:
                freq = torch_mod.tensor(
                    [min(8, counts[t]) for t in tids],
                    dtype=logits.dtype,
                    device=logits.device,
                )
                vals = vals - float(cfg.frequency_penalty) * freq
            logits.index_copy_(0, idx_r, vals)

    # Hard-block any token that would repeat an exact n-gram from the row's generated history.
    if cfg.no_repeat_ngram_size >= 2 and len(history) >= cfg.no_repeat_ngram_size:
        banned = [tid for tid in _banned_ngram_tokens(history, cfg.no_repeat_ngram_size) if 0 <= tid < vocab]
        if banned:
            idx_b = torch_mod.tensor(banned, dtype=torch_mod.long, device=logits.device)
            cand = logits.clone()
            cand.index_fill_(0, idx_b, float("-inf"))
            if bool(torch_mod.isfinite(cand).any().item()):
                logits = cand

    if not bool(torch_mod.isfinite(logits).any().item()):
        return int(fallback_token)

    if cfg.temperature <= 1e-5:
        return int(logits.argmax(-1).item())

    logits = logits / float(cfg.temperature)

    if cfg.top_k > 0 and cfg.top_k < vocab:
        k = min(int(cfg.top_k), vocab)
        top_vals, top_idx = torch_mod.topk(logits, k)
        probs = torch_mod.softmax(top_vals, dim=-1)
        if cfg.top_p < 1.0:
            cum = torch_mod.cumsum(probs, dim=-1)
            keep = cum <= float(cfg.top_p)
            keep[0] = True
            # Include the first token crossing top_p so nucleus mass >= top_p.
            if k > 1:
                shifted = torch_mod.zeros_like(keep)
                shifted[1:] = cum[:-1] < float(cfg.top_p)
                keep = keep | shifted
            probs = torch_mod.where(keep, probs, torch_mod.zeros_like(probs))
            total = probs.sum()
            if float(total.item()) > 0.0:
                probs = probs / total
            else:
                return int(top_idx[0].item())
        choice = int(torch_mod.multinomial(probs, 1).item())
        return int(top_idx[choice].item())

    probs = torch_mod.softmax(logits, dim=-1)
    if cfg.top_p < 1.0:
        sorted_probs, sorted_idx = torch_mod.sort(probs, descending=True)
        cum = torch_mod.cumsum(sorted_probs, dim=-1)
        keep = cum <= float(cfg.top_p)
        keep[0] = True
        if vocab > 1:
            shifted = torch_mod.zeros_like(keep)
            shifted[1:] = cum[:-1] < float(cfg.top_p)
            keep = keep | shifted
        filtered = torch_mod.where(keep, sorted_probs, torch_mod.zeros_like(sorted_probs))
        total = filtered.sum()
        if float(total.item()) > 0.0:
            filtered = filtered / total
            choice = int(torch_mod.multinomial(filtered, 1).item())
            return int(sorted_idx[choice].item())
        return int(sorted_idx[0].item())

    return int(torch_mod.multinomial(probs, 1).item())


def _collect_control_ids(thinker: Any) -> set[int]:
    ids: set[int] = set()
    model = getattr(thinker, "model", None)
    for attr in ("pad_id", "im_start", "im_end"):
        val = getattr(model, attr, None)
        if val is None:
            val = getattr(thinker, attr, None)
        if isinstance(val, int) and val >= 0:
            ids.add(val)
    tool_ids = getattr(model, "tool_call_ids", None)
    if isinstance(tool_ids, (tuple, list)):
        for tid in tool_ids:
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
    tok = getattr(model, "mimo_tokenizer", None) or getattr(model, "tokenizer", None)
    if tok is not None:
        for tid in getattr(tok, "all_special_ids", ()) or ():
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
    return ids


def patch_batched_thinker_cls(batched_thinker_cls: type, *, cfg: ThinkerSamplingConfig | None = None) -> None:
    """Monkey-patch `BatchedThinker` in place so open reply content tokens use real sampling + anti-repetition."""
    eff_cfg = cfg if cfg is not None else ThinkerSamplingConfig.from_env()
    if not eff_cfg.enabled:
        return
    if getattr(batched_thinker_cls, "_h3_sampling_patched", False):
        return

    import torch

    orig_init = batched_thinker_cls.__init__
    orig_reset_row = batched_thinker_cls.reset_row
    orig_move_row = batched_thinker_cls.move_row
    orig_restore = batched_thinker_cls.restore
    orig_step = batched_thinker_cls.step

    def _ensure_hist(self: Any, r: int) -> deque[int]:
        hists: dict[int, deque[int]] = getattr(self, "_h3_row_hist", None)
        if hists is None:
            hists = {}
            self._h3_row_hist = hists
        dq = hists.get(r)
        if dq is None:
            dq = deque(maxlen=eff_cfg.history_window)
            hists[r] = dq
        return dq

    def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        self._h3_row_hist = {}
        self._h3_control_ids = _collect_control_ids(self)
        self._h3_im_start = getattr(getattr(self, "model", None), "im_start", -1)

    def _patched_reset_row(self: Any, r: int, *args: Any, **kwargs: Any) -> None:
        orig_reset_row(self, r, *args, **kwargs)
        hists = getattr(self, "_h3_row_hist", None)
        if isinstance(hists, dict):
            hists[r] = deque(maxlen=eff_cfg.history_window)

    def _patched_move_row(self: Any, src: int, dst: int) -> None:
        orig_move_row(self, src, dst)
        hists = getattr(self, "_h3_row_hist", None)
        if isinstance(hists, dict):
            hists[dst] = hists.pop(src, deque(maxlen=eff_cfg.history_window))

    def _patched_restore(self: Any, r: int, snap: dict, *args: Any, **kwargs: Any) -> None:
        orig_restore(self, r, snap, *args, **kwargs)
        hists = getattr(self, "_h3_row_hist", None)
        if isinstance(hists, dict):
            hists[r] = deque(maxlen=eff_cfg.history_window)

    @torch.no_grad()
    def _patched_step(self: Any, rows: list[dict], n_rows: int, *, graph: bool | None = None):
        tok_list, alt_list, margin_list, yprob_list, hidden = orig_step(self, rows, n_rows, graph=graph)
        control_ids = getattr(self, "_h3_control_ids", None)
        if control_ids is None:
            control_ids = _collect_control_ids(self)
            self._h3_control_ids = control_ids
        im_start = getattr(self, "_h3_im_start", getattr(getattr(self, "model", None), "im_start", -1))

        # Select only open reply rows emitting a real spoken content token (skip listening, yield,
        # forced header tokens where user is None and bias is finite, and control tokens like <|im_end|>).
        sample_rows: list[int] = []
        for row in rows:
            if row.get("closed") or row.get("yield_in"):
                continue
            if row.get("user") is None and not math.isinf(float(row.get("bias") or 0.0)):
                continue
            if int(row.get("token") or -1) == im_start:
                continue
            r = int(row["row"])
            if 0 <= r < len(tok_list) and int(tok_list[r]) not in control_ids:
                sample_rows.append(r)

        if sample_rows and hidden is not None and hasattr(self, "causal") and hasattr(self.causal, "lm_head"):
            idx = torch.tensor(sample_rows, dtype=torch.long, device=hidden.device)
            sel_hidden = hidden.index_select(0, idx)
            autocast_fn = getattr(self, "_autocast", None)
            if callable(autocast_fn):
                with autocast_fn():
                    logits_batch = self.causal.lm_head(sel_hidden)
            else:
                logits_batch = self.causal.lm_head(sel_hidden)
            for pos_i, r in enumerate(sample_rows):
                hist_dq = _ensure_hist(self, r)
                sampled = sample_content_token(
                    logits_batch[pos_i],
                    history=list(hist_dq),
                    control_ids=control_ids,
                    fallback_token=int(tok_list[r]),
                    cfg=eff_cfg,
                    torch_mod=torch,
                )
                tok_list[r] = sampled
                hist_dq.append(sampled)

        return tok_list, alt_list, margin_list, yprob_list, hidden

    batched_thinker_cls.__init__ = _patched_init
    batched_thinker_cls.reset_row = _patched_reset_row
    batched_thinker_cls.move_row = _patched_move_row
    batched_thinker_cls.restore = _patched_restore
    batched_thinker_cls.step = _patched_step
    batched_thinker_cls._h3_sampling_patched = True


def main() -> None:
    cfg = ThinkerSamplingConfig.from_env()
    from amphionlive1 import batched_server, batched_thinker

    patch_batched_thinker_cls(batched_thinker.BatchedThinker, cfg=cfg)
    print(
        f"[h3-amphion] Thinker sampling active: temp={cfg.temperature:.2f} top_k={cfg.top_k} "
        f"top_p={cfg.top_p:.2f} rep_penalty={cfg.repetition_penalty:.2f} "
        f"freq_penalty={cfg.frequency_penalty:.2f} no_repeat_ngram={cfg.no_repeat_ngram_size}",
        flush=True,
    )
    batched_server.main()


if __name__ == "__main__":
    main()
