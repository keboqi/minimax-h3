"""Zero-host-sync GPU Top-K/Top-P, Semantic RAS, Repetition Penalty, and CFG samplers (`h3_app.serve.kernels.sampling`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

MIN_TEMPERATURE = 1e-5
RAS_WINDOW = 16
RAS_TEMPERATURE = 1.0
RAS_TOP_K = 30
RAS_TOP_P = 0.95
CODEBOOK_TOP_K = 30

_RANK_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_RAS_CONST_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _cached_ranks(device: torch.device, vocab: int) -> torch.Tensor:
    key = (device, vocab)
    hit = _RANK_CACHE.get(key)
    if hit is None:
        hit = torch.arange(vocab, device=device, dtype=torch.int64).unsqueeze(0)
        _RANK_CACHE[key] = hit
    return hit


def _cached_ras_consts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hit = _RAS_CONST_CACHE.get(device)
    if hit is None:
        hit = (
            torch.tensor([RAS_TEMPERATURE], dtype=torch.float32, device=device),
            torch.tensor([RAS_TOP_K], dtype=torch.int64, device=device),
            torch.tensor([RAS_TOP_P], dtype=torch.float32, device=device),
            torch.zeros((1, 1), dtype=torch.int64, device=device),
        )
        _RAS_CONST_CACHE[device] = hit
    return hit


def apply_cfg_logits(cond_logits: torch.Tensor, uncond_logits: torch.Tensor, guidance_scale: float | torch.Tensor) -> torch.Tensor:
    """Combine conditional & unconditional logits (`uncond + scale * (cond - uncond)`)."""
    c = cond_logits.float()
    u = uncond_logits.float()
    if torch.is_tensor(guidance_scale):
        s = guidance_scale.float()
        while s.ndim < c.ndim:
            s = s.unsqueeze(-1)
        return (u + s * (c - u)).to(cond_logits.dtype)
    return (u + float(guidance_scale) * (c - u)).to(cond_logits.dtype)


def apply_audio_codebook_rep_penalty(
    logits: torch.Tensor,
    recent_codes: torch.Tensor,
    penalty: torch.Tensor | float,
) -> torch.Tensor:
    """Apply multiplicative repetition penalty on `logits [B, C, V]` or `[B, V]` from `recent_codes [B, W, C]` or `[B, W]`.

    Negative entries in `recent_codes` (`-1` padding) are ignored without host sync.
    """
    out = logits.float().clone()
    if logits.ndim == 2:
        bsz, vocab = out.shape
        valid = (recent_codes >= 0) & (recent_codes < vocab)
        safe = recent_codes.clamp(0, vocab - 1).long()
        mask = torch.zeros((bsz, vocab), dtype=torch.bool, device=out.device)
        mask.scatter_(1, safe, valid)
        pen = penalty.float().view(bsz, 1) if torch.is_tensor(penalty) else torch.full((bsz, 1), float(penalty), device=out.device)
        pen_mat = torch.where(mask, pen.expand_as(out), torch.ones_like(out))
        return torch.where(out > 0, out / pen_mat, out * pen_mat)

    bsz, n_cb, vocab = out.shape
    rec_t = recent_codes.transpose(1, 2).contiguous()  # [B, C, W]
    if rec_t.shape[1] < n_cb:
        n_apply = rec_t.shape[1]
    else:
        n_apply = n_cb
    valid = (rec_t[:, :n_apply] >= 0) & (rec_t[:, :n_apply] < vocab)
    safe = rec_t[:, :n_apply].clamp(0, vocab - 1).long()
    mask = torch.zeros((bsz, n_apply, vocab), dtype=torch.bool, device=out.device)
    mask.scatter_(2, safe, valid)
    pen = (
        penalty.float().view(bsz, 1, 1)
        if torch.is_tensor(penalty)
        else torch.full((bsz, 1, 1), float(penalty), device=out.device)
    )
    sub = out[:, :n_apply]
    pen_mat = torch.where(mask, pen.expand_as(sub), torch.ones_like(sub))
    out[:, :n_apply] = torch.where(sub > 0, sub / pen_mat, sub * pen_mat)
    return out


def sample_top_k_top_p_gpu(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    keep_top_p_crossing_token: bool = False,
    generator: torch.Generator | None = None,
    exp_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-host-sync CUDA-graphable Gumbel/exponential top-k + top-p sampler."""
    bsz, vocab = logits.shape
    temp_f = temperature.float()
    temp = temp_f.clamp(min=MIN_TEMPERATURE).unsqueeze(-1)
    scaled = logits.float() / temp
    sorted_logits, sorted_ids = torch.sort(scaled, dim=-1, descending=True)
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    dropped = cum_probs > top_p.float().unsqueeze(-1)
    if keep_top_p_crossing_token:
        dropped[:, 1:] = dropped[:, :-1].clone()
    eff_k = torch.where(top_k > 0, top_k, vocab)
    ranks = _cached_ranks(logits.device, vocab)
    dropped = dropped | (ranks >= eff_k.unsqueeze(-1))
    dropped[:, 0] = False
    probs = torch.softmax(sorted_logits.masked_fill(dropped, float("-inf")), dim=-1)
    noise = exp_noise if exp_noise is not None else torch.empty_like(probs).exponential_(1.0, generator=generator)
    greedy = temp_f <= MIN_TEMPERATURE
    _, _, _, zero_idx = _cached_ras_consts(logits.device)
    choice = torch.where(
        greedy.unsqueeze(-1),
        zero_idx.expand(bsz, 1),
        torch.argmax(probs / noise, dim=-1, keepdim=True),
    )
    return torch.gather(sorted_ids, -1, choice).squeeze(-1)


def sample_semantic_ras_gpu(
    audio_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    ras_window: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    *,
    semantic_start_id: int,
    codebook_size: int = 4096,
    generator: torch.Generator | None = None,
    first_noise: torch.Tensor | None = None,
    ras_noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(main_tokens [B], code_0 [B], is_semantic [B])` with Fish Audio's 16-frame RAS window."""
    ras_temp, ras_topk, ras_topp, _ = _cached_ras_consts(audio_logits.device)
    first_idx = sample_top_k_top_p_gpu(
        audio_logits,
        temperature,
        top_k,
        top_p,
        keep_top_p_crossing_token=True,
        generator=generator,
        exp_noise=first_noise,
    )
    first_tokens = candidate_ids[first_idx]
    ras_idx = sample_top_k_top_p_gpu(
        audio_logits,
        ras_temp,
        ras_topk,
        ras_topp,
        keep_top_p_crossing_token=True,
        generator=generator,
        exp_noise=ras_noise,
    )
    ras_tokens = candidate_ids[ras_idx]
    is_first_sem = (first_tokens >= semantic_start_id) & (first_tokens < semantic_start_id + codebook_size)
    is_repeat = (ras_window == first_tokens.unsqueeze(-1)).any(dim=-1)
    main_tokens = torch.where(is_repeat & is_first_sem, ras_tokens, first_tokens)
    is_sem = (main_tokens >= semantic_start_id) & (main_tokens < semantic_start_id + codebook_size)
    code_0 = (main_tokens - semantic_start_id).clamp(0, codebook_size - 1)
    return main_tokens, code_0, is_sem


def sample_next_tokens(
    logits: torch.Tensor,
    *,
    temperatures: list[float],
    top_ks: list[int],
    top_ps: list[float],
    repetition_penalties: list[float] | None = None,
    seen_token_masks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample `[B]` int64 token IDs from `[B, vocab_size]` logits (fast GPU greedy fast-path)."""
    bsz = logits.shape[0]
    if bsz == 0:
        return torch.empty((0,), dtype=torch.long, device=logits.device)

    has_rep = repetition_penalties is not None and any(abs(r - 1.0) > 1e-6 for r in repetition_penalties)
    work = logits.float() if (has_rep or any(t > MIN_TEMPERATURE for t in temperatures)) else logits

    if has_rep and seen_token_masks is not None and repetition_penalties is not None:
        work = work.clone()
        for b, rep in enumerate(repetition_penalties):
            if abs(rep - 1.0) <= 1e-6:
                continue
            mask = seen_token_masks[b]
            if mask.any():
                vals = work[b, mask]
                work[b, mask] = torch.where(vals > 0, vals / float(rep), vals * float(rep))

    if all(t <= MIN_TEMPERATURE for t in temperatures):
        return work.argmax(dim=-1)

    out = torch.empty((bsz,), dtype=torch.long, device=logits.device)
    for b in range(bsz):
        temp = float(temperatures[b])
        if temp <= MIN_TEMPERATURE:
            out[b] = work[b].argmax(dim=-1)
            continue
        row = work[b] / temp
        tk = int(top_ks[b])
        if 0 < tk < row.numel():
            top_vals, top_idx = torch.topk(row, tk)
            tp = float(top_ps[b])
            if 0.0 < tp < 1.0:
                probs = F.softmax(top_vals, dim=-1)
                sorted_probs, order = torch.sort(probs, descending=True)
                csum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs = sorted_probs.masked_fill((csum - sorted_probs) >= tp, 0.0)
                pick = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
                out[b] = top_idx[order[pick]]
            else:
                pick = torch.multinomial(F.softmax(top_vals, dim=-1), num_samples=1).squeeze(-1)
                out[b] = top_idx[pick]
        else:
            probs = F.softmax(row, dim=-1)
            tp = float(top_ps[b])
            if 0.0 < tp < 1.0:
                sorted_probs, order = torch.sort(probs, descending=True)
                csum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs = sorted_probs.masked_fill((csum - sorted_probs) >= tp, 0.0)
                pick = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
                out[b] = order[pick]
            else:
                out[b] = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return out
