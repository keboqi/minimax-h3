"""Zero-host-sync GPU Top-K/Top-P, Semantic RAS, Repetition Penalty, and CFG samplers (`h3_app.serve.kernels.sampling`)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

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


def _as_batch_1d(
    value: torch.Tensor | float | int | Sequence[float] | Sequence[int],
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Coerce a scalar, sequence, or tensor parameter into a `[B]` tensor on `device` without extra copies."""
    if torch.is_tensor(value):
        t = value if (value.device == device and value.dtype == dtype) else value.to(device=device, dtype=dtype)
        if t.ndim == 0:
            return t.expand(bsz)
        return t.reshape(-1)
    if isinstance(value, (int, float)):
        return torch.full((bsz,), value, dtype=dtype, device=device)
    return torch.tensor(list(value), dtype=dtype, device=device)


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
    n_apply = min(rec_t.shape[1], n_cb)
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
    temperature: torch.Tensor | float | Sequence[float],
    top_k: torch.Tensor | int | Sequence[int],
    top_p: torch.Tensor | float | Sequence[float],
    *,
    keep_top_p_crossing_token: bool = False,
    generator: torch.Generator | None = None,
    exp_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-host-sync CUDA-graphable Gumbel/exponential top-k + top-p sampler."""
    bsz, vocab = logits.shape
    dev = logits.device
    temp_f = _as_batch_1d(temperature, bsz, dev, torch.float32)
    top_k_t = _as_batch_1d(top_k, bsz, dev, torch.int64)
    top_p_t = _as_batch_1d(top_p, bsz, dev, torch.float32)

    temp = temp_f.clamp(min=MIN_TEMPERATURE).unsqueeze(-1)
    scaled = logits.float() / temp
    sorted_logits, sorted_ids = torch.sort(scaled, dim=-1, descending=True)
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    dropped = cum_probs > top_p_t.unsqueeze(-1)
    if keep_top_p_crossing_token:
        dropped[:, 1:] = dropped[:, :-1].clone()
    eff_k = torch.where(top_k_t > 0, top_k_t, vocab)
    ranks = _cached_ranks(dev, vocab)
    dropped = dropped | (ranks >= eff_k.unsqueeze(-1))
    dropped[:, 0] = False
    probs = torch.softmax(sorted_logits.masked_fill(dropped, float("-inf")), dim=-1)
    noise = exp_noise if exp_noise is not None else torch.empty_like(probs).exponential_(1.0, generator=generator)
    greedy = temp_f <= MIN_TEMPERATURE
    _, _, _, zero_idx = _cached_ras_consts(dev)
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
    """Sample `[B]` int64 token IDs from `[B, vocab_size]` logits without per-row host syncs."""
    bsz = logits.shape[0]
    if bsz == 0:
        return torch.empty((0,), dtype=torch.long, device=logits.device)

    has_rep = repetition_penalties is not None and any(abs(r - 1.0) > 1e-6 for r in repetition_penalties)
    has_stoch = any(t > MIN_TEMPERATURE for t in temperatures)
    work = logits.float() if (has_rep or has_stoch) else logits

    if has_rep and seen_token_masks is not None and repetition_penalties is not None:
        rep_t = torch.tensor(repetition_penalties, dtype=work.dtype, device=work.device).unsqueeze(-1)
        pen = torch.where(seen_token_masks, rep_t, torch.ones_like(rep_t))
        work = torch.where(work > 0, work / pen, work * pen)

    if not has_stoch:
        return work.argmax(dim=-1)

    # MOSS applies nucleus filtering to the distribution normalized over the top k.
    vocab = work.shape[-1]
    limits = [min(k, vocab) if k > 0 else vocab for k in top_ks]
    width = max(limits)
    values, indices = work.topk(width, dim=-1)
    temp = torch.tensor(temperatures, device=work.device, dtype=torch.float32)[:, None]
    k = torch.tensor(limits, device=work.device)[:, None]
    p = torch.tensor(top_ps, device=work.device, dtype=torch.float32)[:, None]
    scaled = values / temp.clamp_min(MIN_TEMPERATURE)
    scaled.masked_fill_(_cached_ranks(work.device, vocab)[:, :width] >= k, float("-inf"))
    probs = scaled.softmax(dim=-1)
    previous_mass = probs.cumsum(dim=-1) - probs
    probs.masked_fill_((p > 0) & (p < 1) & (previous_mass >= p), 0.0)
    choice = (probs / torch.empty_like(probs).exponential_()).argmax(dim=-1, keepdim=True)
    sampled = indices.gather(1, choice)
    if any(t <= MIN_TEMPERATURE for t in temperatures):
        sampled = torch.where(temp <= MIN_TEMPERATURE, work.argmax(dim=-1, keepdim=True), sampled)
    return sampled.squeeze(1)
