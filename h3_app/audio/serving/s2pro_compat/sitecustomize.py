"""SGLang-Omni Fish Audio S2-Pro compatibility shim for Ampere (SM80/86/87) & SM103 GPUs.

Runs inside the isolated ``sglang-omni`` venv via ``PYTHONPATH`` when
``H3_S2PRO_SM_COMPAT=1`` is set by ``S2ProServer``. Upstream SGLang-Omni pins an
explicit SM allowlist (SM89/90/100/120) for S2-Pro's Slow-AR / Fast-AR attention
selection because CI only qualified Ada/Hopper/Blackwell.

On Ampere (A100 SM80, RTX 3090/A10G SM86, Orin SM87):
- Slow-AR uses SGLang's native ``flashinfer`` backend (falling back to ``triton``
  if FlashInfer is unavailable).
- Fast-AR (4-layer codebook decoder, ``seqlen=1``, KV len ``1..10``) uses
  PyTorch's batched CUDA ``F.scaled_dot_product_attention(..., enable_gqa=True)``
  directly over the same dense NHD KV cache, avoiding FlashInfer per-row JIT on
  Ampere while staying CUDA-graph capturable.

On B300 (SM103), both Slow-AR and Fast-AR use FlashInfer, matching SM100/SM120.
SM89, SM90, SM100, and SM120 remain completely untouched.
"""

from __future__ import annotations

import functools
import importlib.abc
import os
import sys

_TARGET_ENGINE_BUILDER = "sglang_omni.models.fishaudio_s2_pro.engine_builder"
_TARGET_AUDIO_DECODER = (
    "sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder"
)
_TARGET_FISH_FRONTEND = "sglang_omni.models.fish_realtime.frontend"
_SDPA_CUDA_SM_VERSIONS = frozenset({80, 86, 87})
_COMPAT_SM_VERSIONS = frozenset({80, 86, 87, 103})
_FISH_MAX_CONTEXT_CAP = 262144


def _patch_engine_builder(mod) -> None:
    if getattr(mod, "_h3_s2pro_sm_compat", False):
        return
    backends = getattr(mod, "_VALIDATED_AUTO_ATTENTION_BACKENDS", None)
    if isinstance(backends, dict):
        for sm in _COMPAT_SM_VERSIONS:
            backends.setdefault(sm, "flashinfer")

    orig_resolve = getattr(mod, "resolve_fast_ar_attention_backend", None)
    if callable(orig_resolve):
        def _compat_resolve_fast_ar_attention_backend(*, gpu_id: int) -> str:
            try:
                return orig_resolve(gpu_id=gpu_id)
            except RuntimeError:
                sm_version = mod.get_visible_gpu_sm_version(gpu_id)
                if sm_version in _SDPA_CUDA_SM_VERSIONS:
                    return "flashinfer" if mod.is_flashinfer_available() else "triton"
                raise

        mod.resolve_fast_ar_attention_backend = _compat_resolve_fast_ar_attention_backend

    mod._h3_s2pro_sm_compat = True


def _sdpa_cuda_kvcache_attention(
    mod,
    *,
    q,
    k_cache,
    v_cache,
    k,
    v,
    causal: bool,
    cache_position: int,
):
    if k is None or v is None:
        raise ValueError("SDPA Fast-AR attention requires k and v")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("Fast-AR q, k, and v batch sizes must match")
    if cache_position < 0:
        raise ValueError("SDPA Fast-AR attention requires cache_position")

    q_len = int(q.shape[1])
    cache_end = cache_position + int(k.shape[1])
    k_cache[:, cache_position:cache_end].copy_(k)
    v_cache[:, cache_position:cache_end].copy_(v)

    # Single-token decode attends to every cached key in 0..cache_end-1; passing
    # is_causal=True to PyTorch SDPA with L=1, S>1 would top-left align and mask out
    # positions 1..cache_end-1.
    use_causal = bool(causal and q_len > 1 and cache_position == 0)
    attn_mask = None
    if causal and q_len > 1 and cache_position > 0:
        q_pos = mod.torch.arange(cache_position, cache_end, device=q.device).unsqueeze(1)
        k_pos = mod.torch.arange(cache_end, device=q.device).unsqueeze(0)
        attn_mask = k_pos <= q_pos

    output = mod.F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k_cache[:, :cache_end].transpose(1, 2),
        v_cache[:, :cache_end].transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=use_causal,
        enable_gqa=True,
    )
    return output.transpose(1, 2)


def _patch_audio_decoder(mod) -> None:
    if getattr(mod, "_h3_s2pro_sm_compat", False):
        return

    @functools.cache
    def _cuda_sm_version(device_index: int) -> int:
        major, minor = mod.torch.cuda.get_device_capability(device_index)
        return int(major) * 10 + int(minor)

    orig_fast_ar_uses_fa3 = getattr(mod, "fast_ar_uses_fa3", None)
    if callable(orig_fast_ar_uses_fa3):
        @functools.cache
        def _compat_fast_ar_uses_fa3(device_index: int) -> bool:
            if _cuda_sm_version(device_index) in _COMPAT_SM_VERSIONS:
                return False
            return orig_fast_ar_uses_fa3(device_index)

        mod.fast_ar_uses_fa3 = _compat_fast_ar_uses_fa3

    orig_cuda_kvcache_attention = getattr(mod, "cuda_kvcache_attention", None)
    if callable(orig_cuda_kvcache_attention):
        def _compat_cuda_kvcache_attention(
            *,
            q,
            k_cache,
            v_cache,
            k,
            v,
            cache_seqlens,
            causal: bool,
            num_splits: int,
            cache_position: int,
        ):
            device_index = q.device.index
            if device_index is not None and _cuda_sm_version(device_index) in _SDPA_CUDA_SM_VERSIONS:
                return _sdpa_cuda_kvcache_attention(
                    mod,
                    q=q,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    k=k,
                    v=v,
                    causal=causal,
                    cache_position=cache_position,
                )
            return orig_cuda_kvcache_attention(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                k=k,
                v=v,
                cache_seqlens=cache_seqlens,
                causal=causal,
                num_splits=num_splits,
                cache_position=cache_position,
            )

        mod.cuda_kvcache_attention = _compat_cuda_kvcache_attention

    mod._h3_s2pro_sm_compat = True


def _patch_fish_frontend(mod) -> None:
    """Lift FishFrontend's hardcoded 16K token / 40-message / 10-min caps when requested."""
    if getattr(mod, "_h3_fish_ctx_compat", False):
        return
    raw_ctx = os.environ.get("H3_FISH_THINKER_MAX_CONTEXT", "").strip()
    if not raw_ctx:
        return
    try:
        target_ctx = int(raw_ctx)
    except ValueError:
        return
    target_ctx = max(16384, min(_FISH_MAX_CONTEXT_CAP, target_ctx))
    cur_ctx = int(getattr(mod, "MAX_CONTEXT_TOKENS", 16384))
    if target_ctx > cur_ctx:
        mod.MAX_CONTEXT_TOKENS = target_ctx

    # Scale audio history & message-count bounds so extended 32K–128K sessions don't
    # trip the 10-minute / 40-message frontend guard before the context budget fills.
    if target_ctx > 16384:
        sample_rate = int(getattr(mod, "SAMPLE_RATE_HZ", 16000))
        scale = max(2, min(6, target_ctx // 16384))
        cur_hist = int(getattr(mod, "MAX_HISTORY_SAMPLES", sample_rate * 600))
        mod.MAX_HISTORY_SAMPLES = max(cur_hist, sample_rate * 600 * scale)

        completion_cls = getattr(mod, "Completion", None)
        fields = getattr(completion_cls, "model_fields", None)
        msg_field = fields.get("messages") if isinstance(fields, dict) else None
        if msg_field is not None and hasattr(msg_field, "metadata"):
            new_max_msgs = max(80, min(256, 40 * scale))
            updated_meta = []
            changed = False
            for item in msg_field.metadata:
                if hasattr(item, "max_length") and int(getattr(item, "max_length", 0)) < new_max_msgs:
                    try:
                        updated_meta.append(type(item)(new_max_msgs))
                        changed = True
                        continue
                    except Exception:
                        pass
                updated_meta.append(item)
            if changed:
                msg_field.metadata = updated_meta
                if callable(getattr(completion_cls, "model_rebuild", None)):
                    completion_cls.model_rebuild(force=True)

    mod._h3_fish_ctx_compat = True


_HOOKS = {
    _TARGET_ENGINE_BUILDER: _patch_engine_builder,
    _TARGET_AUDIO_DECODER: _patch_audio_decoder,
    _TARGET_FISH_FRONTEND: _patch_fish_frontend,
}


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped, hook):
        self._wrapped = wrapped
        self._hook = hook

    def create_module(self, spec):
        create = getattr(self._wrapped, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        self._hook(module)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, hooks):
        self._hooks = hooks
        self._in_progress: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        hook = self._hooks.get(fullname)
        if hook is None or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, hook)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def install() -> None:
    if not any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder(_HOOKS))
    for name, hook in _HOOKS.items():
        mod = sys.modules.get(name)
        if mod is not None:
            hook(mod)


if os.environ.get("H3_S2PRO_SM_COMPAT") == "1":
    install()
