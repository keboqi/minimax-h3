"""Unified MOSS-Transcribe-Diarize runner on `h3-serve` (`ManagedModelRunner` wrapper + shared DMA loader)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from h3_app.dubbing.moss_engine import (
    DEFAULT_INITIAL_KV_PAGES,
    DEFAULT_MAX_STREAMS,
    MossEngineConfig,
    MossNativeEngine,
    _Qwen3LayerWeights,
    _WhisperLayerWeights,
    build_audio_span_ids,
    build_slaney_mel_filters,
    build_verbose_transcription_response,
    decode_audio_to_mono_16k,
    parse_moss_verbose_segments,
    postprocess_moss_text,
    render_moss_chat_prompt,
)
from h3_app.serve.io import PinnedBulkLoader


class MossModelRunner(MossNativeEngine):
    """`MossNativeEngine` loaded via `PinnedBulkLoader` and conforming to `h3_app.serve.memory.ManagedModelRunner`."""

    model_id: str = "OpenMOSS-Team/MOSS-Transcribe-Diarize"

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return int(self._active_requests)

    def footprint_mib(self) -> float:
        kv_gib = max(self.kv_pool.initial_pages * 7.0 / 1024.0, 1.75)
        return (1.9 + 0.9 + kv_gib) * 1024.0

    def stats(self) -> dict[str, Any]:
        return {
            "active_requests": self.active_requests,
            "queued_requests": int(self._req_queue.qsize()),
            "audio_cache_size": len(self._audio_cache),
            "kv_pages_allocated": int(self.kv_pool.num_pages),
        }

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int | None = None,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        audio_cache_entries: int = 16,
        capture_graphs: bool = True,
        start_worker: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "MossModelRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg = MossEngineConfig.from_dir(folder)
        if encode_fn is None or decode_fn is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                tok = tok.compile()
            encode_fn = lambda s: list(tok.encode(s, add_special_tokens=False).ids)
            decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=False)

        digit_token_ids: dict[str, int] = {}
        for d in "0123456789":
            ids = encode_fn(d)
            if len(ids) != 1:
                raise ValueError(f"Tokenizer digit {d!r} did not encode to 1 token: {ids}")
            digit_token_ids[d] = int(ids[0])

        stamp("DMA-streaming MOSS safetensors shards")
        with PinnedBulkLoader(dev) as bulk:
            raw_t = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )

        whisper_layers: list[_WhisperLayerWeights] = []
        zero_k_bias = torch.zeros(cfg.audio_d_model, dtype=dtype, device=dev)
        for i in range(cfg.encoder_layers):
            p = f"model.whisper_encoder.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            qb = raw_t.pop(f"{p}.self_attn.q_proj.bias")
            kb = raw_t.pop(f"{p}.self_attn.k_proj.bias", zero_k_bias)
            vb = raw_t.pop(f"{p}.self_attn.v_proj.bias")
            whisper_layers.append(
                _WhisperLayerWeights(
                    ln1_w=raw_t.pop(f"{p}.self_attn_layer_norm.weight"),
                    ln1_b=raw_t.pop(f"{p}.self_attn_layer_norm.bias"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    qkv_b=torch.cat((qb, kb, vb), dim=0).contiguous(),
                    out_w=raw_t.pop(f"{p}.self_attn.out_proj.weight"),
                    out_b=raw_t.pop(f"{p}.self_attn.out_proj.bias"),
                    ln2_w=raw_t.pop(f"{p}.final_layer_norm.weight"),
                    ln2_b=raw_t.pop(f"{p}.final_layer_norm.bias"),
                    fc1_w=raw_t.pop(f"{p}.fc1.weight"),
                    fc1_b=raw_t.pop(f"{p}.fc1.bias"),
                    fc2_w=raw_t.pop(f"{p}.fc2.weight"),
                    fc2_b=raw_t.pop(f"{p}.fc2.bias"),
                )
            )
            del qw, kw, vw, qb, vb

        qwen_layers: list[_Qwen3LayerWeights] = []
        for i in range(cfg.num_layers):
            p = f"model.language_model.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            gw = raw_t.pop(f"{p}.mlp.gate_proj.weight")
            uw = raw_t.pop(f"{p}.mlp.up_proj.weight")
            qwen_layers.append(
                _Qwen3LayerWeights(
                    input_ln_w=raw_t.pop(f"{p}.input_layernorm.weight"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    q_norm_w=raw_t.pop(f"{p}.self_attn.q_norm.weight"),
                    k_norm_w=raw_t.pop(f"{p}.self_attn.k_norm.weight"),
                    o_w=raw_t.pop(f"{p}.self_attn.o_proj.weight"),
                    post_ln_w=raw_t.pop(f"{p}.post_attention_layernorm.weight"),
                    gate_up_w=torch.cat((gw, uw), dim=0).contiguous(),
                    down_w=raw_t.pop(f"{p}.mlp.down_proj.weight"),
                )
            )
            del qw, kw, vw, gw, uw

        embed_w = raw_t.pop("model.language_model.embed_tokens.weight")
        lm_head_w = raw_t.pop("lm_head.weight", None)
        if lm_head_w is None:
            lm_head_w = embed_w

        runner = cls(
            cfg,
            device=dev,
            dtype=dtype,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            digit_token_ids=digit_token_ids,
            whisper_conv1_w=raw_t.pop("model.whisper_encoder.conv1.weight"),
            whisper_conv1_b=raw_t.pop("model.whisper_encoder.conv1.bias"),
            whisper_conv2_w=raw_t.pop("model.whisper_encoder.conv2.weight"),
            whisper_conv2_b=raw_t.pop("model.whisper_encoder.conv2.bias"),
            whisper_pos_emb=raw_t.pop("model.whisper_encoder.embed_positions.weight"),
            whisper_layers=whisper_layers,
            whisper_ln_w=raw_t.pop("model.whisper_encoder.layer_norm.weight"),
            whisper_ln_b=raw_t.pop("model.whisper_encoder.layer_norm.bias"),
            vq0_w=raw_t.pop("model.vq_adaptor.layers.0.weight"),
            vq0_b=raw_t.pop("model.vq_adaptor.layers.0.bias"),
            vq2_w=raw_t.pop("model.vq_adaptor.layers.2.weight"),
            vq2_b=raw_t.pop("model.vq_adaptor.layers.2.bias"),
            vq3_w=raw_t.pop("model.vq_adaptor.layers.3.weight"),
            vq3_b=raw_t.pop("model.vq_adaptor.layers.3.bias"),
            embed_tokens_w=embed_w,
            qwen_layers=qwen_layers,
            final_norm_w=raw_t.pop("model.language_model.norm.weight"),
            lm_head_w=lm_head_w,
            max_streams=max_streams,
            max_context_tokens=max_context_tokens,
            initial_kv_pages=initial_kv_pages,
            audio_cache_entries=audio_cache_entries,
            capture_graphs=capture_graphs,
        )
        runner.model_id = model_id
        raw_t.clear()

        if runner.capture_graphs:
            runner._capture_all_decode_buckets()
        if start_worker:
            runner.start()
        return runner


__all__ = [
    "MossEngineConfig",
    "MossModelRunner",
    "build_audio_span_ids",
    "build_slaney_mel_filters",
    "build_verbose_transcription_response",
    "decode_audio_to_mono_16k",
    "parse_moss_verbose_segments",
    "postprocess_moss_text",
    "render_moss_chat_prompt",
]
