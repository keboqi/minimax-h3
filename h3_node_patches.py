#!/usr/bin/env python3
"""Fail-closed compatibility patches for pinned third-party ComfyUI nodes."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path


LARRY_TIMESTEP_PATCH_VERSION = 2
QWEN_SPECTRUM_PATCH_VERSION = 1
TRT_VAE_PATCH_VERSION = 6
REALITA_STREAMING_PATCH_VERSION = 3
KANDINSKY_IMAGESR_FLASH_PATCH_VERSION = 1
TRT_VAE_NODE_REPO = "https://github.com/lihaoyun6/ComfyUI-H3VAE_TRT.git"
TRT_VAE_NODE_REF = "4360e00867eca86ab61b3899216c0ec281367b46"


_LARRY_UNIQUE_T_ORIGINAL = """\
def _unique_t(timestep, shift_v, shift_a, has_vis_cond):
    sv = float((timestep.flatten()[0] / 1000.0).clamp(min=1e-6))
    t_v = 1.0 - sv
    t_a = 1.0 - _time_shift_sigma(sv, shift_v, shift_a)
    s = {t_v, t_a}
    if has_vis_cond:
        s.add(max(t_v, 0.999))
    return sorted(s)
"""

_LARRY_UNIQUE_T_PATCHED = """\
def _unique_t(timestep, shift_v, shift_a, payload):
    sv = float((timestep.flatten()[0] / 1000.0).clamp(min=1e-6))
    t_v = 1.0 - sv
    t_a = 1.0 - _time_shift_sigma(sv, shift_v, shift_a)
    layout = payload.get("layout")
    segments = getattr(layout, "segments", ()) or ()
    has_vis_cond = any(k in ("cond", "ref_img") for _, _, k in segments)
    has_aud_cond = any(k == "ref_audio" for _, _, k in segments)
    if not segments:
        refs = payload.get("refs") or ()
        has_vis_cond = bool(payload.get("keyframes")) or any(
            ref.get("kind") in ("image", "video", "video_audio") for ref in refs)
        has_aud_cond = any(
            ref.get("kind") in ("audio", "video_audio")
            and int(ref.get("ref_audio_t") or 0) > 0
            for ref in refs
        )
    unique_t = {t_v, t_a}
    if has_vis_cond:
        unique_t.add(max(t_v, float(payload.get("visual_cond_noise_aug", 0.999))))
    if has_aud_cond:
        unique_t.add(max(t_a, float(payload.get("audio_cond_noise_aug", 1.0))))
    return sorted(unique_t)
"""

_LARRY_CALL_ORIGINAL = """\
        has_vc = bool(payload.get("keyframes") or payload.get("refs"))
        us = _unique_t(ts, shift_v, shift_a, has_vc)
"""

_LARRY_CALL_PATCHED = """\
        us = _unique_t(ts, shift_v, shift_a, payload)
"""

_LARRY_REPLACEMENTS = (
    (_LARRY_UNIQUE_T_ORIGINAL, _LARRY_UNIQUE_T_PATCHED),
    (_LARRY_CALL_ORIGINAL, _LARRY_CALL_PATCHED),
)

_LARRY_UPSTREAM_FIXED_MARKERS = (
    "def _unique_t(timestep, shift_v, shift_a, payload):",
    "adaln_t_table",
)


def _patch_larry_source(source: str) -> tuple[str, bool]:
    """Return validated patched source and whether a transformation occurred."""
    if all(marker in source for marker in _LARRY_UPSTREAM_FIXED_MARKERS):
        return source, False
    original_counts = [source.count(old) for old, _ in _LARRY_REPLACEMENTS]
    patched_counts = [source.count(new) for _, new in _LARRY_REPLACEMENTS]
    if original_counts == [0, 0] and patched_counts == [1, 1]:
        return source, False
    if original_counts != [1, 1] or patched_counts != [0, 0]:
        raise RuntimeError(
            "Larry Turbo compatibility patch does not match the pinned node "
            f"source (original={original_counts}, patched={patched_counts})"
        )

    for old, new in _LARRY_REPLACEMENTS:
        source = source.replace(old, new, 1)
    return source, True


def patch_larry_turbo_node(node_dir: Path) -> bool:
    """Mirror ComfyUI's dynamic AdaLN timestep rows in Larry's pruned path.

    Returns True when the file changed and False when it was already patched.
    Raises if the pinned source no longer matches, preventing a silent partial
    patch after an upstream revision change.
    """
    target = Path(node_dir) / "__init__.py"
    if not target.is_file():
        raise RuntimeError(f"Larry Turbo node entry point is missing: {target}")

    patched_source, changed = _patch_larry_source(target.read_text(encoding="utf-8"))
    if not changed:
        return False

    # Reject malformed transformations before touching the installed node. Use
    # an adjacent temporary so os.replace semantics remain atomic on one volume.
    compile(patched_source, str(target), "exec")
    temporary = target.with_name(target.name + ".h3-patch")
    try:
        temporary.write_text(patched_source, encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"[h3-node-patch v{LARRY_TIMESTEP_PATCH_VERSION}] synchronized "
        f"Larry AdaLN timestep rows in {target}"
    )
    return True


SOL_FUSED_ATTENTION_PATCH_VERSION = 1

_SOL_FUSED_SIGNATURE_ORIGINAL = (
    "    def forward(x, t_emb, mod_segments, rope_freqs, transformer_options={}):"
)
_SOL_FUSED_SIGNATURE_PATCHED = (
    "    def forward(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):"
)

_SOL_FUSED_BODY_ORIGINAL = """\
        except _FusionUnsupported as exc:
            fusion_log.miss(str(exc))
            return fallback_forward(
                x,
                t_emb,
                mod_segments,
                rope_freqs,
                transformer_options=transformer_options,
            )
        except Exception as exc:
            # x is still pristine, so a backend/compiler incompatibility can
            # safely fall back. After the first gate below, exceptions must
            # propagate because eager retry would consume a modified residual.
            fusion_log.miss(f"{type(exc).__name__}: {exc}")
            return fallback_forward(
                x,
                t_emb,
                mod_segments,
                rope_freqs,
                transformer_options=transformer_options,
            )

        # Attention is intentionally outside the fallback catch: strict errors
        # from a Sol/Sage patch must propagate, and should never be converted
        # into an eager full-block retry by this unrelated fusion.
        attention = block.attn(
            h,
            rope_freqs=rope_freqs,
            transformer_options=transformer_options,
        )
        x = fused_gate_add(x, gate_msa, attention, row_index)"""

_SOL_FUSED_BODY_PATCHED = """\
        except _FusionUnsupported as exc:
            fusion_log.miss(str(exc))
            return fallback_forward(
                x,
                t_emb,
                mod_segments,
                rope_freqs,
                transformer_options=transformer_options,
                **({"attention": attention} if attention is not None else {}),
            )
        except Exception as exc:
            # x is still pristine, so a backend/compiler incompatibility can
            # safely fall back. After the first gate below, exceptions must
            # propagate because eager retry would consume a modified residual.
            fusion_log.miss(f"{type(exc).__name__}: {exc}")
            return fallback_forward(
                x,
                t_emb,
                mod_segments,
                rope_freqs,
                transformer_options=transformer_options,
                **({"attention": attention} if attention is not None else {}),
            )

        # Attention is intentionally outside the fallback catch: strict errors
        # from a Sol/Sage patch must propagate, and should never be converted
        # into an eager full-block retry by this unrelated fusion.
        attn_fn = block.attn if attention is None else attention
        attn_out = attn_fn(
            h,
            rope_freqs=rope_freqs,
            transformer_options=transformer_options,
        )
        x = fused_gate_add(x, gate_msa, attn_out, row_index)"""

_SOL_FUSED_REPLACEMENTS = (
    (_SOL_FUSED_SIGNATURE_ORIGINAL, _SOL_FUSED_SIGNATURE_PATCHED),
    (_SOL_FUSED_BODY_ORIGINAL, _SOL_FUSED_BODY_PATCHED),
)


def _patch_sol_fused_source(source: str) -> tuple[str, bool]:
    """Accept ComfyUI's block_wrap ``attention`` override in MiniMaxH3FusedModulation."""
    original_counts = [source.count(old) for old, _ in _SOL_FUSED_REPLACEMENTS]
    patched_counts = [source.count(new) for _, new in _SOL_FUSED_REPLACEMENTS]
    if original_counts == [0, 0] and patched_counts == [1, 1]:
        return source, False
    if original_counts != [1, 1] or patched_counts != [0, 0]:
        raise RuntimeError(
            "Sol FusedModulation attention compatibility patch does not match the "
            f"pinned node source (original={original_counts}, patched={patched_counts})"
        )
    for old, new in _SOL_FUSED_REPLACEMENTS:
        source = source.replace(old, new, 1)
    return source, True


def patch_sol_fused_modulation_node(node_dir: Path) -> bool:
    """Update MiniMaxH3FusedModulation to accept and call ComfyUI's ``attention`` kwarg.

    ComfyUI's ``blocks_replace[("double_block", i)]`` wrapper passes
    ``attention=args.get("attention")`` into ``DiTBlock.forward``. Without this
    patch, any ``double_block`` replacement (such as MiniMaxH3Accelerator's
    RefKVCache or FirstBlockCache) raises TypeError when stacked with Turbo
    fused modulation.
    """
    target = Path(node_dir) / "minimax.py"
    if not target.is_file():
        raise RuntimeError(f"Sol-Attn minimax module is missing: {target}")

    patched_source, changed = _patch_sol_fused_source(target.read_text(encoding="utf-8"))
    if not changed:
        return False

    compile(patched_source, str(target), "exec")
    temporary = target.with_name(target.name + ".h3-patch")
    try:
        temporary.write_text(patched_source, encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"[h3-node-patch v{SOL_FUSED_ATTENTION_PATCH_VERSION}] enabled "
        f"block_wrap attention override in {target}"
    )
    return True


# The upstream Qwen Spectrum node targets the older 20B MMDiT model. Qwen
# Image 2.1 is a separate 7B single-stream architecture: text projection is
# folded into txt_in, target tokens are normalized by LastLayer, and output is
# reshaped directly instead of through process_img. Keep this compatibility
# patch pinned and fail closed until upstream gains native Qwen 2.1 support.
_QWEN_SPECTRUM_INTROSPECTION_ORIGINAL = """\
def is_qwen_like_core(obj: Any) -> bool:
    if obj is None:
        return False
    if not all(hasattr(obj, field) for field in SUPPORTED_FORWARD_FIELDS):
        return False
    type_name = type(obj).__name__.lower()
    module_name = getattr(type(obj), "__module__", "").lower()
    if "qwen" in type_name or "qwen" in module_name:
        return True
    return hasattr(obj, "transformer_blocks") and hasattr(obj, "txt_in") and hasattr(obj, "img_in")
"""

_QWEN_SPECTRUM_INTROSPECTION_PATCHED = """\
QWEN_IMAGE21_FORWARD_FIELDS = {
    "img_in",
    "txt_in",
    "transformer_blocks",
    "norm_out",
    "proj_out",
    "time_text_embed",
    "build_sequence",
    "modulation",
}


def is_qwen_like_core(obj: Any) -> bool:
    if obj is None:
        return False
    is_legacy_qwen = all(
        hasattr(obj, field) for field in SUPPORTED_FORWARD_FIELDS
    )
    is_qwen_image21 = all(
        hasattr(obj, field) for field in QWEN_IMAGE21_FORWARD_FIELDS
    )
    if not (is_legacy_qwen or is_qwen_image21):
        return False
    type_name = type(obj).__name__.lower()
    module_name = getattr(type(obj), "__module__", "").lower()
    if "qwen" in type_name or "qwen" in module_name:
        return True
    return (
        hasattr(obj, "transformer_blocks")
        and hasattr(obj, "txt_in")
        and hasattr(obj, "img_in")
    )
"""

_QWEN_SPECTRUM_FORWARD_ORIGINAL = """\
def build_qwen_core_forward(
    core: Any,
    original_forward: Callable[..., Any],
) -> Callable[..., Any]:
    def spectrum_qwen_forward(
"""

_QWEN_SPECTRUM_FORWARD_PATCHED = """\
def _is_qwen_image21_core(core: Any) -> bool:
    return (
        hasattr(core, "build_sequence")
        and hasattr(core, "modulation")
        and not hasattr(core, "txt_norm")
    )


def _run_qwen_image21_forecast_forward(
    core: Any,
    state: QwenSpectrumState,
    runtime: QwenSpectrumRuntime,
    model_input: torch.Tensor,
    timestep: torch.Tensor,
) -> Any:
    if state.output_factory is None:
        raise RuntimeError("output factory missing before forecast")
    pred = state.forecaster.predict(runtime.current_time_coord)
    target_dtype = state.model_feature_dtype or pred.dtype
    pred = pred.to(device=model_input.device)
    pred = _sanitize_forecast_feature(pred, target_dtype)

    dtype = model_input.dtype
    t = ((timestep * 1000).to(dtype) / 1000).to(dtype)
    temb = core.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
    out_sample = core.proj_out(core.norm_out(pred, temb[:-1]))

    batch, _channels, height, width = model_input.shape
    out_sample = out_sample.transpose(1, 2).reshape(
        batch,
        int(core.out_channels),
        height,
        width,
    )
    state.record_forecast()
    log_debug(
        runtime.config.debug,
        (
            f"Spectrum Qwen 2.1 step={runtime.current_step_index + 1}/"
            f"{runtime.total_steps} branch={runtime.branch_key} "
            f"mode=forecast history={len(state.history_features)}"
        ),
    )
    return state.output_factory(out_sample, True)


def _build_qwen_image21_core_forward(
    core: Any,
    original_forward: Callable[..., Any],
) -> Callable[..., Any]:
    def spectrum_qwen_image21_forward(
        self: Any,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor | None = None,
        ref_latents: Any = None,
        image_slots: Any = None,
        transformer_options: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        call_kwargs = {
            "timestep": timestep,
            "context": context,
            "ref_latents": ref_latents,
            "image_slots": image_slots,
            "transformer_options": transformer_options or {},
            **kwargs,
        }
        runtime: QwenSpectrumRuntime | None = getattr(
            self, "_spectrum_qwen_runtime", None
        )
        state: QwenSpectrumState | None = getattr(
            self, "_spectrum_qwen_state", None
        )
        if runtime is None or state is None:
            return original_forward(x, **call_kwargs)

        if runtime.decision_actual:
            return _run_actual_forward(
                self,
                state,
                runtime,
                original_forward,
                x,
                **call_kwargs,
            )

        try:
            return _run_qwen_image21_forecast_forward(
                self,
                state,
                runtime,
                model_input=x,
                timestep=timestep,
            )
        except Exception:
            return _run_actual_forward(
                self,
                state,
                runtime,
                original_forward,
                x,
                **call_kwargs,
            )

    return spectrum_qwen_image21_forward


def build_qwen_core_forward(
    core: Any,
    original_forward: Callable[..., Any],
) -> Callable[..., Any]:
    if _is_qwen_image21_core(core):
        return _build_qwen_image21_core_forward(core, original_forward)

    def spectrum_qwen_forward(
"""


def _patch_qwen_spectrum_sources(
    introspection_source: str,
    forward_source: str,
) -> tuple[str, str, bool]:
    states = {
        "model introspection": (
            introspection_source.count(_QWEN_SPECTRUM_INTROSPECTION_ORIGINAL),
            introspection_source.count(_QWEN_SPECTRUM_INTROSPECTION_PATCHED),
        ),
        "forward adapter": (
            forward_source.count(_QWEN_SPECTRUM_FORWARD_ORIGINAL),
            forward_source.count(_QWEN_SPECTRUM_FORWARD_PATCHED),
        ),
    }
    invalid = {
        name: state
        for name, state in states.items()
        if state not in ((1, 0), (0, 1))
    }
    if invalid:
        raise RuntimeError(
            "Qwen Spectrum 2.1 compatibility patch does not match the pinned "
            f"node source (invalid={invalid}, states={states})"
        )

    changed = False
    if states["model introspection"] == (1, 0):
        introspection_source = introspection_source.replace(
            _QWEN_SPECTRUM_INTROSPECTION_ORIGINAL,
            _QWEN_SPECTRUM_INTROSPECTION_PATCHED,
            1,
        )
        changed = True
    if states["forward adapter"] == (1, 0):
        forward_source = forward_source.replace(
            _QWEN_SPECTRUM_FORWARD_ORIGINAL,
            _QWEN_SPECTRUM_FORWARD_PATCHED,
            1,
        )
        changed = True
    return introspection_source, forward_source, changed


def patch_qwen_spectrum_node(node_dir: Path) -> bool:
    """Add the native Qwen Image 2.1 core and forecast-tail implementation."""
    node_dir = Path(node_dir)
    targets = {
        "model introspection": node_dir / "spectrum_qwen" / "model_introspection.py",
        "forward adapter": node_dir / "spectrum_qwen" / "forward_qwen.py",
    }
    missing = [str(path) for path in targets.values() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Qwen Spectrum node source is incomplete; missing: " + ", ".join(missing)
        )

    introspection_source = targets["model introspection"].read_text(encoding="utf-8")
    forward_source = targets["forward adapter"].read_text(encoding="utf-8")
    introspection_source, forward_source, changed = _patch_qwen_spectrum_sources(
        introspection_source,
        forward_source,
    )
    if not changed:
        return False

    compile(
        introspection_source,
        str(targets["model introspection"]),
        "exec",
    )
    compile(forward_source, str(targets["forward adapter"]), "exec")

    sources = {
        targets["model introspection"]: introspection_source,
        targets["forward adapter"]: forward_source,
    }
    temporaries = {
        target: target.with_name(target.name + ".h3-patch")
        for target in sources
    }
    try:
        for target, source in sources.items():
            temporaries[target].write_text(source, encoding="utf-8")
        for target in sources:
            temporaries[target].replace(target)
    finally:
        for temporary in temporaries.values():
            temporary.unlink(missing_ok=True)

    print(
        f"[h3-node-patch v{QWEN_SPECTRUM_PATCH_VERSION}] added native "
        f"Qwen Image 2.1 support in {node_dir}"
    )
    return True


# Upstream now owns single-frame encoding and optional encoder loading.
# Retain our established fixed-profile decoder workaround for single images.
_TRT_SINGLE_FRAME_DECODE_ORIGINAL = """\
    if z.shape[2] == 1:
      z_pad = z.repeat(1, 1, 7, 1, 1)
      return self._finalize_pixels(self.tiled_decode(z_pad)[:, :, -1:, :, :])
    return self.decode_temporal(z)
"""

_TRT_SINGLE_FRAME_DECODE_PATCHED = """\
    if z.shape[2] == 1:
      # Keep the first frame of a two-token clip for the fixed-profile engine.
      z_pair = torch.cat([z, z], dim=2)
      return self.decode_temporal(z_pair)[:, :, :1]
    return self.decode_temporal(z)
"""


_TRT_TEMPORAL_RETURN_ORIGINAL = """\
    return torch.cat(dec_chunks, dim=2)

  def encode_temporal(self, x):
"""

_TRT_TEMPORAL_RETURN_PATCHED = """\
    dec = torch.cat(dec_chunks, dim=2)
    if pad_tokens > 0:
      # Remove pixel frames produced only by repeated tail tokens.
      intra_tail = self.clip_length % self.vae_ratio_t
      before_pad = z.shape[2] - pad_tokens
      pad_frames = sum(
          intra_tail
          if intra_tail and (before_pad + k) % self.tokens_chunk_size == 0
          else self.vae_ratio_t
          for k in range(pad_tokens)
      )
      if pad_frames > 0:
        dec = dec[:, :, :-pad_frames]
    return dec

  def encode_temporal(self, x):
"""

_TRT_FP32_NORMALIZATION_ORIGINAL = """\
      raise RuntimeError("Failed to parse ONNX:\\n" + "\\n".join(error_msgs))

    workspace_size = (4 if is_decoder else 8) * (1024**3)
"""


_TRT_FP32_NORMALIZATION_PATCHED = """\
      raise RuntimeError("Failed to parse ONNX:\\n" + "\\n".join(error_msgs))

    if is_decoder:
      # TensorRT 11 is strongly typed. Surround normalization Reduce/Pow
      # operations with explicit FP32 casts, then restore their output type.
      original_layers = [network.get_layer(i) for i in range(network.num_layers)]
      constrained_layers = 0
      for layer in original_layers:
        is_reduce = layer.type == trt.LayerType.REDUCE
        is_pow = (
            layer.type == trt.LayerType.ELEMENTWISE
            and getattr(layer, "op", None) == trt.ElementWiseOperation.POW
        )
        if not (is_reduce or is_pow):
          continue
        floating_types = {trt.float16, trt.float32}
        if hasattr(trt, "bfloat16"):
          floating_types.add(trt.bfloat16)
        outputs = [layer.get_output(i) for i in range(layer.num_outputs)]
        if not outputs or not all(output.dtype in floating_types for output in outputs):
          continue
        output_state = []
        for output_index, output in enumerate(outputs):
          if not output.name:
            output.name = f"{layer.name or 'layer'}_h3_output_{output_index}"
          consumers = []
          for consumer in original_layers:
            if consumer is layer:
              continue
            for input_index in range(consumer.num_inputs):
              candidate = consumer.get_input(input_index)
              if candidate is not None and candidate.name == output.name:
                consumers.append((consumer, input_index))
          output_state.append((output, output.dtype, consumers))
        for input_index in range(layer.num_inputs):
          input_tensor = layer.get_input(input_index)
          if input_tensor is None or input_tensor.dtype not in floating_types:
            continue
          if input_tensor.dtype != trt.float32:
            cast_in = network.add_cast(input_tensor, trt.float32)
            cast_in.name = f"{layer.name or 'layer'}_h3_fp32_input_{input_index}"
            layer.set_input(input_index, cast_in.get_output(0))
        for output_index, (output, original_dtype, consumers) in enumerate(output_state):
          if original_dtype == trt.float32:
            continue
          cast_out = network.add_cast(output, original_dtype)
          cast_out.name = f"{layer.name or 'layer'}_h3_restore_output_{output_index}"
          restored = cast_out.get_output(0)
          for consumer, input_index in consumers:
            consumer.set_input(input_index, restored)
        constrained_layers += 1
      logger.info(
          f"Wrapped {constrained_layers} decoder Reduce/Pow layers in FP32 casts"
      )

    workspace_size = (4 if is_decoder else 8) * (1024**3)
"""

_TRT_ONNX_IMPORT_ORIGINAL = """\
    try:
      model = onnx.load(onnx_path, load_external_data=False)
"""

_TRT_ONNX_IMPORT_PATCHED = """\
    try:
      import onnx
      model = onnx.load(onnx_path, load_external_data=False)
"""

_TRT_DESERIALIZE_FAILSAFE_ORIGINAL = """\
    self.engine = self.runtime.deserialize_cuda_engine(self.engine_bytes)
    if self.engine is None:
      raise RuntimeError(
          f"Failed to deserialize TensorRT engine:"
          f" '{os.path.basename(self.model_path)}'.\\n"
          f"Please re-compile the engine on this machine using the 'MiniMax-H3"
          " TRT VAE Compiler' node."
      )
"""

_TRT_DESERIALIZE_FAILSAFE_PATCHED = """\
    self.engine = self.runtime.deserialize_cuda_engine(self.engine_bytes)
    if self.engine is None:
      onnx_path = os.path.splitext(self.model_path)[0] + ".onnx"
      if os.path.isfile(onnx_path):
        logger.warning(
            f"Failed to deserialize TensorRT engine '{os.path.basename(self.model_path)}'. "
            "Re-compiling engine on this machine..."
        )
        is_decoder = "decoder" in os.path.basename(self.model_path).lower()
        try:
          mm.unload_all_models()
          mm.soft_empty_cache()
        except Exception:
          pass
        torch.cuda.empty_cache()
        MiniMaxH3TRTCompilerNode._build_engine(
            onnx_path,
            self.model_path,
            is_decoder=is_decoder,
        )
        self.engine_bytes = None
        self.load_to_ram()
        self.engine = self.runtime.deserialize_cuda_engine(self.engine_bytes)
      if self.engine is None:
        raise RuntimeError(
            f"Failed to deserialize TensorRT engine:"
            f" '{os.path.basename(self.model_path)}'.\\n"
            f"Please re-compile the engine on this machine using the 'MiniMax-H3"
            " TRT VAE Compiler' node."
        )
"""


_TRT_REPLACEMENTS = (
    (
        "ONNX quantization inspection",
        _TRT_ONNX_IMPORT_ORIGINAL,
        _TRT_ONNX_IMPORT_PATCHED,
    ),
    (
        "single-frame decode",
        _TRT_SINGLE_FRAME_DECODE_ORIGINAL,
        _TRT_SINGLE_FRAME_DECODE_PATCHED,
    ),
    (
        "temporal frame trimming",
        _TRT_TEMPORAL_RETURN_ORIGINAL,
        _TRT_TEMPORAL_RETURN_PATCHED,
    ),
    (
        "FP32 normalization",
        _TRT_FP32_NORMALIZATION_ORIGINAL,
        _TRT_FP32_NORMALIZATION_PATCHED,
    ),
    (
        "deserialization failsafe auto-recompile",
        _TRT_DESERIALIZE_FAILSAFE_ORIGINAL,
        _TRT_DESERIALIZE_FAILSAFE_PATCHED,
    ),
)


def _patch_trt_vae_source(source: str) -> tuple[str, bool]:
    """Synchronize TensorRT VAE behavior with the reference implementation."""
    changed = False
    states = {
        name: (source.count(original), source.count(patched))
        for name, original, patched in _TRT_REPLACEMENTS
    }
    invalid = {
        name: state
        for name, state in states.items()
        if state not in ((1, 0), (0, 1))
    }
    if invalid:
        raise RuntimeError(
            "TensorRT VAE compatibility patch does not match the upstream "
            f"node source (invalid={invalid}, states={states})"
        )

    for name, original, patched in _TRT_REPLACEMENTS:
        if states[name] == (1, 0):
            source = source.replace(original, patched, 1)
            changed = True
    return source, changed


def patch_trt_vae_node(node_dir: Path) -> bool:
    """Synchronize upstream TensorRT encode, decode, and build behavior."""
    target = Path(node_dir) / "minimax_trt_node.py"
    if not target.is_file():
        raise RuntimeError(f"TensorRT VAE node entry point is missing: {target}")

    patched_source, changed = _patch_trt_vae_source(target.read_text(encoding="utf-8"))
    if not changed:
        return False
    compile(patched_source, str(target), "exec")
    temporary = target.with_name(target.name + ".h3-patch")
    try:
        temporary.write_text(patched_source, encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"[h3-node-patch v{TRT_VAE_PATCH_VERSION}] synchronized TensorRT VAE "
        f"reference behavior and mixed precision in {target}"
    )
    return True


_REALITA_STREAMING_UPSTREAM_MARKERS = {
    "comfy/ldm/minimax/model.py": ("def _forward_stream(", "class StreamCache:"),
    "comfy/model_base.py": ("def stream_writable_model(",),
    "comfy_extras/nodes_minimax_h3.py": ("class MiniMaxH3MotionPrompts(", "class SamplerMiniMaxH3Streaming("),
}

# Verbatim backport of Comfy-Org/ComfyUI PR #18366 (commit 3844384757c66ce56d77642fecad16c56457e695,
# "feat: Support SenseNova-Realita-V1.0") onto pinned COMFY_REF. Automatically becomes a no-op once
# upstream ComfyUI merges PR #18366 and COMFY_REF advances past it.
_REALITA_STREAMING_DIFF = r'''
diff --git a/comfy/ldm/minimax/model.py b/comfy/ldm/minimax/model.py
index fbfff2b370c..ce46e4cac1b 100644
--- a/comfy/ldm/minimax/model.py
+++ b/comfy/ldm/minimax/model.py
@@ -16,19 +16,25 @@
 velocity back, so _forward only ever sees the stream's own latent.
 """
 
+import bisect
+import contextlib
+import functools
+import itertools
 import math
 
 import torch
 import torch.nn as nn
 from comfy_kitchen.backends import eager
 
 import comfy.ldm.common_dit
 import comfy.ldm.modules.torus
+import comfy.memory_management
 import comfy.model_management
 import comfy.model_prefetch
 import comfy.ops
 import comfy.patcher_extension
 import comfy.quant_ops
 from comfy.ldm.modules.attention import ComfyAttention, AttentionTensorContainer, optimized_attention
+from comfy.ldm.wan.model_animate2 import quantize_cache
 
 FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
 FRAME_RESCALE = 5.0 / 3.0
@@ -105,10 +111,13 @@ def _video_t_spans(n):
     return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]
 
 
+def _video_t_starts(n):
+    # exclusive cumsum of the latent time spans
+    return list(itertools.accumulate(_video_t_spans(n)[:-1], initial=0.0))
+
+
 def _video_t_grid(n, origin):
-    # origin + exclusive cumsum
-    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
-    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
+    return float(origin) + torch.tensor(_video_t_starts(n), dtype=torch.float64)
 
 
 def _ref_t_span(blk):
@@ -511,6 +520,194 @@ def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=No
         self.segments = seg_abs
 
 
+# Block-causal chunk streaming (SenseNova-Realita, sensenova_realita/streaming.py and models/kv_cache.py, Apache-2.0):
+# each 5-latent chunk attends to cached K/V of the global prompt, the references, the active motion prompt and a short
+# clean history, then a clean pass commits it. K is cached before RoPE, which every call re-applies at rolling positions.
+STREAM_CHUNK_LATENTS = 5
+STREAM_LATEST_CHUNKS = 2           # full history: the previous chunk
+STREAM_AUDIO_LATEST_CHUNKS = 7     # audio-only history: the chunks before it
+STREAM_ROPE_MAX_CHUNK_OFFSET = 7
+STREAM_PROMPT_ORIGIN = 20480
+STREAM_MEDIA_ORIGIN = 30000
+
+
+def _ceil_boundary(value):
+    nearest = round(value)
+    return nearest if math.isclose(value, nearest, rel_tol=0.0, abs_tol=1e-9) else math.ceil(value)
+
+
+def stream_chunks(latent_t, audio_t):
+    """(frame_start, frame_end, audio_start, audio_end) per streaming chunk; audio splits at the chunk's time boundary."""
+    times = _video_t_starts(latent_t)
+    chunks = []
+    f0 = a0 = 0
+    while f0 < latent_t:
+        f1 = min(f0 + STREAM_CHUNK_LATENTS, latent_t)
+        a1 = audio_t if f1 == latent_t else min(_ceil_boundary(times[f1]), audio_t)
+        chunks.append((f0, f1, a0, a1))
+        f0, a0 = f1, a1
+    return chunks
+
+
+class StreamPlan:
+    """Chunk positions and history policy of one streamed sample; segment_starts are the chunks each motion prompt starts at."""
+
+    def __init__(self, latent_t, lat_h, lat_w, audio_t, segment_starts):
+        self.frame, self.w_grid = _frame_grid(lat_h, lat_w)
+        self.chunks = stream_chunks(latent_t, audio_t)
+        self.times = [STREAM_MEDIA_ORIGIN + t for t in _video_t_starts(latent_t)]
+        self.segment_starts = segment_starts
+
+    def segment(self, c):
+        return bisect.bisect_right(self.segment_starts, c) - 1
+
+    def sink(self, segment):
+        # every segment anchors on one clean chunk: chunk 0, then the chunk before the prompt switch
+        return 0 if segment == 0 else self.segment_starts[segment] - 1
+
+    def _time(self, c):
+        return self.times[self.chunks[c][0]]
+
+    def positions(self, c, current, kinds=("video", "audio")):
+        """Rows of chunk c (video then channel-major audio) as seen from chunk current."""
+        f0, f1, a0, a1 = self.chunks[c]
+        parts = []
+        if "video" in kinds:
+            video = torch.empty(f1 - f0, self.frame.shape[0], 3, dtype=torch.float64)
+            video[:, :, 0] = torch.tensor(self.times[f0:f1], dtype=torch.float64)[:, None]
+            video[:, :, 1:] = self.frame[None]
+            parts.append(video.reshape(-1, 3))
+        if "audio" in kinds:
+            parts.append(_audio_grid(STREAM_MEDIA_ORIGIN + a0, a1 - a0, float(self.w_grid[0]), float(self.w_grid[-1])))
+        pos = torch.cat(parts)
+        # the segment's sink takes chunk 0's time; past the trained offset the current chunk stays in the last slot and the history slides with it
+        origin = self.sink(self.segment(current))
+        shift = self._time(0) - self._time(origin)
+        if c != origin and current - origin > STREAM_ROPE_MAX_CHUNK_OFFSET:
+            shift = self._time(origin + STREAM_ROPE_MAX_CHUNK_OFFSET) + shift - self._time(current)
+        pos[:, 0] += shift
+        return pos
+
+    def full_history(self, c):
+        sink = self.sink(self.segment(c))
+        return ({sink} if sink < c else set()) | set(range(max(0, c - STREAM_LATEST_CHUNKS + 1), c))
+
+    def audio_history(self, c):
+        return set(range(max(0, c - STREAM_AUDIO_LATEST_CHUNKS + 1), c))
+
+    def history(self, c):
+        """Committed entries chunk c attends to; a prompt switch starts over from the sink."""
+        segment = self.segment(c)
+        if c == self.segment_starts[segment]:
+            sink = self.sink(segment)
+            keys = [("video", sink), ("audio", sink)] if sink < c else []
+        else:
+            full = self.full_history(c)
+            keys = []
+            for i in sorted(full | self.audio_history(c)):
+                if i in full:
+                    keys.append(("video", i))
+                keys.append(("audio", i))
+        # chunks past the end of a shorter audio stream commit no audio entry
+        return [(kind, i) for kind, i in keys if kind == "video" or self.chunks[i][3] > self.chunks[i][2]]
+
+    def keeps(self, c, key):
+        # after chunk c commits keep what chunk c + 1 attends to; older chunks keep their audio rows only
+        kind, i = key
+        return i in self.full_history(c + 1) or (kind == "audio" and i in self.audio_history(c + 1))
+
+    def chunk_slots(self):
+        """{kind: (slots, rows)} for the committed chunks: the most entries alive at once, a commit reusing the slots of the entries it drops."""
+        committed = self.chunks[:-1]  # the last chunk is never committed
+        alive, peak = set(), {"video": 0, "audio": 0}
+        for c, (f0, f1, a0, a1) in enumerate(committed):
+            alive = {key for key in alive if self.keeps(c, key)} | {("video", c)} | ({("audio", c)} if a1 > a0 else set())
+            for kind in peak:
+                peak[kind] = max(peak[kind], sum(k == kind for k, _ in alive))
+        rows = {"video": max((f1 - f0) * self.frame.shape[0] for f0, f1, _, _ in committed),
+                "audio": max(2 * (a1 - a0) for _, _, a0, a1 in committed)} if committed else {}
+        return {kind: (peak[kind], rows[kind]) for kind in peak if peak[kind]}
+
+
+def _quantize_kv(t):
+    qdata, params = quantize_cache(t, "int8")
+    return comfy.quant_ops.QuantizedTensor(qdata, "TensorWiseINT8Layout", params)
+
+
+class StreamCache:
+    """Per-block int8 (K, V) of one CFG branch's committed entries: ("global" | "reference" | "prompt" | "video" | "audio", index).
+    Each entry takes a writable slot sized for its kind's longest entry, so dynamic VRAM pages the cache like weights."""
+
+    def __init__(self, plan, num_blocks, heads, head_dim, dtype, slots):
+        self.plan = plan
+        # no `dtype` attribute: _apply_model casts every extra cond that has one
+        self.heads, self.head_dim, self.kv_dtype = heads, head_dim, dtype
+        self.templates = {}
+        self.free = {kind: [nn.ModuleList([comfy.ops.WritableWeight((comfy.memory_management.vram_aligned_size(self.template(rows)),), torch.uint8)
+                                           for _ in range(num_blocks)]) for _ in range(count)]
+                     for kind, (count, rows) in slots.items()}
+        self.slots = [slot for kind_slots in self.free.values() for slot in kind_slots]
+        self.entries = {}  # key -> (slot, rows)
+        self.fixed_positions = {}
+        self.prompt = None
+
+    def template(self, rows):
+        # meta (K, V) of one entry; any entry reinterprets the front of its slot's buffer
+        if rows not in self.templates:
+            self.templates[rows] = [_quantize_kv(torch.empty((rows * self.heads, self.head_dim), device="meta", dtype=self.kv_dtype)) for _ in range(2)]
+        return self.templates[rows]
+
+    def claim(self, key, rows):
+        kind, c = key
+        if kind in ("video", "audio"):
+            # committing chunk c drops what chunk c + 1 won't attend to; it writes into those slots, each block reading its prefix first
+            for old in [k for k in self.entries if k[0] in ("video", "audio") and not self.plan.keeps(c, k)]:
+                self.release(old)
+        self.entries[key] = (self.free[kind].pop(), rows)
+        return self.entries[key]
+
+    def release(self, key):
+        slot, _ = self.entries.pop(key)
+        self.free[key[0]].append(slot)
+
+    @contextlib.contextmanager
+    def layer(self, i, device, read, write):
+        """Block i's (K, V) views of the read entries and of the entries being written; a written entry can share a read entry's slot."""
+        with contextlib.ExitStack() as stack:
+            layers = list(dict.fromkeys(slot[i] for slot, _ in read + write))
+            written = [slot[i] for slot, _ in write]
+            unprefetched = [layer for layer in layers if layer.comfy_cast_weights and not hasattr(layer, "_prefetch")]
+            if unprefetched:
+                stack.callback(comfy.model_prefetch.cleanup_prefetched_modules, self, unprefetched)
+                comfy.model_prefetch.pin_modules(unprefetched, device)
+            values = {layer: stack.enter_context(layer.access(device, write=layer in written))[0] for layer in layers}
+            views = [comfy.memory_management.interpret_gathered_like(self.template(rows), values[slot[i]]) for slot, rows in read + write]
+            yield views[:len(read)], views[len(read):]
+
+    def positions(self, key, current):
+        kind, i = key
+        if kind in ("video", "audio"):
+            return self.plan.positions(i, current, (kind,))
+        return self.fixed_positions[key]
+
+
+def _rows_mod_index(rows_t, tag, t_row):
+    # per-row timestep values -> per-row mod-row indices into the t_emb table
+    levels = rows_t.unique()
+    base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
+    return base[torch.searchsorted(levels, rows_t)]
+
+
+def _masked_rows_t(m, sigma, t, t_pin):
+    # mask value m puts a row at sigma = m * sigma_stream, fully kept rows pin at the cond timestep; (uniform t, per-row t)
+    if m is None:
+        return t, None
+    rows_t = (1.0 - m * sigma).clamp(max=t_pin)
+    if rows_t.unique().numel() == 1:
+        return float(rows_t[0]), None
+    return t, rows_t
+
+
 class MiniMaxH3Model(nn.Module):
     def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                  num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
@@ -677,6 +874,168 @@ def block_wrap(args):
         comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
         return h
 
+    def _stream_attention(self, attn, x, q_table, k_table, prefix, store, split, rope_freqs=None, transformer_options={}):
+        s = x.shape[0]
+        q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
+        q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
+        k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))
+        v = v.view(s, attn.heads, attn.head_dim)
+        if prefix:
+            k = torch.cat([e[0].dequantize().view(-1, attn.heads, attn.head_dim) for e in prefix] + [k])
+            v = torch.cat([e[1].dequantize().view(-1, attn.heads, attn.head_dim) for e in prefix] + [v])
+        if store:
+            # after the prefix read: the stored entries may overwrite slots of entries this commit drops
+            for (dest_k, dest_v), a, b in zip(store, k[-s:].split(split), v[-s:].split(split)):
+                dest_k.copy_(_quantize_kv(a))
+                dest_v.copy_(_quantize_kv(b))
+        rot = q_table.shape[-3] * 2
+        comfy.quant_ops.ck.apply_rope_split_half1_(q.unsqueeze(0)[..., :rot], q_table)
+        comfy.quant_ops.ck.apply_rope_split_half1_(k.unsqueeze(0)[..., :rot], k_table)
+        q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
+        k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
+        v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
+        out = optimized_attention(q, k, v, attn.heads, preferred_attention=attn.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options)
+        return attn.out_proj(out.squeeze(0))
+
+    def _stream_pass(self, h, t_emb, mod_segments, positions, cache, keys, current, commit, transformer_options):
+        """Run the blocks over rows h attending to the cached entries `keys` and to themselves; commit caches the K/V of h's (key, rows) runs."""
+        device = h.device
+        key_positions = torch.cat([cache.positions(key, current) for key in keys] + [positions])
+        k_table = rope_rotation_table(self.rope_freqs(key_positions, device), h.dtype)
+        q_table = k_table[:, k_table.shape[1] - h.shape[0]:]
+        read = [cache.entries[key] for key in keys]
+        write = [cache.claim(key, n) for key, n in commit]
+        # a slot that is read and then rewritten keeps its contents
+        for entries, read_before_write in ((write, False), (read, True)):
+            for slot, _ in entries:
+                for layer in slot:
+                    layer.read_before_write = read_before_write
+        split = [n for _, n in commit]
+        units = [(block, *dict.fromkeys(slot[i] for slot, _ in read + write)) for i, block in enumerate(self.blocks)]
+        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(units, device, transformer_options)
+        for i, block in enumerate(self.blocks):
+            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
+            transformer_options["block_index"] = i
+            with cache.layer(i, device, read, write) as (prefix, store):
+                attention = functools.partial(self._stream_attention, block.attn, q_table=q_table, k_table=k_table, prefix=prefix, store=store, split=split)
+                h = block(h, t_emb, mod_segments, None, transformer_options=transformer_options, attention=attention)
+            # drop the slot views before leaving the block's allocation scope
+            del attention, prefix, store
+        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
+        return h
+
+    def _stream_text(self, text, tags, positions, cache, keys, store_key, transformer_options):
+        # prompts are cached clean, t = 1, with the presentation's modality tags
+        n = text.shape[0]
+        t_emb = self._time_embedding([1.0], text.device, text.dtype)
+        mod_segments = _tag_runs(0, n, 0, tags) if tags is not None else [(0, n, SEG_TAG["text"])]
+        self._stream_pass(text.clone(), t_emb, mod_segments, positions, cache, keys, 0, [(store_key, n)], transformer_options)
+        cache.fixed_positions[store_key] = positions
+
+    def _stream_conditions(self, video_x, audio_x, context, payload, cache, vis_aug, aud_aug, transformer_options):
+        n = context.shape[1]
+        positions = torch.zeros(n, 3, dtype=torch.float64)
+        positions[:, 0] = torch.arange(n, dtype=torch.float64)
+        self._stream_text(context[0], payload.get("text_token_tags"), positions, cache, [], ("global", 0), transformer_options)
+        refs = payload.get("refs")
+        if not refs:
+            return
+        # the reference rows follow the prompt as in ref2va and attend to it: visual refs at the cond timestep, audio refs clean
+        layout = PackedLayout(n, 0, video_x.shape[3], video_x.shape[4], 0, refs=refs)
+        h = self._embed_and_pack(video_x[:, :, :0], audio_x[..., :0], context, layout, payload, transformer_options)[n:]
+        seg_t = {"ref_img": vis_aug, "ref_audio": aud_aug}
+        unique_t = sorted(set(seg_t.values()))
+        t_row = {t: i for i, t in enumerate(unique_t)}
+        mod_segments = [(a - n, b - n, t_row[seg_t[kind]] * 3 + SEG_TAG[kind]) for a, b, kind in layout.segments if kind in seg_t]
+        positions = layout.position_ids[n:]
+        t_emb = self._time_embedding(unique_t, video_x.device, context.dtype)
+        self._stream_pass(h, t_emb, mod_segments, positions, cache, [("global", 0)], 0, [(("reference", 0), h.shape[0])], transformer_options)
+        cache.fixed_positions[("reference", 0)] = positions
+
+    def stream_cache(self, latent_shapes, text_len, payload, dtype):
+        """The empty StreamCache of one CFG branch, with slots for everything its stream commits."""
+        if payload.get("keyframes"):
+            raise ValueError("Sampler MiniMax H3 Streaming doesn't support guide frames: remove first_frame/last_frame and MiniMax H3 Add Guide.")
+        video_shape, audio_t = latent_shapes[0], latent_shapes[1][-1]
+        _, ph, pw = self.patch_size
+        lat_h, lat_w = -(-video_shape[3] // ph) * ph, -(-video_shape[4] // pw) * pw
+        motion = payload.get("motion_prompts", [])
+        plan = StreamPlan(video_shape[2], lat_h, lat_w, audio_t, [start for _, _, start in motion] or [0])
+        slots = {"global": (1, text_len)} | plan.chunk_slots()
+        if payload.get("refs"):
+            slots["reference"] = (1, PackedLayout(text_len, 0, lat_h, lat_w, 0, refs=payload["refs"]).position_ids.shape[0] - text_len)
+        if motion:
+            slots["prompt"] = (1, max(embeds.shape[0] for embeds, _, _ in motion))
+        attn = self.blocks[0].attn
+        return StreamCache(plan, len(self.blocks), attn.heads, attn.head_dim, dtype, slots)
+
+    def _forward_stream(self, video_x, audio_x, context, payload, stream, cache, sigma_v, t_v, t_a, shift_v, shift_a, vis_aug, aud_aug,
+                        transformer_options, denoise_mask=None, audio_denoise_mask=None):
+        """One call of the streaming sampler: denoise or commit chunk stream.chunk; the rest of the latent gets zero velocity."""
+        device, dtype = video_x.device, context.dtype
+        lat_h, lat_w = video_x.shape[3], video_x.shape[4]
+        motion = payload.get("motion_prompts", [])
+        if ("global", 0) not in cache.entries:
+            self._stream_conditions(video_x, audio_x, context, payload, cache, vis_aug, aud_aug, transformer_options)
+        plan = cache.plan
+        c = stream.chunk
+        keys = [key for key in (("global", 0), ("reference", 0)) if key in cache.entries]
+        segment = plan.segment(c)
+        if motion and not stream.commit:
+            if cache.prompt != segment:
+                if cache.prompt is not None:
+                    cache.release(("prompt", cache.prompt))
+                embeds, tags, _ = motion[segment]
+                positions = torch.zeros(embeds.shape[0], 3, dtype=torch.float64)
+                positions[:, 0] = STREAM_PROMPT_ORIGIN + torch.arange(embeds.shape[0], dtype=torch.float64)
+                self._stream_text(embeds, tags, positions, cache, keys, ("prompt", segment), transformer_options)
+                cache.prompt = segment
+            keys = keys + [("prompt", segment)]
+        keys = keys + plan.history(c)
+
+        f0, f1, a0, a1 = plan.chunks[c]
+        video_rows = patchify_video(video_x[:, :, f0:f1].to(torch.float32), self.patch_size)
+        audio_rows = pack_audio(audio_x[..., a0:a1].to(torch.float32))
+        h = torch.cat([self.video_patch_proj(video_rows).to(dtype), self.audio_patch_proj(audio_rows).to(dtype)])
+        nv, ns = video_rows.shape[0], h.shape[0]
+        if stream.commit:
+            # the committing pass sees the finished chunk as clean
+            video_t, video_rows_t, audio_t, audio_rows_t = 1.0, None, 1.0, None
+        else:
+            m = None
+            if denoise_mask is not None:
+                m = mask_row_values(denoise_mask[0, 0, f0:f1].to(torch.float32), f1 - f0, lat_h, lat_w)
+            video_t, video_rows_t = _masked_rows_t(m, float(sigma_v), t_v, max(t_v, VISUAL_COND_TIMESTEP))
+            m = None
+            if audio_denoise_mask is not None:
+                m = audio_denoise_mask[0, 0, :, a0:a1].to(torch.float32).reshape(-1)
+                m = None if bool((m >= 1.0 - 1e-3).all()) else m
+            audio_t, audio_rows_t = _masked_rows_t(m, 1.0 - t_a, t_a, max(t_a, AUDIO_COND_TIMESTEP))
+        unique_t = {video_t, audio_t}
+        for rows_t in (video_rows_t, audio_rows_t):
+            if rows_t is not None:
+                unique_t |= set(rows_t.unique().tolist())
+        unique_t = sorted(unique_t)
+        t_row = {t: i for i, t in enumerate(unique_t)}
+        video_mod = t_row[video_t] * 3 if video_rows_t is None else _rows_mod_index(video_rows_t, 0, t_row)
+        audio_mod = t_row[audio_t] * 3 + 2 if audio_rows_t is None else _rows_mod_index(audio_rows_t, 2, t_row)
+        t_emb = self._time_embedding(unique_t, device, dtype)
+        commit = []
+        if stream.commit:
+            commit = [(("video", c), nv), (("audio", c), ns - nv)] if ns > nv else [(("video", c), nv)]
+        h = self._stream_pass(h, t_emb, [(0, nv, video_mod), (nv, ns, audio_mod)], plan.positions(c, c), cache, keys, c, commit, transformer_options)
+
+        video_out = torch.zeros(video_x.shape, dtype=torch.float32, device=device)
+        audio_out = torch.zeros(audio_x.shape, dtype=torch.float32, device=device)
+        if stream.commit:
+            return video_out, audio_out
+        grids = (pdd_grid(self.final_layer.pdd_steps, shift_v), pdd_grid(self.final_layer.pdd_steps, shift_a))
+        v, a = self.final_layer(h, t_emb, (0, nv, video_mod // 3), (nv, ns, audio_mod // 3), sigma_v,
+                                transformer_options.get("sample_sigmas"), grids)
+        video_out[:, :, f0:f1] = unpatchify_video(v, f1 - f0, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
+        audio_out[..., a0:a1] = unpack_audio(a)
+        return video_out, audio_out
+
     def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
         # the sampler carries the audio as (sigma_v / sigma_a) * x_audio; undo it outside
         # the wrappers so they and the network see the stream's own latent and velocity
@@ -720,7 +1079,8 @@ def forward(self, x, timestep, context, transformer_options={}, minimax_payload=
                       + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1])
         return out
 
-    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
+    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None,
+                 minimax_stream_cache=None, **kwargs):
         video_x, audio_x = x[0], x[1]
         orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
         video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
@@ -752,46 +1112,32 @@ def _forward(self, x, timestep, context, transformer_options={}, minimax_payload
         # distinct timesteps are known analytically: text/pad follow video, cond rows pin near 1
         vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
         aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
+
+        stream = transformer_options.get("minimax_h3_stream")
+        if stream is not None:
+            video_out, audio_out = self._forward_stream(video_x, audio_x, context, payload, stream, minimax_stream_cache, sigma_v, t_v, t_a, shift_v, shift_a,
+                                                        vis_aug, aud_aug, transformer_options, denoise_mask, audio_denoise_mask)
+            return [-video_out[:, :, :orig_t, :orig_h, :orig_w].to(video_x.dtype), -audio_out.to(audio_x.dtype)]
+
         seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                  "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                  "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}
 
-        # masked rows run at their own strength: mask value m puts a row at sigma = m * sigma_stream,
-        # so its label is 1 - m * sigma, clamped at the cond timestep for fully preserved rows
-        t_pin_v = max(t_v, VISUAL_COND_TIMESTEP)
-        t_pin_a = max(t_a, AUDIO_COND_TIMESTEP)
-        video_rows_t = None
-        audio_rows_t = None
+        m = None
         if denoise_mask is not None:
             m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
-            if m is not None:
-                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
-                if rows_t.unique().numel() == 1:
-                    seg_t["video"] = float(rows_t[0])
-                else:
-                    video_rows_t = rows_t
+        seg_t["video"], video_rows_t = _masked_rows_t(m, float(sigma_v), t_v, max(t_v, VISUAL_COND_TIMESTEP))
+        m = None
         if audio_denoise_mask is not None:
             m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
-            if not bool((m >= 1.0 - 1e-3).all()):
-                sigma_a = 1.0 - t_a
-                rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
-                if rows_t.unique().numel() == 1:
-                    seg_t["audio"] = float(rows_t[0])
-                else:
-                    audio_rows_t = rows_t
+            m = None if bool((m >= 1.0 - 1e-3).all()) else m
+        seg_t["audio"], audio_rows_t = _masked_rows_t(m, 1.0 - t_a, t_a, max(t_a, AUDIO_COND_TIMESTEP))
 
         unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
                           | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
                           | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set()))
         t_row = {t: i for i, t in enumerate(unique_t)}
 
-        def rows_to_mod_index(rows_t, tag):
-            # per-row timestep values -> per-row mod-row indices into the t_emb table
-            levels = rows_t.unique()
-            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()],
-                                dtype=torch.long, device=rows_t.device)
-            return base[torch.searchsorted(levels, rows_t)]
-
         text_tags = payload.get("text_token_tags")
         mod_segments = []
         for a, b, kind in layout.segments:
@@ -799,9 +1145,9 @@ def rows_to_mod_index(rows_t, tag):
             if kind == "text" and text_tags is not None:
                 mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
             elif kind == "video" and video_rows_t is not None:
-                mod_segments.append((a, b, rows_to_mod_index(video_rows_t, SEG_TAG[kind])))
+                mod_segments.append((a, b, _rows_mod_index(video_rows_t, SEG_TAG[kind], t_row)))
             elif kind == "audio" and audio_rows_t is not None:
-                mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, SEG_TAG[kind])))
+                mod_segments.append((a, b, _rows_mod_index(audio_rows_t, SEG_TAG[kind], t_row)))
             else:
                 mod_segments.append((a, b, row_base + SEG_TAG[kind]))
 
@@ -813,11 +1159,11 @@ def rows_to_mod_index(rows_t, tag):
         va, vb, _ = next(s for s in layout.segments if s[2] == "video")
         aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
         if video_rows_t is not None:
-            video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3)
+            video_seg = (va, vb, _rows_mod_index(video_rows_t, 0, t_row) // 3)
         else:
             video_seg = (va, vb, t_row[seg_t["video"]])
         if audio_rows_t is not None:
-            audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3)
+            audio_seg = (aa, ab, _rows_mod_index(audio_rows_t, 0, t_row) // 3)
         else:
             audio_seg = (aa, ab, t_row[seg_t["audio"]])
         grids = (pdd_grid(self.final_layer.pdd_steps, shift_v), pdd_grid(self.final_layer.pdd_steps, shift_a))
diff --git a/comfy/model_base.py b/comfy/model_base.py
index d47cff4ce8b..96ec0a03296 100644
--- a/comfy/model_base.py
+++ b/comfy/model_base.py
@@ -2307,6 +2307,12 @@ def extra_conds(self, **kwargs):
         if refs is not None:
             payload["refs"] = refs
         payload.update(self._cond_latents(keyframes, refs))
+        motion = kwargs.get("minimax_motion_prompts", None)
+        if motion is not None:
+            # streaming motion prompts (refined once, like the prompt) and the chunk each one starts at
+            payload["motion_prompts"] = [(self.diffusion_model.preprocess_text_embeds(
+                p["cross_attn"].to(device=kwargs["device"], dtype=self.get_dtype_inference()))[0], p["tags"], p["start"])
+                for p in motion]
         if kwargs.get("minimax_visual_cond_noise_aug", None) is not None:
             payload["visual_cond_noise_aug"] = kwargs["minimax_visual_cond_noise_aug"]
         if kwargs.get("minimax_audio_cond_noise_aug", None) is not None:
@@ -2329,6 +2335,17 @@ def extra_conds(self, **kwargs):
         out['minimax_payload'] = MiniMaxH3Payload(payload)
         return out
 
+    def stream_writable_model(self, conds):
+        """K/V cache model of a streaming run: every cond streams with its own StreamCache, handed to the forward in its model conds."""
+        caches = []
+        for conditions in conds.values():
+            for cond in conditions:
+                cond["model_conds"] = c = cond["model_conds"].copy()
+                cache = self.diffusion_model.stream_cache(self.latent_shapes, c["c_crossattn"].cond.shape[1], c["minimax_payload"].cond, self.get_dtype_inference())
+                c["minimax_stream_cache"] = comfy.conds.CONDConstant(cache)
+                caches.append(cache)
+        return comfy.ldm.qwen_image21.model.KVCacheModel([slot for cache in caches for slot in cache.slots])
+
     @staticmethod
     def _cond_latents(keyframes, refs):
         # condition latents in packed-layout order: keyframes, then references
diff --git a/comfy_extras/nodes_minimax_h3.py b/comfy_extras/nodes_minimax_h3.py
index 48e73837183..bdb885189a6 100644
--- a/comfy_extras/nodes_minimax_h3.py
+++ b/comfy_extras/nodes_minimax_h3.py
@@ -11,22 +11,28 @@
 
 import math
 import re
+from types import SimpleNamespace
 
 import torch
 import torch.nn.functional as F
+from tqdm.auto import trange
 import comfy.audio
 
 import nodes
+import comfy.k_diffusion.sampling
 import comfy.model_management
 import comfy.model_prefetch
 import comfy.model_sampling
+import comfy.model_state
 import comfy.nested_tensor
 import comfy.patcher_extension
+import comfy.samplers
 import comfy.utils
 import node_helpers
-from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
+from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE, stream_chunks
 from comfy.ldm.minimax.vae import IMAGENET_MEAN
 from comfy_api.latest import ComfyExtension, io
+from comfy_api.latest._io import _DynamicGroup
 from comfy_extras.nodes_model_merging import ModelMergeBlocks
 
 CANVAS_MULTIPLE = 32
@@ -525,6 +531,8 @@ def prepare_control_latent(self, target_shape):
         self.control_latent_shape = target_shape
 
     def diffusion_model_wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
+        if "minimax_h3_stream" in transformer_options:
+            raise ValueError("MiniMax H3 Fun ControlNet doesn't work with Sampler MiniMax H3 Streaming.")
         sigmas = transformer_options.get("sigmas")
         sigma = float(sigmas[0]) if sigmas is not None else float(timestep.flatten()[0]) / 1000.0
         self.active = self.sigma_end <= sigma <= self.sigma_start
@@ -817,6 +825,100 @@ def execute(cls, clip, prompt, width, height, vae=None, images=None) -> io.NodeO
         return io.NodeOutput(cond, _av_latent(latent_width, latent_height, 1, 2))
 
 
+class MiniMaxH3MotionPrompts(io.ComfyNode):
+    @classmethod
+    def define_schema(cls):
+        return io.Schema(
+            node_id="MiniMaxH3MotionPrompts",
+            display_name="MiniMax H3 Motion Prompts",
+            category="model/conditioning/minimax",
+            description="Motion prompts for streaming H3 models (SenseNova-Realita). The rows play in order under the global prompt, "
+                        "each for its frames, and the last one runs to the end. Sample with Sampler MiniMax H3 Streaming.",
+            inputs=[
+                io.Conditioning.Input("positive", tooltip="Global prompt with the reference image: character, scene and voice."),
+                io.Clip.Input("clip"),
+                _DynamicGroup.Input("motion_prompts", template=[
+                    io.String.Input("prompt", multiline=True, dynamic_prompts=True),
+                    io.Int.Input("frames", default=85, min=17, max=3600, step=17,
+                                 tooltip="Frames this prompt plays. Switches land on 17-frame chunks (85 = ~3.5 s at 24 fps). Ignored on the last row, which runs to the end."),
+                ], min=1, max=20, group_name="Motion prompt"),
+            ],
+            outputs=[io.Conditioning.Output(display_name="positive")],
+        )
+
+    @classmethod
+    def execute(cls, positive, clip, motion_prompts: list[dict]) -> io.NodeOutput:
+        prompts, start = [], 0
+        for row in motion_prompts:
+            if row["prompt"] is None:
+                continue
+            cond = clip.encode_from_tokens_scheduled(clip.tokenize(row["prompt"]))
+            prompts.append({"cross_attn": cond[0][0], "tags": cond[0][1].get("minimax_token_tags"), "start": start})
+            start += row["frames"] // 17
+        return io.NodeOutput(node_helpers.conditioning_set_values(positive, {"minimax_motion_prompts": prompts}))
+
+
+def sample_minimax_h3_streaming(model, x, sigmas, extra_args=None, callback=None, disable=None):
+    """Block-causal chunk streaming: every chunk runs all sigmas as x0 plus fresh noise, then a clean pass
+    commits it to the model's KV cache. The model computes only the current chunk of the full latent."""
+    noise_sampler = comfy.k_diffusion.sampling.default_noise_sampler(x, seed=extra_args.get("seed", None))
+    guider = model.inner_model
+    model_sampling = guider.model_patcher.get_model_object("model_sampling")
+    video_shape, audio_shape = guider.inner_model.latent_shapes
+    chunks = stream_chunks(video_shape[2], audio_shape[-1])
+    # the K/V caches load as a writable model that dynamic VRAM pages like weights, released when the node ends
+    state = comfy.model_state.ModelState()
+    state.load(guider.inner_model.stream_writable_model(guider.conds), x.device)
+    comfy.model_management.register_ephemeral_model(state)
+    transformer_options = extra_args["model_options"].setdefault("transformer_options", {})
+    # not a dict: calc_cond_batch rebuilds nested dicts of transformer_options on every call
+    stream = SimpleNamespace(chunk=0, commit=False)
+    transformer_options["minimax_h3_stream"] = stream
+    s_in = x.new_ones([x.shape[0]])
+    steps = len(sigmas) - 1
+    try:
+        for c in trange(len(chunks), disable=disable):
+            f0, f1, a0, a1 = chunks[c]
+            video_mask = torch.zeros(video_shape, dtype=torch.bool, device=x.device)
+            video_mask[:, :, f0:f1] = True
+            audio_mask = torch.zeros(audio_shape, dtype=torch.bool, device=x.device)
+            audio_mask[..., a0:a1] = True
+            chunk_mask = comfy.utils.pack_latents([video_mask, audio_mask])[0]
+            stream.chunk = c
+            stream.commit = False
+            for i in range(steps):
+                denoised = torch.where(chunk_mask, model(x, sigmas[i] * s_in, **extra_args), x)
+                if callback is not None:
+                    callback({"x": x, "i": (c * steps + i) // len(chunks), "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
+                if sigmas[i + 1] > 0:
+                    denoised = model_sampling.noise_scaling(sigmas[i + 1], noise_sampler(sigmas[i], sigmas[i + 1]), denoised)
+                x = torch.where(chunk_mask, denoised, x)
+            if c + 1 < len(chunks):
+                stream.commit = True
+                model(x, 0 * s_in, **extra_args)
+    finally:
+        transformer_options.pop("minimax_h3_stream", None)
+    return x
+
+
+class SamplerMiniMaxH3Streaming(io.ComfyNode):
+    @classmethod
+    def define_schema(cls):
+        return io.Schema(
+            node_id="SamplerMiniMaxH3Streaming",
+            display_name="Sampler MiniMax H3 Streaming",
+            category="model/sampling/samplers",
+            description="Block-causal chunk sampler for streaming H3 models (SenseNova-Realita): every 17-frame chunk runs all sigmas, "
+                        "then a clean pass caches it for the chunks after it. Realita: simple 4 steps, ModelSamplingMiniMaxH3 5 / 3, cfg 1.",
+            inputs=[],
+            outputs=[io.Sampler.Output()],
+        )
+
+    @classmethod
+    def execute(cls) -> io.NodeOutput:
+        return io.NodeOutput(comfy.samplers.KSAMPLER(sample_minimax_h3_streaming))
+
+
 class MiniMaxH3Extension(ComfyExtension):
     async def get_node_list(self):
         return [
@@ -824,6 +926,8 @@ async def get_node_list(self):
             MiniMaxH3ImageToVideo,
             MiniMaxH3AddGuide,
             MiniMaxH3ReferenceToVideo,
+            MiniMaxH3MotionPrompts,
+            SamplerMiniMaxH3Streaming,
             ModelMergeMiniMaxH3,
             MiniMaxH3SigmaShift,
             MiniMaxH3FunControlNetApply,
'''


def _parse_unified_diff_hunks(diff_text: str) -> dict[str, list[tuple[str, str]]]:
    """Parse a multi-file git unified diff into {relpath: [(old, new), ...]}."""
    files: dict[str, list[tuple[str, str]]] = {}
    cur_file: str | None = None
    cur_old: list[str] | None = None
    cur_new: list[str] | None = None

    def flush() -> None:
        nonlocal cur_old, cur_new
        if cur_file is not None and cur_old is not None and cur_new is not None:
            files.setdefault(cur_file, []).append(("".join(cur_old), "".join(cur_new)))
        cur_old = cur_new = None

    for line in diff_text.splitlines(keepends=True):
        if line.startswith("diff --git "):
            flush()
            cur_file = line.split(" b/", 1)[1].strip()
        elif line.startswith("@@ "):
            flush()
            cur_old, cur_new = [], []
        elif cur_old is not None and cur_new is not None:
            if line.startswith(" "):
                cur_old.append(line[1:])
                cur_new.append(line[1:])
            elif line.startswith("-"):
                cur_old.append(line[1:])
            elif line.startswith("+"):
                cur_new.append(line[1:])
    flush()
    return files


def _patch_comfy_realita_source(relpath: str, source: str, hunks: list[tuple[str, str]]) -> tuple[str, bool]:
    """Apply PR #18366 hunks to one ComfyUI source file, failing closed on drift."""
    markers = _REALITA_STREAMING_UPSTREAM_MARKERS.get(relpath, ())
    if markers and all(marker in source for marker in markers):
        return source, False
    updated = source
    for idx, (old, new) in enumerate(hunks):
        old_count = updated.count(old)
        if old_count != 1:
            raise RuntimeError(
                f"SenseNova-Realita ComfyUI patch failed on {relpath} hunk {idx} "
                f"(expected 1 match, found {old_count})"
            )
        updated = updated.replace(old, new, 1)
    return updated, True


def patch_comfy_realita_streaming(comfy_dir: Path) -> bool:
    """Apply SenseNova-Realita V1.0 streaming nodes & model path (ComfyUI PR #18366).

    Returns True when any ComfyUI file was updated, False when already patched or
    already present upstream. Validates and compiles every modified file before
    atomically replacing it.
    """
    root = Path(comfy_dir)
    hunks_by_file = _parse_unified_diff_hunks(_REALITA_STREAMING_DIFF)
    staged: list[tuple[Path, str]] = []
    for relpath, hunks in hunks_by_file.items():
        target = root / relpath
        if not target.is_file():
            raise RuntimeError(f"ComfyUI file required for SenseNova-Realita patch is missing: {target}")
        original = target.read_text(encoding="utf-8")
        patched, changed = _patch_comfy_realita_source(relpath, original, hunks)
        if changed:
            compile(patched, str(target), "exec")
            staged.append((target, patched))
    if not staged:
        return False
    for target, patched in staged:
        temporary = target.with_name(target.name + ".h3-patch")
        try:
            temporary.write_text(patched, encoding="utf-8")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(
        f"[h3-node-patch v{REALITA_STREAMING_PATCH_VERSION}] applied SenseNova-Realita "
        f"streaming support (ComfyUI PR #18366) to {len(staged)} file(s) in {root}"
    )
    return True


_KANDINSKY_FLASH_DETECTION_OLD = """\
    kandinsky_imagesr_keys = ('visual_embeddings.in_layer.bias', 'visual_transformer_blocks.0.feed_forward.in_layer.weight', 'visual_transformer_blocks.0.visual_modulation_table')
    if all('{}{}'.format(key_prefix, k) in state_dict_keys for k in kandinsky_imagesr_keys): # text-free Kandinsky 5 with baked modulation
        dit_config = {}
        dit_config["image_model"] = "kandinsky5"
        dit_config["use_text"] = False
        dit_config["model_dim"] = state_dict['{}visual_embeddings.in_layer.bias'.format(key_prefix)].shape[0]
        dit_config["ff_dim"] = state_dict['{}visual_transformer_blocks.0.feed_forward.in_layer.weight'.format(key_prefix)].shape[0]
        dit_config["num_visual_blocks"] = count_blocks(state_dict_keys, '{}visual_transformer_blocks.'.format(key_prefix) + '{}.')
        return dit_config
"""

_KANDINSKY_FLASH_DETECTION_NEW = """\
    kandinsky_imagesr_keys = ('visual_embeddings.in_layer.bias', 'visual_transformer_blocks.0.feed_forward.in_layer.weight', 'visual_transformer_blocks.0.visual_modulation_table')
    if all('{}{}'.format(key_prefix, k) in state_dict_keys for k in kandinsky_imagesr_keys): # text-free Kandinsky 5 with baked modulation
        dit_config = {}
        dit_config["image_model"] = "kandinsky5"
        dit_config["use_text"] = False
        dit_config["model_dim"] = state_dict['{}visual_embeddings.in_layer.bias'.format(key_prefix)].shape[0]
        dit_config["ff_dim"] = state_dict['{}visual_transformer_blocks.0.feed_forward.in_layer.weight'.format(key_prefix)].shape[0]
        num_visual_blocks = count_blocks(state_dict_keys, '{}visual_transformer_blocks.'.format(key_prefix) + '{}.')
        dit_config["num_visual_blocks"] = num_visual_blocks
        if '{}visual_transformer_blocks.0.self_attention.qkv.bias'.format(key_prefix) in state_dict_keys:
            dit_config["flash_layout"] = tuple(
                (
                    state_dict['{}visual_transformer_blocks.{}.self_attention.qkv.bias'.format(key_prefix, i)].shape[0] // (3 * 128),
                    state_dict['{}visual_transformer_blocks.{}.feed_forward.in_layer.weight'.format(key_prefix, i)].shape[0],
                )
                for i in range(num_visual_blocks)
            )
        return dit_config
"""

_KANDINSKY_FLASH_MODEL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """\
def attention(q, k, v, heads, transformer_options={}, preferred_attention=None):
    if isinstance(q, AttentionTensorContainer):
        q, k, v = q.take(), k.take(), v.take()
    q = AttentionTensorContainer(q.transpose(1, 2))
    k = AttentionTensorContainer(k.transpose(1, 2))
    v = AttentionTensorContainer(v.transpose(1, 2))
    return optimized_attention(
        q, k, v,
        heads=heads,
        preferred_attention=preferred_attention,
        skip_reshape=True,
        transformer_options=transformer_options
    )
""",
        """\
def attention(q, k, v, heads, transformer_options={}, preferred_attention=None):
    if isinstance(q, AttentionTensorContainer):
        q, k, v = q.take(), k.take(), v.take()
    q = AttentionTensorContainer(q.transpose(1, 2))
    k = AttentionTensorContainer(k.transpose(1, 2))
    v = AttentionTensorContainer(v.transpose(1, 2))
    return optimized_attention(
        q, k, v,
        heads=heads,
        preferred_attention=preferred_attention,
        skip_reshape=True,
        transformer_options=transformer_options
    )


def _flash_neighborhood_sdpa(q, k, v, window):
    bs, h, w, heads, d = q.shape
    out = torch.empty_like(q)

    def _span(i, n):
        end = min(i + 16, n)
        a = (torch.arange(i, end, device=q.device) - window // 2).clamp(0, n - window)
        left = max(0, min(i - window // 2, n - window))
        right = max(window, min(end + window // 2, n))
        delta = torch.arange(left, right, device=q.device)[None, :] - a[:, None]
        return slice(i, end), slice(left, right), (delta >= 0) & (delta < window)

    def _flat(t):
        return t.flatten(1, 2).transpose(1, 2)

    for i in range(0, h, 16):
        rows, kr, mr = _span(i, h)
        for j in range(0, w, 16):
            cols, kc, mc = _span(j, w)
            mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(mr.size(0) * mc.size(0), -1)
            y = torch.nn.functional.scaled_dot_product_attention(
                _flat(q[:, rows, cols]), _flat(k[:, kr, kc]), _flat(v[:, kr, kc]), attn_mask=mask
            )
            out[:, rows, cols] = y.transpose(1, 2).reshape(bs, mr.size(0), mc.size(0), heads, d)
    return out


def _flash_neighborhood_attention(q, k, v, spatial_hw):
    h, w = spatial_hw
    q2, k2, v2 = (t.unflatten(1, (h, w)) for t in (q, k, v))
    window = min(31, h, w)
    window -= 1 - (window % 2)
    if q2.is_cuda and window == 31:
        try:
            from natten.functional import na2d
            options = {}
            if torch.cuda.get_device_capability(q2.device) == (8, 9):
                options = {"backend": "cutlass-fna", "q_tile_shape": (16, 2), "kv_tile_shape": (16, 8)}
            return na2d(q2, k2, v2.contiguous(), kernel_size=(window, window), dilation=1, **options).flatten(1, 2)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            pass
    return _flash_neighborhood_sdpa(q2, k2, v2, window).flatten(1, 2)
""",
    ),
    (
        """\
class SelfAttention(nn.Module):
    def __init__(self, num_channels, head_dim, operation_settings=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        assert num_channels % head_dim == 0
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim

        operations = operation_settings.get("operations")
        self.to_query = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.to_key = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.to_value = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.query_norm = operations.RMSNorm(head_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.key_norm = operations.RMSNorm(head_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

        self.out_layer = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def _compute_qk(self, x, freqs, proj_fn, norm):
        result = proj_fn(x).view(*x.shape[:-1], self.num_heads, -1)
        if comfy.model_management.in_training:
            return apply_rope1(norm(result), freqs)
        scale, _, offload_stream = comfy.ops.cast_bias_weight(norm, result, offloadable=True)
        # the norms keep eps=None, for which F.rms_norm uses the float32 eps in half precision too
        result = comfy.quant_ops.ck.rms_rope1(result, freqs, scale, torch.finfo(torch.float32).eps)
        comfy.ops.uncast_bias_weight(norm, scale, None, offload_stream)
        return result

    def forward(self, x, freqs, transformer_options={}):
        q = self._compute_qk(x, freqs, self.to_query, self.query_norm)
        k = self._compute_qk(x, freqs, self.to_key, self.key_norm)
        v = self.to_value(x).view(*x.shape[:-1], self.num_heads, -1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        out = attention(q, k, v, self.num_heads, preferred_attention=self.comfy_attention, transformer_options=transformer_options)
        return self.out_layer(out)
""",
        """\
class SelfAttention(nn.Module):
    def __init__(self, num_channels, head_dim, num_heads=None, fused_qkv=False, operation_settings=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.fused_qkv = bool(fused_qkv)
        if self.fused_qkv:
            self.num_heads = int(num_heads)
            inner_dim = self.num_heads * head_dim
        else:
            assert num_channels % head_dim == 0
            self.num_heads = num_channels // head_dim
            inner_dim = num_channels
        self.head_dim = head_dim

        operations = operation_settings.get("operations")
        if self.fused_qkv:
            self.qkv = operations.Linear(num_channels, 3 * inner_dim, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        else:
            self.to_query = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
            self.to_key = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
            self.to_value = operations.Linear(num_channels, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.query_norm = operations.RMSNorm(head_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.key_norm = operations.RMSNorm(head_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

        self.out_layer = operations.Linear(inner_dim, num_channels, bias=True, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))

    def _apply_qk_norm_rope(self, result, freqs, norm):
        if comfy.model_management.in_training:
            return apply_rope1(norm(result), freqs)
        scale, _, offload_stream = comfy.ops.cast_bias_weight(norm, result, offloadable=True)
        # the norms keep eps=None, for which F.rms_norm uses the float32 eps in half precision too
        result = comfy.quant_ops.ck.rms_rope1(result, freqs, scale, torch.finfo(torch.float32).eps)
        comfy.ops.uncast_bias_weight(norm, scale, None, offload_stream)
        return result

    def _compute_qk(self, x, freqs, proj_fn, norm):
        return self._apply_qk_norm_rope(proj_fn(x).view(*x.shape[:-1], self.num_heads, -1), freqs, norm)

    def forward(self, x, freqs, transformer_options={}, spatial_hw=None):
        if self.fused_qkv:
            q_raw, k_raw, v_raw = self.qkv(x).chunk(3, dim=-1)
            q = self._apply_qk_norm_rope(q_raw.view(*x.shape[:-1], self.num_heads, -1), freqs, self.query_norm)
            k = self._apply_qk_norm_rope(k_raw.view(*x.shape[:-1], self.num_heads, -1), freqs, self.key_norm)
            v = v_raw.view(*x.shape[:-1], self.num_heads, -1)
            out = _flash_neighborhood_attention(q, k, v, spatial_hw).flatten(2)
            return self.out_layer(out)
        q = self._compute_qk(x, freqs, self.to_query, self.query_norm)
        k = self._compute_qk(x, freqs, self.to_key, self.key_norm)
        v = self.to_value(x).view(*x.shape[:-1], self.num_heads, -1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        out = attention(q, k, v, self.num_heads, preferred_attention=self.comfy_attention, transformer_options=transformer_options)
        return self.out_layer(out)
""",
    ),
    (
        """\
class TransformerDecoderBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, num_baked=0, operation_settings=None):
        super().__init__()
        self.baked = num_baked > 0
        if self.baked:
            # zero-text checkpoints ship the modulation and the constant cross attention output per baked timestep
            self.visual_modulation_table = nn.Parameter(torch.empty(num_baked, 6 * model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype")))
            self.xattn_bias_table = nn.Parameter(torch.empty(num_baked, model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype")))
        else:
            self.visual_modulation = Modulation(time_dim, model_dim, 9, operation_settings=operation_settings)

        operations = operation_settings.get("operations")
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)

        if not self.baked:
            self.cross_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
            self.cross_attention = CrossAttention(model_dim, head_dim, operation_settings=operation_settings)

        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)

    def forward(self, visual_embed, text_embed, time_embed, freqs, transformer_options={}):
        if self.baked:
            # time_embed holds the interpolation weights over the baked timesteps
            params = (time_embed @ comfy.ops.cast_to_input(self.visual_modulation_table, time_embed)).to(visual_embed.dtype).chunk(2, dim=-1)
        else:
            params = torch.chunk(self.visual_modulation(time_embed), 3, dim=-1)
        # self attention
        shift, scale, gate = get_shift_scale_gate(params[0])
        visual_out = apply_scale_shift_norm(self.self_attention_norm, visual_embed, scale, shift)
        visual_out = self.self_attention(visual_out, freqs, transformer_options=transformer_options)
""",
        """\
class TransformerDecoderBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, num_baked=0, num_heads=None, fused_qkv=False, operation_settings=None):
        super().__init__()
        self.baked = num_baked > 0
        if self.baked:
            # zero-text checkpoints ship the modulation and the constant cross attention output per baked timestep
            self.visual_modulation_table = nn.Parameter(torch.empty(num_baked, 6 * model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype")))
            self.xattn_bias_table = nn.Parameter(torch.empty(num_baked, model_dim, device=operation_settings.get("device"), dtype=operation_settings.get("dtype")))
        else:
            self.visual_modulation = Modulation(time_dim, model_dim, 9, operation_settings=operation_settings)

        operations = operation_settings.get("operations")
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.self_attention = SelfAttention(model_dim, head_dim, num_heads=num_heads, fused_qkv=fused_qkv, operation_settings=operation_settings)

        if not self.baked:
            self.cross_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
            self.cross_attention = CrossAttention(model_dim, head_dim, operation_settings=operation_settings)

        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False, device=operation_settings.get("device"), dtype=operation_settings.get("dtype"))
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=operation_settings)

    def forward(self, visual_embed, text_embed, time_embed, freqs, transformer_options={}, spatial_hw=None):
        if self.baked:
            # time_embed holds the interpolation weights over the baked timesteps
            params = (time_embed @ comfy.ops.cast_to_input(self.visual_modulation_table, time_embed)).to(visual_embed.dtype).chunk(2, dim=-1)
        else:
            params = torch.chunk(self.visual_modulation(time_embed), 3, dim=-1)
        # self attention
        shift, scale, gate = get_shift_scale_gate(params[0])
        visual_out = apply_scale_shift_norm(self.self_attention_norm, visual_embed, scale, shift)
        visual_out = self.self_attention(visual_out, freqs, transformer_options=transformer_options, spatial_hw=spatial_hw)
""",
    ),
    (
        """\
        axes_dims=(16, 24, 24), rope_scale_factor=(1.0, 2.0, 2.0), baked_timesteps=None,
        dtype=None, device=None, operations=None, **kwargs
""",
        """\
        axes_dims=(16, 24, 24), rope_scale_factor=(1.0, 2.0, 2.0), baked_timesteps=None, flash_layout=None,
        dtype=None, device=None, operations=None, **kwargs
""",
    ),
    (
        """\
        self.visual_transformer_blocks = nn.ModuleList(
            [TransformerDecoderBlock(model_dim, time_dim, ff_dim, head_dim, num_baked=num_baked, operation_settings=operation_settings) for _ in range(num_visual_blocks)]
        )
""",
        """\
        self.flash_layout = tuple(flash_layout) if flash_layout is not None else None
        if self.flash_layout is not None:
            self.visual_transformer_blocks = nn.ModuleList(
                [TransformerDecoderBlock(model_dim, time_dim, blk_ff, head_dim, num_baked=num_baked, num_heads=blk_heads, fused_qkv=True, operation_settings=operation_settings) for blk_heads, blk_ff in self.flash_layout]
            )
            self.bridge = operations.Linear(model_dim, model_dim, bias=False, device=device, dtype=dtype)
            self.bridge_bias = nn.Parameter(torch.empty(model_dim, device=device, dtype=dtype))
        else:
            self.visual_transformer_blocks = nn.ModuleList(
                [TransformerDecoderBlock(model_dim, time_dim, ff_dim, head_dim, num_baked=num_baked, operation_settings=operation_settings) for _ in range(num_visual_blocks)]
            )
""",
    ),
    (
        """\
        blocks_replace = patches_replace.get("dit", {})
        transformer_options["total_blocks"] = len(self.visual_transformer_blocks)
        transformer_options["block_type"] = "double"
        for i, block in enumerate(self.visual_transformer_blocks):
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return block(x=args["x"], context=args["context"], time_embed=args["time_embed"], freqs=args["freqs"], transformer_options=args.get("transformer_options"))
                visual_embed = blocks_replace[("double_block", i)]({"x": visual_embed, "context": context, "time_embed": block_time, "freqs": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})["x"]
            else:
                visual_embed = block(visual_embed, context, block_time, freqs=freqs, transformer_options=transformer_options)
""",
        """\
        spatial_hw = (visual_shape[2], visual_shape[3]) if self.flash_layout is not None else None
        blocks_replace = patches_replace.get("dit", {})
        transformer_options["total_blocks"] = len(self.visual_transformer_blocks)
        transformer_options["block_type"] = "double"
        for i, block in enumerate(self.visual_transformer_blocks):
            if self.flash_layout is not None and i == 35:
                visual_embed = visual_embed + self.bridge(visual_embed) + comfy.ops.cast_to_input(self.bridge_bias, visual_embed).to(visual_embed.dtype)
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return block(x=args["x"], context=args["context"], time_embed=args["time_embed"], freqs=args["freqs"], transformer_options=args.get("transformer_options"), spatial_hw=spatial_hw)
                visual_embed = blocks_replace[("double_block", i)]({"x": visual_embed, "context": context, "time_embed": block_time, "freqs": freqs, "transformer_options": transformer_options}, {"original_block": block_wrap})["x"]
            else:
                visual_embed = block(visual_embed, context, block_time, freqs=freqs, transformer_options=transformer_options, spatial_hw=spatial_hw)
""",
    ),
    (
        """\
        freqs = self.rope_encode_3d(t_len, h, w, device=x.device, dtype=x.dtype, transformer_options=transformer_options)
""",
        """\
        if self.flash_layout is not None and (x.shape[3] < 62 or x.shape[4] < 62):
            pad_h = max(0, 62 - x.shape[3])
            pad_w = max(0, 62 - x.shape[4])
            x = torch.nn.functional.pad(x.squeeze(2), (0, pad_w, 0, pad_h), mode="replicate").unsqueeze(2)
        if self.flash_layout is not None:
            freqs = self.rope_encode_3d(x.shape[2], x.shape[3], x.shape[4], device=x.device, dtype=x.dtype, transformer_options=transformer_options)
        else:
            freqs = self.rope_encode_3d(t_len, h, w, device=x.device, dtype=x.dtype, transformer_options=transformer_options)
""",
    ),
)


def _patch_comfy_kandinsky_imagesr_flash_sources(detection_src: str, model_src: str) -> tuple[str, str, bool]:
    """Patch ComfyUI's Kandinsky5 detector & model for Flash 2B (fail-closed on drift)."""
    det_patched = 'dit_config["flash_layout"]' in detection_src
    mod_patched = "def _flash_neighborhood_attention(" in model_src and "flash_layout=None" in model_src
    if det_patched and mod_patched:
        return detection_src, model_src, False

    new_det = detection_src
    if not det_patched:
        count = new_det.count(_KANDINSKY_FLASH_DETECTION_OLD)
        if count != 1:
            raise RuntimeError(
                f"Kandinsky ImageSR Flash patch failed on comfy/model_detection.py "
                f"(expected 1 match, found {count})"
            )
        new_det = new_det.replace(_KANDINSKY_FLASH_DETECTION_OLD, _KANDINSKY_FLASH_DETECTION_NEW, 1)

    new_mod = model_src
    if not mod_patched:
        for idx, (old, new) in enumerate(_KANDINSKY_FLASH_MODEL_REPLACEMENTS):
            count = new_mod.count(old)
            if count != 1:
                raise RuntimeError(
                    f"Kandinsky ImageSR Flash patch failed on comfy/ldm/kandinsky5/model.py "
                    f"hunk {idx} (expected 1 match, found {count})"
                )
            new_mod = new_mod.replace(old, new, 1)

    return new_det, new_mod, (new_det != detection_src or new_mod != model_src)


def patch_comfy_kandinsky_imagesr_flash(comfy_dir: Path) -> bool:
    """Add native Kandinsky ImageSR 2.0 Flash 2B support to ComfyUI's Kandinsky5 loader.

    Supports BF16, INT8 ConvRot, and W4A8 ConvRot Flash 2B checkpoints via ComfyUI's
    native UNETLoader + KandinskyImageSRScheduler with zero extra venvs.
    """
    root = Path(comfy_dir)
    det_path = root / "comfy" / "model_detection.py"
    mod_path = root / "comfy" / "ldm" / "kandinsky5" / "model.py"
    for path in (det_path, mod_path):
        if not path.is_file():
            raise RuntimeError(f"ComfyUI file required for Kandinsky ImageSR Flash patch is missing: {path}")
    det_orig = det_path.read_text(encoding="utf-8")
    mod_orig = mod_path.read_text(encoding="utf-8")
    det_new, mod_new, changed = _patch_comfy_kandinsky_imagesr_flash_sources(det_orig, mod_orig)
    if not changed:
        return False
    staged: list[tuple[Path, str]] = []
    if det_new != det_orig:
        compile(det_new, str(det_path), "exec")
        staged.append((det_path, det_new))
    if mod_new != mod_orig:
        compile(mod_new, str(mod_path), "exec")
        staged.append((mod_path, mod_new))
    for target, patched in staged:
        temporary = target.with_name(target.name + ".h3-patch")
        try:
            temporary.write_text(patched, encoding="utf-8")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(
        f"[h3-node-patch v{KANDINSKY_IMAGESR_FLASH_PATCH_VERSION}] applied Kandinsky ImageSR 2.0 "
        f"Flash 2B support to {len(staged)} file(s) in {root}"
    )
    return True


def selftest() -> None:
    introspection, forward, changed = _patch_qwen_spectrum_sources(
        _QWEN_SPECTRUM_INTROSPECTION_ORIGINAL,
        _QWEN_SPECTRUM_FORWARD_ORIGINAL,
    )
    assert changed is True
    assert "QWEN_IMAGE21_FORWARD_FIELDS" in introspection
    assert "def _run_qwen_image21_forecast_forward" in forward
    assert "temb[:-1]" in forward
    assert ".reshape(" in forward

    introspection, forward, changed = _patch_qwen_spectrum_sources(
        introspection,
        forward,
    )
    assert changed is False

    try:
        _patch_qwen_spectrum_sources(
            "unexpected upstream source",
            "unexpected upstream source",
        )
        raise AssertionError("unexpected Qwen Spectrum source was accepted")
    except RuntimeError as exc:
        assert "does not match the pinned node source" in str(exc)
    fixture = _LARRY_UNIQUE_T_ORIGINAL + "\ndef wrap():\n" + _LARRY_CALL_ORIGINAL
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "__init__.py"
        target.write_text(fixture, encoding="utf-8")
        assert patch_larry_turbo_node(Path(directory)) is True
        patched = target.read_text(encoding="utf-8")
        assert all(old not in patched for old, _ in _LARRY_REPLACEMENTS)
        assert all(new in patched for _, new in _LARRY_REPLACEMENTS)
        assert patch_larry_turbo_node(Path(directory)) is False
        assert not target.with_name(target.name + ".h3-patch").exists()

        try:
            _patch_larry_source("unexpected upstream source")
            raise AssertionError("unexpected Larry source was accepted")
        except RuntimeError as exc:
            assert "does not match the pinned node source" in str(exc)

    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "minimax_trt_node.py"
        target.write_text(
            "class Fixture:\n"
            "  def decode(self, z):\n"
            + _TRT_SINGLE_FRAME_DECODE_ORIGINAL
            + "  def decode_temporal(self, z):\n"
            + _TRT_TEMPORAL_RETURN_ORIGINAL
            + "    pass\n"
            "  def load_to_gpu(self):\n"
            + _TRT_DESERIALIZE_FAILSAFE_ORIGINAL
            + "\ndef build():\n"
            + "    if parse_failed:\n"
            + _TRT_FP32_NORMALIZATION_ORIGINAL
            + "\ndef inspect_quantization():\n"
            + _TRT_ONNX_IMPORT_ORIGINAL
            + "    except Exception:\n      pass\n",
            encoding="utf-8",
        )
        assert patch_trt_vae_node(Path(directory)) is True
        patched = target.read_text(encoding="utf-8")
        assert all(
            original not in patched for _, original, _ in _TRT_REPLACEMENTS
        )
        assert all(
            replacement in patched for _, _, replacement in _TRT_REPLACEMENTS
        )
        assert "network.add_cast" in patched
        assert "layer.precision" not in patched
        assert "layer.set_output_type" not in patched
        assert patch_trt_vae_node(Path(directory)) is False

        try:
            _patch_trt_vae_source("unexpected upstream source")
            raise AssertionError("unexpected TensorRT VAE source was accepted")
        except RuntimeError as exc:
            assert "does not match the upstream node source" in str(exc)

        class Scalar(float):
            def __truediv__(self, other):
                return Scalar(super().__truediv__(other))

            def clamp(self, *, min):
                return Scalar(max(float(self), min))

        class Timestep:
            def __init__(self, value):
                self.value = Scalar(value)

            def flatten(self):
                return [self.value]

        class Layout:
            segments = ((0, 1, "ref_img"), (1, 2, "ref_audio"))

        namespace = {
            "_time_shift_sigma": lambda sigma, source, target: (
                target
                * (sigma / (source + sigma * (1.0 - source)))
                / (1.0 + (target - 1.0) * (sigma / (source + sigma * (1.0 - source))))
            )
        }
        exec(_LARRY_UNIQUE_T_PATCHED, namespace)
        unique_t = namespace["_unique_t"]
        payload = {"layout": Layout()}
        assert len(unique_t(Timestep(1000), 12.0, 3.0, payload)) == 3
        assert len(unique_t(Timestep(972.97), 12.0, 3.0, payload)) == 4
        assert len(unique_t(Timestep(1000), 12.0, 3.0, {})) == 1
        assert len(unique_t(Timestep(972.97), 12.0, 3.0, {})) == 2

    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "minimax.py"
        target.write_text(
            "def _make():\n"
            + _SOL_FUSED_SIGNATURE_ORIGINAL
            + "\n        try:\n            pass\n"
            + _SOL_FUSED_BODY_ORIGINAL
            + "\n        return x\n",
            encoding="utf-8",
        )
        assert patch_sol_fused_modulation_node(Path(directory)) is True
        patched = target.read_text(encoding="utf-8")
        assert all(old not in patched for old, _ in _SOL_FUSED_REPLACEMENTS)
        assert all(new in patched for _, new in _SOL_FUSED_REPLACEMENTS)
        assert patch_sol_fused_modulation_node(Path(directory)) is False
        try:
            _patch_sol_fused_source("unexpected upstream source")
            raise AssertionError("unexpected Sol source was accepted")
        except RuntimeError as exc:
            assert "does not match the pinned node source" in str(exc)
    print("h3_node_patches selftest OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()


if __name__ == "__main__":
    main()
