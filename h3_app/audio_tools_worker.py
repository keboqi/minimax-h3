"""Standalone entry point: run only with the isolated audio tools interpreter.

``serve`` keeps Qwen VoiceDesign and Stable Audio 3 Medium resident: each model
loads on its first request (or a ``load`` request) and stays in VRAM until the
parent stops the process.
Requests arrive one JSON line at a time on stdin; replies go to the original
stdout, and everything the libraries print goes to stderr (the log). Serving runs
with HF_HUB_OFFLINE=1; ``download`` fetches missing weights once beforehand.

The parent imports this module for the weight locations, so keep heavy imports
inside functions.
"""

from __future__ import annotations

import collections
import concurrent.futures
from contextlib import contextmanager
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import secrets
import sys
import types

VOICE_DESIGN_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
STABLE_AUDIO_ID = "stabilityai/stable-audio-3-medium"
T5GEMMA_ID = "google/t5gemma-b-b-ul2"
# The Stable Audio 3 Medium repo bundles its T5Gemma text encoder in this folder.
T5GEMMA_SUBFOLDER = "t5gemma-b-b-ul2"
VOICE_DESIGN_MARKER = ".h3-complete-qwen3-tts-voice-design"
STABLE_AUDIO_FILES = (
    "model_config.json",
    "model.safetensors",
    f"{T5GEMMA_SUBFOLDER}/config.json",
    f"{T5GEMMA_SUBFOLDER}/model.safetensors",
    f"{T5GEMMA_SUBFOLDER}/tokenizer.json",
)
MAX_SOUND_SECONDS = 47
# Local GPUs get a decoded sample budget of two full-length beds including padding.
PADDING_SECONDS = 6
LOCAL_BATCH_SECONDS = 2 * (MAX_SOUND_SECONDS + PADDING_SECONDS)


def voice_design_cache(models_dir: Path) -> Path:
    """Hugging Face cache layout, so earlier per-clip worker downloads are reused."""
    return Path(models_dir) / "qwen3_tts"


def stable_audio_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "stable_audio3" / "medium"


def audio_tools_cache_dir(models_dir: Path) -> Path:
    return Path(models_dir) / ".audio_tools_cache"


def is_complete_voice_design_snapshot(folder: Path) -> bool:
    """True when ``folder`` holds all required Qwen3-TTS 12Hz VoiceDesign configs and weights."""
    return (
        folder.is_dir()
        and (folder / "config.json").is_file()
        and (folder / "model.safetensors").is_file()
        and (folder / "speech_tokenizer" / "config.json").is_file()
        and (folder / "speech_tokenizer" / "model.safetensors").is_file()
    )


def resolve_voice_design_snapshot(cache_dir: Path) -> Path | None:
    """Resolve a cached Qwen3-TTS VoiceDesign snapshot directory purely from disk without importing Hub."""
    slug = "models--" + VOICE_DESIGN_ID.replace("/", "--")
    repo_dir = Path(cache_dir) / slug
    if not repo_dir.is_dir():
        return None
    candidates: list[Path] = []
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            sha = ref_main.read_text(encoding="utf-8").strip()
            if sha:
                candidates.append(repo_dir / "snapshots" / sha)
        except OSError:
            pass
    snaps = repo_dir / "snapshots"
    if snaps.is_dir():
        try:
            for child in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if child not in candidates:
                    candidates.append(child)
        except OSError:
            pass
    for cand in candidates:
        if is_complete_voice_design_snapshot(cand):
            return cand.resolve()
    return None


def weights_ready(model: str, models_dir: Path) -> bool:
    if model == "voice_design":
        return (voice_design_cache(models_dir) / VOICE_DESIGN_MARKER).is_file()
    if model == "stable_audio":
        root = stable_audio_dir(models_dir)
        return all((root / name).is_file() for name in STABLE_AUDIO_FILES)
    raise ValueError(f"Unknown audio tools model: {model}")


def download(model: str, models_dir: str) -> None:
    """Fetch one model's weights (hf_xet when the repo supports it) and mark them complete."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    if model == "voice_design":
        cache = voice_design_cache(models)
        snapshot_download(VOICE_DESIGN_ID, cache_dir=str(cache))
        (cache / VOICE_DESIGN_MARKER).write_text(VOICE_DESIGN_ID, encoding="utf-8")
    elif model == "stable_audio":
        # Gated: the parent passes HF_TOKEN. Files land atomically, so their presence marks completion.
        snapshot_download(STABLE_AUDIO_ID, local_dir=str(stable_audio_dir(models)))
    else:
        raise ValueError(f"Unknown audio tools model: {model}")
    if not weights_ready(model, models):
        raise RuntimeError(f"{model} download finished without its model files.")


def patch_stable_audio_config(model_config: dict, model_dir: Path) -> dict:
    """Point Hub references in the shipped config at the local snapshot."""
    text_encoder = model_dir / T5GEMMA_SUBFOLDER

    def patch(node):
        if isinstance(node, dict):
            subfolder = node.get("subfolder")
            if node.get("repo_id") == STABLE_AUDIO_ID and subfolder and (model_dir / subfolder).exists():
                node["model_path"] = str(model_dir)
                node.pop("repo_id", None)
            elif node.get("model_name") == T5GEMMA_ID and not node.get("model_path") and text_encoder.is_dir():
                node.pop("repo_id", None)
                if subfolder and (model_dir / subfolder).exists():
                    node["model_path"] = str(model_dir)
                else:
                    node["model_path"] = str(text_encoder)
                    node.pop("subfolder", None)
            for key in ("ckpt_path", "pretransform_ckpt_path"):
                value = node.get(key)
                if isinstance(value, str):
                    candidate = model_dir / Path(value).name
                    if candidate.is_file():
                        node[key] = str(candidate)
                    else:
                        del node[key]
            for value in node.values():
                patch(value)
        elif isinstance(node, list):
            for entry in node:
                patch(entry)

    patch(model_config)
    return model_config


# ---------------------------------------------------------------------------
# Fast Import, Direct-to-GPU Model Loading & Inference Accelerators
# ---------------------------------------------------------------------------


def _fast_startup_enabled() -> bool:
    return os.environ.get("H3_AUDIO_FAST_STARTUP", "1").strip().lower() not in {"0", "false", "no", "off"}


@contextmanager
def _skip_torch_random_init(torch_mod):
    """Skip redundant CPU Kaiming/Xavier RNG initialization when weights will be loaded from safetensors."""
    nn_init = getattr(getattr(torch_mod, "nn", None), "init", None)
    if nn_init is None:
        yield
        return
    names = (
        "kaiming_uniform_",
        "kaiming_normal_",
        "xavier_uniform_",
        "xavier_normal_",
        "normal_",
        "uniform_",
        "trunc_normal_",
        "orthogonal_",
    )
    saved = {name: getattr(nn_init, name) for name in names if hasattr(nn_init, name)}
    noop = lambda tensor, *_a, **_kw: tensor
    for name in saved:
        setattr(nn_init, name, noop)
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(nn_init, name, fn)


def _install_lazy_qwen_core() -> None:
    """Keep 12Hz VoiceDesign from eagerly importing ``qwen_tts.core.tokenizer_25hz`` (sox + onnxruntime + torchaudio)."""
    if "qwen_tts" in sys.modules or "qwen_tts.core" in sys.modules:
        return
    try:
        spec = importlib.util.find_spec("qwen_tts")
    except (ImportError, ValueError):
        return
    if spec is None or not spec.origin:
        return
    core_dir = Path(spec.origin).parent / "core"
    if not (core_dir / "__init__.py").is_file():
        return

    lazy_core = types.ModuleType("qwen_tts.core")
    lazy_core.__file__ = str(core_dir / "__init__.py")
    lazy_core.__path__ = [str(core_dir)]
    cspec = importlib.machinery.ModuleSpec("qwen_tts.core", None, origin=lazy_core.__file__, is_package=True)
    cspec.submodule_search_locations = [str(core_dir)]
    lazy_core.__spec__ = cspec

    def _core_getattr(name: str):
        if name in ("Qwen3TTSTokenizerV2Config", "Qwen3TTSTokenizerV2Model"):
            from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
            from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

            lazy_core.Qwen3TTSTokenizerV2Config = Qwen3TTSTokenizerV2Config
            lazy_core.Qwen3TTSTokenizerV2Model = Qwen3TTSTokenizerV2Model
            return getattr(lazy_core, name)
        if name == "Qwen3TTSTokenizerV1Config":
            from qwen_tts.core.tokenizer_25hz.configuration_qwen3_tts_tokenizer_v1 import Qwen3TTSTokenizerV1Config

            lazy_core.Qwen3TTSTokenizerV1Config = Qwen3TTSTokenizerV1Config
            return Qwen3TTSTokenizerV1Config
        if name == "Qwen3TTSTokenizerV1Model":
            class _LazyTokenizerV1Model:
                @classmethod
                def from_pretrained(cls, *args, **kwargs):
                    from qwen_tts.core.tokenizer_25hz.modeling_qwen3_tts_tokenizer_v1 import Qwen3TTSTokenizerV1Model

                    return Qwen3TTSTokenizerV1Model.from_pretrained(*args, **kwargs)

            lazy_core.Qwen3TTSTokenizerV1Model = _LazyTokenizerV1Model
            return _LazyTokenizerV1Model
        raise AttributeError(name)

    lazy_core.__getattr__ = _core_getattr
    sys.modules["qwen_tts.core"] = lazy_core


def _fast_subtalker_predict(
    cp_mod,
    prefill_embeds,
    *,
    do_sample: bool = True,
    top_k: int | None = 50,
    top_p: float | None = 1.0,
    temperature: float | None = 0.9,
):
    """Bit-exact static-KV 15-step sub-talker loop with pre-fused QKV/GateUp weights and native GQA SDPA.

    Replaces calling HuggingFace ``GenerationMixin.generate(max_new_tokens=15)`` on every 12.5 Hz frame,
    eliminating ~1,800 Python ``GenerationMixin`` step wrappers, ``DynamicCache`` ``torch.cat`` reallocations,
    and 4D causal mask allocations per voice clip.
    """
    import torch
    from torch.nn import functional as F

    m = cp_mod.model
    cfg = cp_mod.config
    steps = int(cfg.num_code_groups) - 1
    bsz = prefill_embeds.shape[0]
    dev = prefill_embeds.device
    dt = prefill_embeds.dtype
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    h_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
    q_dim = n_heads * h_dim
    kv_dim = n_kv * h_dim
    max_seq = steps + 1

    fused = getattr(cp_mod, "_h3_fused_weights", None)
    if fused is None or fused[0] != (dev, dt):
        layer_weights = []
        for layer in m.layers[:n_layers]:
            qkv_w = torch.cat(
                (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight),
                dim=0,
            )
            gu_w = torch.cat((layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight), dim=0)
            layer_weights.append((qkv_w, gu_w))
        fused = ((dev, dt), tuple(layer_weights))
        cp_mod._h3_fused_weights = fused
    _, layer_weights = fused

    rope_key = (dev, dt, max_seq)
    cached_rope = getattr(cp_mod, "_h3_rope_cache", None)
    if cached_rope is None or cached_rope[0] != rope_key:
        pos_all = torch.arange(max_seq, device=dev).unsqueeze(0)
        dummy = torch.empty((1, max_seq, h_dim), device=dev, dtype=dt)
        cos_all, sin_all = m.rotary_emb(dummy, pos_all)
        causal_2x2 = torch.zeros((1, 1, 2, 2), device=dev, dtype=dt)
        causal_2x2[0, 0, 0, 1] = torch.finfo(dt).min
        cached_rope = (rope_key, cos_all, sin_all, causal_2x2)
        cp_mod._h3_rope_cache = cached_rope
    _, cos_all, sin_all, causal_2x2 = cached_rope

    kv_cap = getattr(cp_mod, "_h3_kv_buf", None)
    if kv_cap is None or kv_cap[0] != (dev, dt, max_seq) or kv_cap[1].shape[1] < bsz:
        alloc_b = max(bsz, 4)
        k_alloc = torch.empty((n_layers, alloc_b, n_kv, max_seq, h_dim), device=dev, dtype=dt)
        v_alloc = torch.empty((n_layers, alloc_b, n_kv, max_seq, h_dim), device=dev, dtype=dt)
        cp_mod._h3_kv_buf = ((dev, dt, max_seq), k_alloc, v_alloc)
    else:
        _, k_alloc, v_alloc = kv_cap
    k_buf = k_alloc[:, :bsz]
    v_buf = v_alloc[:, :bsz]

    use_gqa = n_heads != n_kv
    half_dim = h_dim // 2

    def _rotate_half(x):
        return torch.cat((-x[..., half_dim:], x[..., :half_dim]), dim=-1)

    def _step_forward(x, pos_start: int, seq_len: int):
        cos = cos_all[:, pos_start : pos_start + seq_len, :].unsqueeze(1)
        sin = sin_all[:, pos_start : pos_start + seq_len, :].unsqueeze(1)
        end = pos_start + seq_len
        attn_mask = causal_2x2 if seq_len == 2 else None
        h = x
        for l_idx, layer in enumerate(m.layers[:n_layers]):
            qkv_w, gu_w = layer_weights[l_idx]
            h_norm = layer.input_layernorm(h)
            q, k, v = F.linear(h_norm, qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
            attn = layer.self_attn
            q = attn.q_norm(q.view(bsz, seq_len, n_heads, h_dim)).transpose(1, 2)
            k = attn.k_norm(k.view(bsz, seq_len, n_kv, h_dim)).transpose(1, 2)
            v = v.view(bsz, seq_len, n_kv, h_dim).transpose(1, 2)
            q = (q * cos) + (_rotate_half(q) * sin)
            k = (k * cos) + (_rotate_half(k) * sin)
            k_buf[l_idx, :, :, pos_start:end, :] = k
            v_buf[l_idx, :, :, pos_start:end, :] = v
            a_out = F.scaled_dot_product_attention(
                q,
                k_buf[l_idx, :, :, :end, :],
                v_buf[l_idx, :, :, :end, :],
                attn_mask=attn_mask,
                is_causal=False,
                scale=attn.scaling,
                enable_gqa=use_gqa,
            )
            h = h + attn.o_proj(a_out.transpose(1, 2).reshape(bsz, seq_len, q_dim))
            gate, up = F.linear(layer.post_attention_layernorm(h), gu_w).chunk(2, dim=-1)
            h = h + layer.mlp.down_proj(layer.mlp.act_fn(gate) * up)
        return m.norm(h)

    inv_temp = (
        (1.0 / float(temperature))
        if (do_sample and temperature is not None and float(temperature) > 0 and float(temperature) != 1.0)
        else None
    )
    k_val = int(top_k) if (do_sample and top_k is not None and int(top_k) > 0) else 0
    p_val = float(top_p) if (do_sample and top_p is not None and 0.0 < float(top_p) < 1.0) else 1.0

    def _sample(logits):
        if not do_sample:
            return logits.argmax(dim=-1, keepdim=True)
        scores = logits.float()
        if inv_temp is not None:
            scores = scores * inv_temp
        if 0 < k_val < scores.shape[-1]:
            kth = torch.topk(scores, k_val, dim=-1).values[..., -1:]
            scores = scores.masked_fill(scores < kth, float("-inf"))
        if p_val < 1.0:
            sorted_logits, sorted_idx = torch.sort(scores, descending=False, dim=-1)
            cumprobs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            remove = cumprobs <= (1.0 - p_val)
            remove[..., -1:] = False
            mask = remove.scatter(1, sorted_idx, remove)
            scores = scores.masked_fill(mask, float("-inf"))
        return torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)

    out_tokens = []
    h0 = _step_forward(cp_mod.small_to_mtp_projection(prefill_embeds), 0, 2)
    tok = _sample(cp_mod.lm_head[0](h0[:, -1, :]))
    out_tokens.append(tok)
    embs = m.get_input_embeddings()
    for s in range(1, steps):
        x_s = cp_mod.small_to_mtp_projection(embs[s - 1](tok))
        hs = _step_forward(x_s, s + 1, 1)
        tok = _sample(cp_mod.lm_head[s](hs[:, -1, :]))
        out_tokens.append(tok)
    return torch.cat(out_tokens, dim=-1)


def _optimize_qwen_voice_design(tts_wrapper) -> None:
    """Install batched Rust tokenization, zero-hidden-state retention, and fast static-KV sub-talker on ``tts_wrapper``."""
    import torch

    if getattr(tts_wrapper, "_h3_optimized", False):
        return
    qwen_model = getattr(tts_wrapper, "model", None)
    talker = getattr(qwen_model, "talker", None)
    processor = getattr(tts_wrapper, "processor", None)
    if qwen_model is None or talker is None or processor is None:
        return

    # 1. Batch-tokenize all texts/instructs in one Rust tokenizer call instead of N separate calls + N H2D copies.
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and callable(tokenizer):
        def _batch_tokenize_texts(texts: list[str]) -> list[torch.Tensor]:
            if not texts:
                return []
            if len(texts) == 1:
                enc = tokenizer(texts[0], return_tensors="pt", padding=False)
                ids = enc["input_ids"].to(tts_wrapper.device, non_blocking=True)
                return [ids.unsqueeze(0) if ids.dim() == 1 else ids]
            encoded = tokenizer(texts, padding=False, return_attention_mask=False)["input_ids"]
            lengths = [len(seq) for seq in encoded]
            flat = [tok for seq in encoded for tok in seq]
            gpu_flat = torch.tensor(flat, dtype=torch.long, device=tts_wrapper.device)
            return [chunk.unsqueeze(0) for chunk in gpu_flat.split(lengths)]

        tts_wrapper._tokenize_texts = _batch_tokenize_texts

    # 2. Patch talker.forward to use fast static-KV sub-talker AND avoid retaining 28 intermediate hidden-state tensors per step.
    cp_mod = getattr(talker, "code_predictor", None)
    if cp_mod is not None and not getattr(cp_mod.model, "has_sliding_layers", False):
        from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerOutputWithPast

        def _fast_talker_forward(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            cache_position=None,
            past_hidden=None,
            trailing_text_hidden=None,
            tts_pad_embed=None,
            generation_step=None,
            subtalker_dosample=None,
            subtalker_top_p=None,
            subtalker_top_k=None,
            subtalker_temperature=None,
            **kwargs,
        ):
            if inputs_embeds is not None and inputs_embeds.shape[1] > 1:
                generation_step = -1
                codec_ids = None
            else:
                last_id_hidden = talker.get_input_embeddings()(input_ids)
                pred_seqs = _fast_subtalker_predict(
                    cp_mod,
                    torch.cat((past_hidden, last_id_hidden), dim=1),
                    do_sample=True if subtalker_dosample is None else bool(subtalker_dosample),
                    top_p=subtalker_top_p,
                    top_k=subtalker_top_k,
                    temperature=subtalker_temperature,
                )
                codec_ids = torch.cat((input_ids, pred_seqs), dim=-1)
                embs = cp_mod.get_input_embeddings()
                codec_hiddens = torch.cat(
                    [last_id_hidden]
                    + [embs[i](pred_seqs[..., i : i + 1]) for i in range(talker.config.num_code_groups - 1)],
                    dim=1,
                )
                inputs_embeds = codec_hiddens.sum(1, keepdim=True)
                if generation_step < trailing_text_hidden.shape[1]:
                    inputs_embeds = inputs_embeds + trailing_text_hidden[:, generation_step].unsqueeze(1)
                else:
                    inputs_embeds = inputs_embeds + tts_pad_embed

            if attention_mask is not None:
                if (
                    cache_position is None
                    or (cache_position is not None and cache_position[0] == 0)
                    or talker.rope_deltas is None
                ):
                    delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                    position_ids, rope_deltas = talker.get_rope_index(attention_mask)
                    talker.rope_deltas = rope_deltas - delta0
                else:
                    batch_size, seq_length = input_ids.shape
                    delta = cache_position[0] + talker.rope_deltas if cache_position is not None else 0
                    position_ids = torch.arange(seq_length, device=input_ids.device).view(1, -1).expand(batch_size, -1)
                    position_ids = position_ids.add(delta).unsqueeze(0).expand(3, -1, -1)

            # Never retain all 28 intermediate layer hidden states: downstream only reads hid[0][-1] (last_hidden_state) and codec_ids.
            outputs = talker.model(
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=False,
                cache_position=cache_position,
                **kwargs,
            )
            hidden_states = outputs.last_hidden_state
            logits = talker.codec_head(hidden_states)
            loss = (
                talker.loss_function(logits=logits, labels=labels, vocab_size=talker.config.vocab_size, **kwargs)
                if labels is not None
                else None
            )
            packed_hidden = ((hidden_states,), codec_ids) if output_hidden_states else None
            return Qwen3TTSTalkerOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=packed_hidden,
                attentions=outputs.attentions,
                past_hidden=hidden_states[:, -1:, :],
                generation_step=generation_step + 1,
                trailing_text_hidden=trailing_text_hidden,
                tts_pad_embed=tts_pad_embed,
            )

        talker.forward = _fast_talker_forward

    tts_wrapper._h3_optimized = True


def _load_qwen_voice_design_fast(model_dir: Path, *, torch_mod, device, dtype, attention: str):
    """Zero-page-fault direct-to-GPU loader for ``Qwen3-TTS-12Hz-1.7B-VoiceDesign``."""
    from h3_app.audio_serving import DirectSafetensorsLoader
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
    from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration, Qwen3TTSProcessor
    from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Encoder,
        Qwen3TTSTokenizerV2Model,
    )
    from transformers import AutoConfig, AutoFeatureExtractor, AutoModel, AutoProcessor

    AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
    AutoModel.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration)
    AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)
    AutoConfig.register("qwen3_tts_tokenizer_12hz", Qwen3TTSTokenizerV2Config)
    AutoModel.register(Qwen3TTSTokenizerV2Config, Qwen3TTSTokenizerV2Model)

    tok_dir = model_dir / "speech_tokenizer"

    def _load_cpu_assets():
        proc = AutoProcessor.from_pretrained(str(model_dir), fix_mistral_regex=True)
        feat = AutoFeatureExtractor.from_pretrained(str(tok_dir))
        gen_cfg_path = model_dir / "generation_config.json"
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.is_file() else {}
        return proc, feat, gen_cfg

    with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-cpu-init") as cpu_pool:
        cpu_fut = cpu_pool.submit(_load_cpu_assets)

        cfg = Qwen3TTSConfig.from_dict(json.loads((model_dir / "config.json").read_text(encoding="utf-8")))
        for sub in (cfg, cfg.talker_config, cfg.talker_config.code_predictor_config):
            sub._attn_implementation = attention

        with torch_mod.device("meta"):
            model = Qwen3TTSForConditionalGeneration(cfg)

        tok_cfg = Qwen3TTSTokenizerV2Config.from_dict(json.loads((tok_dir / "config.json").read_text(encoding="utf-8")))
        tok_cfg._attn_implementation = "sdpa"
        with _skip_torch_random_init(torch_mod):
            tok_model = Qwen3TTSTokenizerV2Model(tok_cfg)
        # Drop the unused 310 MB speech encoder during VoiceDesign startup; lazy-load only if encode() is called.
        tok_model.encoder = None

        with DirectSafetensorsLoader(device=device) as loader:
            main_sd = loader.load_tensors(
                model_dir / "model.safetensors",
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )
            dec_sd = loader.load_tensors(
                tok_dir / "model.safetensors",
                keep=lambda name: name.startswith("decoder."),
                rename=lambda name: name[len("decoder.") :],
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )

        model.load_state_dict(main_sd, strict=False, assign=True)
        del main_sd
        # Materialize the two non-persistent RoPE inv_freq buffers on the target GPU.
        t_re = model.talker.model.rotary_emb
        model.talker.model.rotary_emb = type(t_re)(model.talker.model.config, device=device)
        cp_re = model.talker.code_predictor.model.rotary_emb
        model.talker.code_predictor.model.rotary_emb = type(cp_re)(
            model.talker.code_predictor.model.config, device=device
        )
        model.eval().requires_grad_(False)

        tok_model.decoder.load_state_dict(dec_sd, strict=False, assign=True)
        del dec_sd
        tok_model.decoder.to(device=device, dtype=dtype).eval().requires_grad_(False)
        tok_model.eval().requires_grad_(False)

        orig_encode = tok_model.encode

        def _lazy_encode(*args, **kwargs):
            if tok_model.encoder is None:
                with _skip_torch_random_init(torch_mod):
                    enc = Qwen3TTSTokenizerV2Encoder._from_config(tok_model.config.encoder_config)
                with DirectSafetensorsLoader(device=device) as enc_loader:
                    enc_sd = enc_loader.load_tensors(
                        tok_dir / "model.safetensors",
                        keep=lambda name: name.startswith("encoder."),
                        rename=lambda name: name[len("encoder.") :],
                        dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
                    )
                enc.load_state_dict(enc_sd, strict=False, assign=True)
                enc.to(device=device, dtype=dtype).eval().requires_grad_(False)
                tok_model.encoder = enc
            return orig_encode(*args, **kwargs)

        tok_model.encode = _lazy_encode

        if any(t.is_meta for t in model.parameters()) or any(t.is_meta for t in model.buffers()):
            raise RuntimeError("Qwen3-TTS fast loader left unmaterialized meta tensors on talker")
        if any(t.is_meta for t in tok_model.decoder.parameters()) or any(
            t.is_meta for t in tok_model.decoder.buffers()
        ):
            raise RuntimeError("Qwen3-TTS fast loader left unmaterialized meta tensors on speech_tokenizer.decoder")

        processor, feature_extractor, generate_config = cpu_fut.result()

    speech_tok = Qwen3TTSTokenizer()
    speech_tok.feature_extractor = feature_extractor
    speech_tok.model = tok_model
    speech_tok.config = tok_model.config
    speech_tok.device = device
    model.load_speech_tokenizer(speech_tok)
    model.load_generate_config(generate_config)
    return Qwen3TTSModel(model=model, processor=processor, generate_defaults=generate_config)


def _configure_stable_audio_attention(use_flash: bool) -> None:
    """Keep Stable Audio's module-level attention globals aligned with ``Worker.flash_attention()``."""
    try:
        from stable_audio_tools.models import transformer as sa_tf
    except ImportError:
        return
    if not use_flash:
        sa_tf.flash_attn_func = None
        sa_tf.flash_attn_kvpacked_func = None
        sa_tf.flash_attn_varlen_func = None
        # Avoid 60s TorchInductor max-autotune compilation stalls per shape; chunked-halo SDPA runs immediately.
        sa_tf.flex_attention_compiled = None


def _wrap_stable_audio_conditioner(conditioner):
    """Deduplicate identical prompts within multi-take batches and cache recent prompt embeddings."""
    if conditioner is None or getattr(conditioner, "_h3_cached", False):
        return conditioner
    cond_modules = getattr(conditioner, "conditioners", None)
    if cond_modules is None or "prompt" not in cond_modules:
        return conditioner

    prompt_cond = cond_modules["prompt"]
    orig_prompt_forward = prompt_cond.forward
    lru: collections.OrderedDict[tuple[str, str], tuple] = collections.OrderedDict()
    max_entries = 64

    def _cached_prompt_forward(inputs, device):
        if not inputs or not all(isinstance(x, str) for x in inputs):
            return orig_prompt_forward(inputs, device)
        dev_key = str(device)
        missing: list[str] = []
        missing_seen: set[str] = set()
        for text in inputs:
            key = (text, dev_key)
            if key in lru:
                lru.move_to_end(key)
            elif text not in missing_seen:
                missing_seen.add(text)
                missing.append(text)
        if missing:
            emb_batch, mask_batch = orig_prompt_forward(missing, device)
            for idx, text in enumerate(missing):
                lru[(text, dev_key)] = (emb_batch[idx : idx + 1].detach(), mask_batch[idx : idx + 1].detach())
                while len(lru) > max_entries:
                    lru.popitem(last=False)
        if len(inputs) == 1:
            emb, mask = lru[(inputs[0], dev_key)]
            return emb, mask
        import torch

        embs = [lru[(text, dev_key)][0] for text in inputs]
        masks = [lru[(text, dev_key)][1] for text in inputs]
        return torch.cat(embs, dim=0), torch.cat(masks, dim=0)

    prompt_cond.forward = _cached_prompt_forward
    conditioner._h3_cached = True
    return conditioner


def _load_stable_audio_fast(model_config: dict, model_dir: Path, *, torch_mod, device, dtype):
    """Zero-page-fault direct-to-GPU loader for Stable Audio 3 Medium.

    - Builds ``DiTWrapper`` + ``AutoencoderPretransform`` on ``meta`` (~0.09s vs ~16.4s CPU RNG init).
    - Loads ``T5GemmaEncoderModel`` directly in ``dtype`` (BF16/FP16) on ``cuda:0`` concurrently.
    - Streams ``model.safetensors`` directly via pinned-ring async H2D DMA, casting DiT weights on GPU
      without staging 9.22 GB FP32 on CPU or GPU, keeping ``pretransform.decoder`` in exact FP32, and
      deferring the unused 850 MB ``pretransform.encoder`` until ``pretransform.encode`` is called.
    """
    from h3_app.audio_serving import DirectSafetensorsLoader
    from stable_audio_tools.models.conditioners import create_multi_conditioner_from_conditioning_config
    from stable_audio_tools.models.diffusion import ConditionedDiffusionModelWrapper, DiTWrapper
    from stable_audio_tools.models.factory import create_pretransform_from_config

    mc = model_config["model"]
    diff_cfg = mc["diffusion"]
    if diff_cfg.get("type") != "dit" or model_config.get("model_type") not in (
        "diffusion_cond",
        "diffusion_cond_inpaint",
    ):
        raise ValueError("Non-DiT Stable Audio config; using standard loader")

    ckpt_path = model_dir / "model.safetensors"
    header, _base = DirectSafetensorsLoader.read_header(ckpt_path)
    ema_prefix = "diffusion_ema.ema_model."
    has_ema = any(k.startswith(ema_prefix) for k in header)

    sample_rate = int(model_config["sample_rate"])
    pt_cfg = mc.get("pretransform")
    cond_cfg = mc.get("conditioning")

    def _load_conditioner():
        if cond_cfg is None:
            return None
        from transformers import T5GemmaEncoderModel

        orig_from_pretrained = T5GemmaEncoderModel.from_pretrained

        def _bf16_from_pretrained(*args, **kwargs):
            kwargs.setdefault("dtype", dtype)
            kwargs.setdefault("low_cpu_mem_usage", True)
            return orig_from_pretrained(*args, **kwargs)

        T5GemmaEncoderModel.from_pretrained = _bf16_from_pretrained
        try:
            cond = create_multi_conditioner_from_conditioning_config(cond_cfg, pretransform=None)
        finally:
            T5GemmaEncoderModel.from_pretrained = orig_from_pretrained
        return cond

    with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sa-t5gemma") as cpu_pool:
        cond_fut = cpu_pool.submit(_load_conditioner)

        modular_local_cond_configs = diff_cfg.get("modular_local_cond_configs", [])
        with torch_mod.device("meta"):
            diffusion_model = DiTWrapper(
                diffusion_objective=diff_cfg.get("diffusion_objective", "v"),
                modular_local_cond_configs=modular_local_cond_configs,
                **diff_cfg["config"],
            )
            pretransform = create_pretransform_from_config(pt_cfg, sample_rate) if pt_cfg is not None else None

        enable_half = bool(getattr(pretransform, "enable_half", False)) if pretransform is not None else False
        pt_dtype = dtype if enable_half else torch_mod.float32

        def _keep_key(name: str) -> bool:
            if name.startswith("pretransform.model.encoder."):
                return False
            if has_ema and name.startswith("model."):
                return False
            return (
                name.startswith(ema_prefix if has_ema else "model.")
                or name.startswith("pretransform.")
                or name.startswith("conditioner.")
            )

        def _dtype_for(name: str, src_dt):
            if not src_dt.is_floating_point:
                return src_dt
            if name.startswith("pretransform."):
                return pt_dtype
            return dtype

        with DirectSafetensorsLoader(device=device) as loader:
            loaded = loader.load_tensors(ckpt_path, keep=_keep_key, dtype_for=_dtype_for)

        dit_prefix = ema_prefix if has_ema else "model."
        dit_sd = {k[len(dit_prefix) :] : v for k, v in loaded.items() if k.startswith(dit_prefix)}
        pt_sd = {
            k[len("pretransform.model.") :] : v
            for k, v in loaded.items()
            if k.startswith("pretransform.model.")
        }
        cond_sd = {k[len("conditioner.") :] : v for k, v in loaded.items() if k.startswith("conditioner.")}
        del loaded

        if has_ema and hasattr(diffusion_model, "model"):
            diffusion_model.model.load_state_dict(dit_sd, strict=False, assign=True)
        else:
            diffusion_model.load_state_dict(dit_sd, strict=False, assign=True)
        del dit_sd
        diffusion_model.eval().requires_grad_(False)

        if pretransform is not None:
            pretransform.model.load_state_dict(pt_sd, strict=False, assign=True)
            del pt_sd
            pretransform.eval().requires_grad_(False)

            orig_pt_encode = pretransform.encode

            def _lazy_pt_encode(*args, **kwargs):
                enc_mod = getattr(pretransform.model, "encoder", None)
                if enc_mod is not None and any(t.is_meta for t in enc_mod.parameters()):
                    with DirectSafetensorsLoader(device=device) as enc_loader:
                        enc_sd = enc_loader.load_tensors(
                            ckpt_path,
                            keep=lambda name: name.startswith("pretransform.model.encoder."),
                            rename=lambda name: name[len("pretransform.model.encoder.") :],
                            dtype_for=lambda _n, src_dt: pt_dtype if src_dt.is_floating_point else src_dt,
                        )
                    enc_mod.load_state_dict(enc_sd, strict=False, assign=True)
                    enc_mod.eval().requires_grad_(False)
                return orig_pt_encode(*args, **kwargs)

            pretransform.encode = _lazy_pt_encode

        conditioner = cond_fut.result()

    if conditioner is not None:
        if cond_sd:
            conditioner.load_state_dict(cond_sd, strict=False)
        conditioner.to(device=device, dtype=dtype).eval().requires_grad_(False)
        for sub_cond in conditioner.conditioners.values():
            hidden_mod = sub_cond.__dict__.get("model")
            if hidden_mod is not None and hasattr(hidden_mod, "to"):
                hidden_mod.to(device=device, dtype=dtype).eval().requires_grad_(False)
                if hasattr(sub_cond, "proj_out"):
                    sub_cond.proj_out.to(device=device, dtype=dtype)
                if hasattr(sub_cond, "_device_initialized"):
                    sub_cond._device_initialized = True
        _wrap_stable_audio_conditioner(conditioner)

    min_input_length = pretransform.downsampling_ratio if pretransform is not None else 1
    min_input_length *= diffusion_model.model.patch_size

    wrapper = ConditionedDiffusionModelWrapper(
        diffusion_model,
        conditioner,
        min_input_length=min_input_length,
        sample_rate=sample_rate,
        cross_attn_cond_ids=diff_cfg.get("cross_attention_cond_ids", []),
        global_cond_ids=diff_cfg.get("global_cond_ids", []),
        input_concat_ids=diff_cfg.get("input_concat_ids", []),
        local_add_cond_ids=diff_cfg.get("local_add_cond_ids", []),
        modular_local_cond_ids=[c["id"] for c in modular_local_cond_configs],
        prepend_cond_ids=diff_cfg.get("prepend_cond_ids", []),
        pretransform=pretransform,
        io_channels=mc["io_channels"],
        distribution_shift_options=diff_cfg.get("distribution_shift_options", None),
        sampling_distribution_shift_options=diff_cfg.get("sampling_distribution_shift_options", None),
        mask_padding_attention=diff_cfg.get("mask_padding_attention", False),
        use_effective_length_for_schedule=diff_cfg.get("use_effective_length_for_schedule", False),
        diffusion_objective=diff_cfg.get("diffusion_objective", "v"),
    )
    wrapper.eval().requires_grad_(False)

    if any(t.is_meta for t in wrapper.model.parameters()) or any(t.is_meta for t in wrapper.model.buffers()):
        raise RuntimeError("Stable Audio fast loader left unmaterialized meta tensors on DiT")
    if pretransform is not None and (
        any(t.is_meta for t in pretransform.model.decoder.parameters())
        or any(t.is_meta for t in pretransform.model.decoder.buffers())
    ):
        raise RuntimeError("Stable Audio fast loader left unmaterialized meta tensors on pretransform.decoder")
    return wrapper


# ---------------------------------------------------------------------------
# Resident Worker
# ---------------------------------------------------------------------------


class Worker:
    def __init__(self, models_dir: Path, *, prefetcher=None):
        self.models_dir = Path(models_dir)
        self.voice_design = None
        self.stable_audio = None
        self._flash = None
        self._prefetcher = prefetcher
        self._manifest_saved = False

    def _stop_prefetcher(self) -> None:
        if self._prefetcher is not None:
            self._prefetcher.stop()
            self._prefetcher = None

    def _record_hot_files(self) -> None:
        if not self._manifest_saved:
            from h3_app.audio_serving import save_hot_files_manifest

            save_hot_files_manifest(audio_tools_cache_dir(self.models_dir))
            self._manifest_saved = True

    @property
    def loaded(self) -> list[str]:
        return [name for name in ("voice_design", "stable_audio") if getattr(self, name) is not None]

    def torch(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen VoiceDesign and Stable Audio 3 Medium need an available CUDA GPU.")
        return torch

    def dtype(self):
        torch = self.torch()
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    _DATACENTER_PROFILES = frozenset({"l4", "l40s", "a100", "h100", "h200", "b200", "b300"})

    def flash_attention(self) -> bool:
        if self._flash is None:
            profile = os.environ.get("H3_GPU_PROFILE", "").strip().lower()
            if profile in self._DATACENTER_PROFILES:
                # Hopper/Blackwell datacenter GPUs use PyTorch SDPA (cuDNN fused attention),
                # which is faster and avoids FA2 2.8.3 kernel mismatches on SM100/SM103.
                print(
                    f"[audio-tools] {profile.upper()}: using PyTorch SDPA (cuDNN) instead of FlashAttention 2",
                    file=sys.stderr,
                    flush=True,
                )
                self._flash = False
                return self._flash
            try:
                import flash_attn  # noqa: F401  (loads the CUDA extension)

                if hasattr(flash_attn, "flash_attn_func"):
                    torch = self.torch()
                    if hasattr(torch, "empty") and hasattr(torch, "device"):
                        with torch.inference_mode():
                            q = torch.empty((1, 16, 4, 64), device=torch.device("cuda:0"), dtype=self.dtype())
                            flash_attn.flash_attn_func(q, q, q)
                self._flash = True
            except Exception as exc:  # a broken wheel or unsupported SM must not block generation
                print(f"[audio-tools] FlashAttention unavailable, using SDPA: {exc}", file=sys.stderr, flush=True)
                self._flash = False
        return self._flash

    def handle(self, request: dict, *, emit=None) -> dict:
        op = request.get("op")
        if op == "voice_design":
            return self.design_voice(request)
        if op == "stable_audio":
            return self.generate_sounds(request)
        if op == "load":
            # Preload ahead of the first request; the reply's ``loaded`` confirms it.
            {"voice_design": self.load_voice_design, "stable_audio": self.load_stable_audio}[request["model"]]()
            return {}
        if op == "ping":
            return {}
        raise ValueError(f"Unknown audio tools request: {op!r}")

    def load_voice_design(self):
        if self.voice_design is None:
            from h3_app.audio_serving import read_ahead

            cache_dir = voice_design_cache(self.models_dir)
            resolved_dir = resolve_voice_design_snapshot(cache_dir)
            if resolved_dir is not None:
                model_dir = str(resolved_dir)
            else:
                from huggingface_hub import snapshot_download

                model_dir = snapshot_download(VOICE_DESIGN_ID, cache_dir=str(cache_dir), local_files_only=True)

            _install_lazy_qwen_core()
            with read_ahead(Path(model_dir).rglob("*.safetensors")):
                from qwen_tts import Qwen3TTSModel

                torch = self.torch()
                attention = "flash_attention_2" if self.flash_attention() else "sdpa"
            self._stop_prefetcher()

            snap_path = Path(model_dir)
            use_fast = (
                _fast_startup_enabled()
                and is_complete_voice_design_snapshot(snap_path)
                and isinstance(getattr(torch, "__version__", None), str)
                and getattr(Qwen3TTSModel, "__module__", "").startswith("qwen_tts")
            )
            loaded = None
            if use_fast:
                try:
                    loaded = _load_qwen_voice_design_fast(
                        snap_path,
                        torch_mod=torch,
                        device=torch.device("cuda:0"),
                        dtype=self.dtype(),
                        attention=attention,
                    )
                except Exception as exc:
                    print(
                        f"[audio-tools] Fast Qwen VoiceDesign load fell back to from_pretrained: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            if loaded is None:
                loaded = Qwen3TTSModel.from_pretrained(
                    model_dir,
                    device_map="cuda:0",
                    dtype=self.dtype(),
                    attn_implementation=attention,
                )
            if use_fast or getattr(Qwen3TTSModel, "__module__", "").startswith("qwen_tts"):
                try:
                    _optimize_qwen_voice_design(loaded)
                except Exception as exc:
                    print(f"[audio-tools] Qwen sub-talker optimization skipped: {exc}", file=sys.stderr, flush=True)
            self.voice_design = loaded
            self._record_hot_files()
        return self.voice_design

    def design_voice(self, request: dict) -> dict:
        from h3_app.audio_serving import batch_limit, serve_batches

        items = request.get("items", [request])
        limit = batch_limit("H3_QWEN_VOICE_BATCH_SIZE")
        if not items:
            return {"outputs": [], "errors": []}
        model = self.load_voice_design()

        def infer(batch):
            def field(key):
                return batch[0][key] if len(batch) == 1 else [item[key] for item in batch]

            with self.torch().inference_mode():
                wavs, rate = model.generate_voice_design(
                    text=field("text"),
                    language=field("language"),
                    instruct=field("description"),
                    max_new_tokens=4096,
                )
                return [(wav, rate) for wav in wavs]

        reply = serve_batches(
            items,
            plan=lambda item: (None, limit, len(item["text"])),
            infer=infer,
            write=self.write_voice,
            keep_going="items" in request,
        )
        return reply if "items" in request else {"outputs": reply["outputs"]}

    @staticmethod
    def write_voice(item, result):
        import numpy as np
        import soundfile as sf

        wav, rate = result
        samples = np.asarray(wav)
        if not samples.size or not np.isfinite(samples).all():
            raise RuntimeError("Qwen VoiceDesign returned empty or invalid audio.")
        sf.write(item["output"], samples, rate, subtype="PCM_16")
        return item["output"]

    def load_stable_audio(self):
        if self.stable_audio is None:
            from h3_app.audio_serving import read_ahead

            model_dir = stable_audio_dir(self.models_dir)
            with read_ahead(model_dir.rglob("*.safetensors")):
                from stable_audio_tools.models.factory import create_model_from_config
                from stable_audio_tools.models.utils import copy_state_dict, load_ckpt_state_dict

                torch = self.torch()
                use_flash = self.flash_attention()
            self._stop_prefetcher()
            _configure_stable_audio_attention(use_flash)

            model_config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
            model_config = patch_stable_audio_config(model_config, model_dir)

            ckpt_file = model_dir / "model.safetensors"
            use_fast = (
                _fast_startup_enabled()
                and ckpt_file.is_file()
                and isinstance(getattr(torch, "__version__", None), str)
                and getattr(create_model_from_config, "__module__", "").startswith("stable_audio_tools")
            )
            model = None
            if use_fast:
                try:
                    model = _load_stable_audio_fast(
                        model_config,
                        model_dir,
                        torch_mod=torch,
                        device=torch.device("cuda:0"),
                        dtype=self.dtype(),
                    )
                except Exception as exc:
                    print(
                        f"[audio-tools] Fast Stable Audio load fell back to standard loader: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            if model is None:
                model = create_model_from_config(model_config)
                state_dict = load_ckpt_state_dict(str(ckpt_file))
                ema_prefix = "diffusion_ema.ema_model."
                ema_state = {
                    key[len(ema_prefix) :] : value for key, value in state_dict.items() if key.startswith(ema_prefix)
                }
                if ema_state and hasattr(model, "model"):
                    copy_state_dict(model.model, ema_state)
                else:
                    copy_state_dict(model, state_dict)
                del state_dict, ema_state

                # Avoid staging the whole fp32 model in VRAM before casting it.
                model.to(device=torch.device("cuda:0"), dtype=self.dtype()).eval().requires_grad_(False)
                if getattr(model, "pretransform", None) is not None and not getattr(
                    model.pretransform, "enable_half", False
                ):
                    model.pretransform.to(torch.float32)
                _wrap_stable_audio_conditioner(getattr(model, "conditioner", None))

            self.stable_audio = (model, int(model_config["sample_rate"]), int(model_config["sample_size"]))
            self._record_hot_files()
        return self.stable_audio

    def generate_sounds(self, request: dict) -> dict:
        import numpy as np
        import soundfile as sf
        from h3_app.audio_serving import batch_limit, serve_batches
        from h3_gpu import has_full_studio

        model, sample_rate, sample_size = self.load_stable_audio()
        from stable_audio_tools.inference.generation import generate_diffusion_cond_inpaint

        torch = self.torch()
        limit = batch_limit("H3_STABLE_AUDIO_BATCH_SIZE")
        full_studio = has_full_studio()

        def duration(item):
            return max(1, min(int(item.get("duration", 5)), MAX_SOUND_SECONDS))

        def plan(item):
            seconds = duration(item)
            key = (int(item.get("steps", 8)), float(item.get("cfg_scale", 1.0)))
            # The sampler seeds the whole batch. Preserve explicit seeds as independent calls.
            if int(item.get("seed", -1)) != -1:
                return key, 1, seconds
            if full_studio:
                return key, limit, seconds
            return key, min(limit, LOCAL_BATCH_SECONDS // (seconds + PADDING_SECONDS)), seconds

        def infer(batch):
            item = batch[0]
            # Upstream's random seed uses np.random.randint(2**32 - 1), which
            # exceeds the default int32 range on Windows with NumPy 1.x.
            seed = int(item.get("seed", -1))
            if seed == -1:
                seed = secrets.randbelow(2**32 - 1)
            conditioning = [
                {"prompt": str(row["prompt"]).strip(), "seconds_start": 0, "seconds_total": duration(row)}
                for row in batch
            ]
            # Upstream generate_diffusion_cond_inpaint mutates global TF32/FP16 flags to False and never restores them;
            # preserve process backend state so Qwen speech_tokenizer FP32 Convs keep Tensor Core acceleration.
            backends = getattr(torch, "backends", None)
            cuda_be = getattr(backends, "cuda", None) if backends is not None else None
            cudnn_be = getattr(backends, "cudnn", None) if backends is not None else None
            prev_matmul_tf32 = getattr(getattr(cuda_be, "matmul", None), "allow_tf32", None)
            prev_fp16_red = getattr(
                getattr(cuda_be, "matmul", None), "allow_fp16_reduced_precision_reduction", None
            )
            prev_cudnn_tf32 = getattr(cudnn_be, "allow_tf32", None)
            try:
                output = generate_diffusion_cond_inpaint(
                    model,
                    steps=int(item.get("steps", 8)),
                    cfg_scale=float(item.get("cfg_scale", 1.0)),
                    conditioning=conditioning,
                    batch_size=len(batch),
                    sample_size=sample_size,
                    sigma_max=1.0,
                    sampler_type="pingpong",
                    device="cuda:0",
                    seed=seed,
                    apg_scale=1.0,
                )
            finally:
                if prev_matmul_tf32 is not None:
                    cuda_be.matmul.allow_tf32 = prev_matmul_tf32
                if prev_fp16_red is not None:
                    cuda_be.matmul.allow_fp16_reduced_precision_reduction = prev_fp16_red
                if prev_cudnn_tf32 is not None:
                    cudnn_be.allow_tf32 = prev_cudnn_tf32
            # Drop the shared padding before transferring the batch to the CPU.
            if len(output) != len(batch):
                raise RuntimeError("Stable Audio returned an unexpected batch size.")
            end = max(row["seconds_total"] for row in conditioning) * sample_rate
            return output[..., :end].float().cpu().numpy()

        def write(item, result):
            prompt = str(item["prompt"]).strip()
            audio = result[..., : duration(item) * sample_rate]
            peak = np.max(np.abs(audio), initial=0)
            if peak > 0:
                audio = np.clip(audio / peak, -1.0, 1.0)
            # Channels-first (C, N) -> (N, C): Drama 3 mixes in stereo, so the model's
            # stereo image is kept; a mono result stays mono.
            audio = np.asarray(audio.T if audio.ndim == 2 else audio.reshape(-1), dtype=np.float32)
            if not audio.size or not np.isfinite(audio).all():
                raise RuntimeError(f"Stable Audio 3 Medium returned empty or invalid audio for '{prompt}'.")
            sf.write(item["output"], audio, sample_rate, subtype="PCM_16")
            return item["output"]

        with torch.inference_mode():
            return serve_batches(
                request["items"],
                plan=plan,
                infer=infer,
                write=write,
                keep_going=bool(request.get("keep_going")),
            )


def serve(models_dir: str, requests=None, replies=None) -> None:
    from h3_app.audio_serving import AudioColdPrefetcher
    from h3_app.workers.protocol import serve_worker

    root = Path(models_dir)
    prefetcher = None
    if requests is None and (weights_ready("voice_design", root) or weights_ready("stable_audio", root)):
        front_weights: list[Path] = []
        vd_snap = resolve_voice_design_snapshot(voice_design_cache(root))
        if vd_snap is not None:
            front_weights.extend([vd_snap / "model.safetensors", vd_snap / "speech_tokenizer" / "model.safetensors"])
        sa_root = stable_audio_dir(root)
        if (sa_root / "model.safetensors").is_file():
            front_weights.extend(
                [sa_root / "model.safetensors", sa_root / T5GEMMA_SUBFOLDER / "model.safetensors"]
            )
        prefetcher = AudioColdPrefetcher(audio_tools_cache_dir(root), front_weights)
    try:
        serve_worker(
            (lambda path: Worker(path, prefetcher=prefetcher)) if prefetcher is not None else Worker,
            models_dir,
            requests,
            replies,
        )
    finally:
        if prefetcher is not None:
            prefetcher.stop()


if __name__ == "__main__":
    # The isolated interpreter launches this file by path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if sys.argv[1] == "download":
        download(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
