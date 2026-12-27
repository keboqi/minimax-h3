"""Zero-`transformers` / zero-`qwen_tts` Qwen3-TTS 12.5 Hz Speech Decoder (`24 kHz`, `16` RVQ codebooks) (`h3_app.serve.codecs.qwen_12hz`).

Loads only the 271 `decoder.*` tensors from `speech_tokenizer/model.safetensors` via `PinnedBulkLoader`
(skipping the 225 unused Mimi `encoder.*` tensors) and reproduces `Qwen3TTSTokenizerV2Decoder.chunked_decode`
bit-for-bit (`chunk_size = 300`, `left_context_size = 25`, `upsample_rate = 1920` samples/frame at `24,000 Hz`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import apply_neox_rope, build_rope_cache, fused_silu_mul, qwen3_rms_norm

QWEN_TTS_SAMPLE_RATE = 24000
QWEN_TTS_UPSAMPLE_RATE = 1920


def _causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: int = 1,
    dilation: int = 1,
    groups: int = 1,
) -> torch.Tensor:
    k = int(weight.shape[-1])
    k_eff = (k - 1) * dilation + 1
    p_left = k_eff - stride
    length = int(x.shape[-1])
    n_frames = math.ceil((length - k_eff + p_left) / float(stride) + 1)
    p_right = max(0, (n_frames - 1) * stride + (k_eff - p_left) - length)
    padded = F.pad(x, (p_left, p_right)) if (p_left > 0 or p_right > 0) else x
    return F.conv1d(padded, weight, bias, stride=stride, dilation=dilation, groups=groups)


def _causal_conv_transpose1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    stride: int,
) -> torch.Tensor:
    k = int(weight.shape[-1])
    y = F.conv_transpose1d(x, weight, bias, stride=stride)
    trim = k - stride
    return y[..., : y.shape[-1] - trim] if trim > 0 else y


def _snake_beta(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    a = torch.exp(alpha.float()).view(1, -1, 1)
    b = torch.exp(beta.float()).view(1, -1, 1)
    s = torch.sin(xf * a)
    out = xf + (1.0 / (b + 1e-9)) * (s * s)
    return out.to(x.dtype)


@dataclass
class _PreTransformerLayer:
    in_norm_w: torch.Tensor
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    attn_scale: torch.Tensor
    post_norm_w: torch.Tensor
    gate_up_w: torch.Tensor
    down_w: torch.Tensor
    mlp_scale: torch.Tensor


@dataclass
class _UpsampleStage:
    trans_w: torch.Tensor
    trans_b: torch.Tensor
    dw_w: torch.Tensor
    dw_b: torch.Tensor
    ln_w: torch.Tensor
    ln_b: torch.Tensor
    pw1_w: torch.Tensor
    pw1_b: torch.Tensor
    pw2_w: torch.Tensor
    pw2_b: torch.Tensor
    gamma: torch.Tensor


@dataclass
class _VocoderResUnit:
    dilation: int
    act1_alpha: torch.Tensor
    act1_beta: torch.Tensor
    conv1_w: torch.Tensor
    conv1_b: torch.Tensor
    act2_alpha: torch.Tensor
    act2_beta: torch.Tensor
    conv2_w: torch.Tensor
    conv2_b: torch.Tensor


@dataclass
class _VocoderBlock:
    rate: int
    snake_alpha: torch.Tensor
    snake_beta: torch.Tensor
    trans_w: torch.Tensor
    trans_b: torch.Tensor
    res_units: list[_VocoderResUnit]


class Qwen12HzSpeechDecoder:
    """Pure-PyTorch `Qwen3TTSTokenizerV2Decoder` (`16` codebooks @ `12.5 Hz` -> `24 kHz` mono waveform)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        num_quantizers: int,
        codebook_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        rope_theta: float,
        sliding_window: int,
        upsample_rate: int,
        sample_rate: int,
        rvq_first_embed: torch.Tensor,
        rvq_first_out_w: torch.Tensor,
        rvq_rest_embeds: list[torch.Tensor],
        rvq_rest_out_w: torch.Tensor,
        pre_conv_w: torch.Tensor,
        pre_conv_b: torch.Tensor,
        pt_in_w: torch.Tensor,
        pt_in_b: torch.Tensor,
        pt_layers: list[_PreTransformerLayer],
        pt_norm_w: torch.Tensor,
        pt_out_w: torch.Tensor,
        pt_out_b: torch.Tensor,
        upsamples: list[_UpsampleStage],
        voc_in_w: torch.Tensor,
        voc_in_b: torch.Tensor,
        voc_blocks: list[_VocoderBlock],
        voc_out_alpha: torch.Tensor,
        voc_out_beta: torch.Tensor,
        voc_out_w: torch.Tensor,
        voc_out_b: torch.Tensor,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.upsample_rate = upsample_rate
        self.sample_rate = sample_rate

        self.rvq_first_embed = rvq_first_embed
        self.rvq_first_out_w = rvq_first_out_w
        self.rvq_rest_embeds = rvq_rest_embeds
        self.rvq_rest_out_w = rvq_rest_out_w
        self.pre_conv_w = pre_conv_w
        self.pre_conv_b = pre_conv_b
        self.pt_in_w = pt_in_w
        self.pt_in_b = pt_in_b
        self.pt_layers = pt_layers
        self.pt_norm_w = pt_norm_w
        self.pt_out_w = pt_out_w
        self.pt_out_b = pt_out_b
        self.upsamples = upsamples
        self.voc_in_w = voc_in_w
        self.voc_in_b = voc_in_b
        self.voc_blocks = voc_blocks
        self.voc_out_alpha = voc_out_alpha
        self.voc_out_beta = voc_out_beta
        self.voc_out_w = voc_out_w
        self.voc_out_b = voc_out_b

        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._rebuild_rope(512)

    def _rebuild_rope(self, max_pos: int) -> None:
        self._rope_cos, self._rope_sin = build_rope_cache(
            max_pos, self.head_dim, self.rope_theta, self.device, dtype=torch.float32
        )

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "rvq_first_embed"),
            (self, "rvq_first_out_w"),
            (self, "rvq_rest_out_w"),
            (self, "pre_conv_w"),
            (self, "pre_conv_b"),
            (self, "pt_in_w"),
            (self, "pt_in_b"),
            (self, "pt_norm_w"),
            (self, "pt_out_w"),
            (self, "pt_out_b"),
            (self, "voc_in_w"),
            (self, "voc_in_b"),
            (self, "voc_out_alpha"),
            (self, "voc_out_beta"),
            (self, "voc_out_w"),
            (self, "voc_out_b"),
            (self, "_rope_cos"),
            (self, "_rope_sin"),
        ]
        for pl in self.pt_layers:
            refs.extend(
                (pl, a)
                for a in ("in_norm_w", "qkv_w", "o_w", "attn_scale", "post_norm_w", "gate_up_w", "down_w", "mlp_scale")
            )
        for up in self.upsamples:
            refs.extend(
                (up, a)
                for a in ("trans_w", "trans_b", "dw_w", "dw_b", "ln_w", "ln_b", "pw1_w", "pw1_b", "pw2_w", "pw2_b", "gamma")
            )
        for vb in self.voc_blocks:
            refs.extend((vb, a) for a in ("snake_alpha", "snake_beta", "trans_w", "trans_b"))
            for ru in vb.res_units:
                refs.extend(
                    (ru, a)
                    for a in ("act1_alpha", "act1_beta", "conv1_w", "conv1_b", "act2_alpha", "act2_beta", "conv2_w", "conv2_b")
                )
        return refs

    def offload_lists_to_cpu(self, *, pin: bool = True) -> None:
        cpu = torch.device("cpu")
        new_rest: list[torch.Tensor] = []
        for t in self.rvq_rest_embeds:
            ct = t.detach().to(cpu, copy=True)
            if pin and self.device.type == "cuda":
                try:
                    ct = ct.pin_memory()
                except RuntimeError:
                    pass
            new_rest.append(ct)
        self.rvq_rest_embeds = new_rest

    def restore_lists_to_device(self, device: torch.device) -> None:
        self.device = device
        nb = device.type == "cuda"
        self.rvq_rest_embeds = [t.to(device, non_blocking=nb) for t in self.rvq_rest_embeds]

    @classmethod
    def load(
        cls,
        speech_tokenizer_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        bulk: PinnedBulkLoader | None = None,
    ) -> "Qwen12HzSpeechDecoder":
        folder = Path(speech_tokenizer_dir).resolve()
        dev = torch.device(device)
        raw_cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        dcfg = raw_cfg.get("decoder_config") or {}
        num_q = int(dcfg.get("num_quantizers", 16))
        cb_size = int(dcfg.get("codebook_size", 2048))
        hidden = int(dcfg.get("hidden_size", 512))
        n_heads = int(dcfg.get("num_attention_heads", 16))
        head_dim = int(dcfg.get("head_dim", 64))
        n_layers = int(dcfg.get("num_hidden_layers", 8))
        eps = float(dcfg.get("rms_norm_eps", 1e-5))
        rope_theta = float(dcfg.get("rope_theta", 10000.0))
        sliding_window = int(dcfg.get("sliding_window", 72))
        upsample_rates = [int(r) for r in (dcfg.get("upsample_rates") or [8, 5, 4, 3])]
        upsampling_ratios = [int(r) for r in (dcfg.get("upsampling_ratios") or [2, 2])]
        total_upsample = int(raw_cfg.get("decode_upsample_rate", 1920))
        sample_rate = int(raw_cfg.get("output_sample_rate", QWEN_TTS_SAMPLE_RATE))

        st_path = folder / "model.safetensors"
        own_bulk = bulk is None
        loader = bulk if bulk is not None else PinnedBulkLoader(dev, slots=8, readers=4)
        try:
            _, header, _ = loader.read_header(st_path)
            dec_keys = [
                k
                for k in header
                if k != "__metadata__"
                and k.startswith("decoder.")
                and not (k.startswith("decoder.quantizer.") and k.endswith(".input_proj.weight"))
            ]
            raw, _ = loader.load_tensors_to_device(
                st_path,
                dec_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if ("_codebook." in name or ".alpha" in name or ".beta" in name)
                    else (dtype if src_dt.is_floating_point else src_dt)
                ),
            )
        finally:
            if own_bulk:
                loader.close()

        def _norm_cb(sum_t: torch.Tensor, usage_t: torch.Tensor) -> torch.Tensor:
            table = sum_t.float() / usage_t.float().clamp(min=1e-5).unsqueeze(-1)
            return table.to(dtype).contiguous()

        rvq_first_embed = _norm_cb(
            raw.pop("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"),
            raw.pop("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"),
        )
        rvq_first_out_w = raw.pop("decoder.quantizer.rvq_first.output_proj.weight")
        rvq_rest_embeds = [
            _norm_cb(
                raw.pop(f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"),
                raw.pop(f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"),
            )
            for q in range(num_q - 1)
        ]
        rvq_rest_out_w = raw.pop("decoder.quantizer.rvq_rest.output_proj.weight")

        pre_conv_w = raw.pop("decoder.pre_conv.conv.weight")
        pre_conv_b = raw.pop("decoder.pre_conv.conv.bias")
        pt_in_w = raw.pop("decoder.pre_transformer.input_proj.weight")
        pt_in_b = raw.pop("decoder.pre_transformer.input_proj.bias")
        pt_layers: list[_PreTransformerLayer] = []
        for i in range(n_layers):
            p = f"decoder.pre_transformer.layers.{i}"
            qw = raw.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw.pop(f"{p}.self_attn.v_proj.weight")
            gw = raw.pop(f"{p}.mlp.gate_proj.weight")
            uw = raw.pop(f"{p}.mlp.up_proj.weight")
            pt_layers.append(
                _PreTransformerLayer(
                    in_norm_w=raw.pop(f"{p}.input_layernorm.weight"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    o_w=raw.pop(f"{p}.self_attn.o_proj.weight"),
                    attn_scale=raw.pop(f"{p}.self_attn_layer_scale.scale"),
                    post_norm_w=raw.pop(f"{p}.post_attention_layernorm.weight"),
                    gate_up_w=torch.cat((gw, uw), dim=0).contiguous(),
                    down_w=raw.pop(f"{p}.mlp.down_proj.weight"),
                    mlp_scale=raw.pop(f"{p}.mlp_layer_scale.scale"),
                )
            )
        pt_norm_w = raw.pop("decoder.pre_transformer.norm.weight")
        pt_out_w = raw.pop("decoder.pre_transformer.output_proj.weight")
        pt_out_b = raw.pop("decoder.pre_transformer.output_proj.bias")

        upsamples: list[_UpsampleStage] = []
        for u in range(len(upsampling_ratios)):
            p = f"decoder.upsample.{u}"
            upsamples.append(
                _UpsampleStage(
                    trans_w=raw.pop(f"{p}.0.conv.weight"),
                    trans_b=raw.pop(f"{p}.0.conv.bias"),
                    dw_w=raw.pop(f"{p}.1.dwconv.conv.weight"),
                    dw_b=raw.pop(f"{p}.1.dwconv.conv.bias"),
                    ln_w=raw.pop(f"{p}.1.norm.weight"),
                    ln_b=raw.pop(f"{p}.1.norm.bias"),
                    pw1_w=raw.pop(f"{p}.1.pwconv1.weight"),
                    pw1_b=raw.pop(f"{p}.1.pwconv1.bias"),
                    pw2_w=raw.pop(f"{p}.1.pwconv2.weight"),
                    pw2_b=raw.pop(f"{p}.1.pwconv2.bias"),
                    gamma=raw.pop(f"{p}.1.gamma"),
                )
            )

        voc_in_w = raw.pop("decoder.decoder.0.conv.weight")
        voc_in_b = raw.pop("decoder.decoder.0.conv.bias")
        voc_blocks: list[_VocoderBlock] = []
        dilations = (1, 3, 9)
        for b_idx, rate in enumerate(upsample_rates, start=1):
            bp = f"decoder.decoder.{b_idx}.block"
            res_units: list[_VocoderResUnit] = []
            for r_idx, dil in zip((2, 3, 4), dilations):
                rp = f"{bp}.{r_idx}"
                res_units.append(
                    _VocoderResUnit(
                        dilation=dil,
                        act1_alpha=raw.pop(f"{rp}.act1.alpha"),
                        act1_beta=raw.pop(f"{rp}.act1.beta"),
                        conv1_w=raw.pop(f"{rp}.conv1.conv.weight"),
                        conv1_b=raw.pop(f"{rp}.conv1.conv.bias"),
                        act2_alpha=raw.pop(f"{rp}.act2.alpha"),
                        act2_beta=raw.pop(f"{rp}.act2.beta"),
                        conv2_w=raw.pop(f"{rp}.conv2.conv.weight"),
                        conv2_b=raw.pop(f"{rp}.conv2.conv.bias"),
                    )
                )
            voc_blocks.append(
                _VocoderBlock(
                    rate=rate,
                    snake_alpha=raw.pop(f"{bp}.0.alpha"),
                    snake_beta=raw.pop(f"{bp}.0.beta"),
                    trans_w=raw.pop(f"{bp}.1.conv.weight"),
                    trans_b=raw.pop(f"{bp}.1.conv.bias"),
                    res_units=res_units,
                )
            )
        last_idx = len(upsample_rates) + 1
        voc_out_alpha = raw.pop(f"decoder.decoder.{last_idx}.alpha")
        voc_out_beta = raw.pop(f"decoder.decoder.{last_idx}.beta")
        voc_out_w = raw.pop(f"decoder.decoder.{last_idx + 1}.conv.weight")
        voc_out_b = raw.pop(f"decoder.decoder.{last_idx + 1}.conv.bias")
        raw.clear()

        return cls(
            device=dev,
            dtype=dtype,
            num_quantizers=num_q,
            codebook_size=cb_size,
            hidden_size=hidden,
            num_heads=n_heads,
            head_dim=head_dim,
            rms_norm_eps=eps,
            rope_theta=rope_theta,
            sliding_window=sliding_window,
            upsample_rate=total_upsample,
            sample_rate=sample_rate,
            rvq_first_embed=rvq_first_embed,
            rvq_first_out_w=rvq_first_out_w,
            rvq_rest_embeds=rvq_rest_embeds,
            rvq_rest_out_w=rvq_rest_out_w,
            pre_conv_w=pre_conv_w,
            pre_conv_b=pre_conv_b,
            pt_in_w=pt_in_w,
            pt_in_b=pt_in_b,
            pt_layers=pt_layers,
            pt_norm_w=pt_norm_w,
            pt_out_w=pt_out_w,
            pt_out_b=pt_out_b,
            upsamples=upsamples,
            voc_in_w=voc_in_w,
            voc_in_b=voc_in_b,
            voc_blocks=voc_blocks,
            voc_out_alpha=voc_out_alpha,
            voc_out_beta=voc_out_beta,
            voc_out_w=voc_out_w,
            voc_out_b=voc_out_b,
        )

    @torch.inference_mode()
    def decode_window(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode `codes [B, 16, T]` -> `wav [B, 1, T * 1920]` clamped to `[-1, 1]`."""
        bsz, _nq, seq_len = codes.shape
        if self._rope_cos is None or self._rope_cos.shape[0] < seq_len:
            self._rebuild_rope(max(512, seq_len + 64))
        assert self._rope_cos is not None and self._rope_sin is not None

        # 1. SplitResidualVectorQuantizer.decode
        z0 = F.embedding(codes[:, 0, :], self.rvq_first_embed).transpose(1, 2)  # [B, 256, T]
        h_first = F.conv1d(z0, self.rvq_first_out_w)  # [B, 512, T]
        z_rest = torch.zeros_like(z0)
        for j, emb_t in enumerate(self.rvq_rest_embeds):
            z_rest = z_rest + F.embedding(codes[:, j + 1, :], emb_t).transpose(1, 2)
        h_rest = F.conv1d(z_rest, self.rvq_rest_out_w)
        hidden = h_first + h_rest  # [B, 512, T]

        # 2. pre_conv + 8-layer causal sliding-window pre_transformer
        hidden = _causal_conv1d(hidden, self.pre_conv_w, self.pre_conv_b).transpose(1, 2)  # [B, T, 1024]
        h = F.linear(hidden, self.pt_in_w, self.pt_in_b)  # [B, T, 512]

        q_dim = self.num_heads * self.head_dim
        pos = torch.arange(seq_len, dtype=torch.int32, device=self.device).repeat_interleave(bsz)
        # Reorder to `[T*B]` or flatten `[B*T, H, D]` with repeated pos `[0..T-1]` per batch item:
        pos_bt = torch.arange(seq_len, dtype=torch.int32, device=self.device).unsqueeze(0).expand(bsz, seq_len).reshape(-1)

        q_idx = torch.arange(seq_len, device=self.device).unsqueeze(1)
        k_idx = torch.arange(seq_len, device=self.device).unsqueeze(0)
        diff = q_idx - k_idx
        attn_mask = (diff >= 0) & (diff < self.sliding_window)

        for pl in self.pt_layers:
            normed = qwen3_rms_norm(h.reshape(-1, self.hidden_size), pl.in_norm_w, self.rms_norm_eps).view(
                bsz, seq_len, self.hidden_size
            )
            qkv = F.linear(normed, pl.qkv_w)
            q, k, v = qkv.split((q_dim, q_dim, q_dim), dim=-1)
            q_flat = q.reshape(bsz * seq_len, self.num_heads, self.head_dim).contiguous()
            k_flat = k.reshape(bsz * seq_len, self.num_heads, self.head_dim).contiguous()
            q_rot, k_rot = apply_neox_rope(q_flat, k_flat, self._rope_cos, self._rope_sin, pos_bt)
            q_4d = q_rot.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k_4d = k_rot.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v_4d = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, attn_mask=attn_mask)
            a_proj = F.linear(attn.transpose(1, 2).reshape(bsz, seq_len, q_dim), pl.o_w)
            h = h + a_proj * pl.attn_scale

            p_normed = qwen3_rms_norm(h.reshape(-1, self.hidden_size), pl.post_norm_w, self.rms_norm_eps).view(
                bsz, seq_len, self.hidden_size
            )
            mlp_out = F.linear(fused_silu_mul(F.linear(p_normed, pl.gate_up_w)), pl.down_w)
            h = h + mlp_out * pl.mlp_scale

        h_norm = qwen3_rms_norm(h.reshape(-1, self.hidden_size), self.pt_norm_w, self.rms_norm_eps).view(
            bsz, seq_len, self.hidden_size
        )
        hidden = F.linear(h_norm, self.pt_out_w, self.pt_out_b).transpose(1, 2).contiguous()  # [B, 1024, T]

        # 3. 2x2 ConvNeXt causal upsampler (`T -> 4T`)
        for up in self.upsamples:
            hidden = _causal_conv_transpose1d(hidden, up.trans_w, up.trans_b, stride=2)
            res = hidden
            c_dim = int(hidden.shape[1])
            y = _causal_conv1d(hidden, up.dw_w, up.dw_b, groups=c_dim).transpose(1, 2)
            y = F.layer_norm(y.float(), (c_dim,), up.ln_w.float(), up.ln_b.float(), eps=1e-6).to(self.dtype)
            y = F.linear(F.gelu(F.linear(y, up.pw1_w, up.pw1_b), approximate="none"), up.pw2_w, up.pw2_b)
            hidden = res + (y * up.gamma).transpose(1, 2)

        # 4. BigVGAN SnakeBeta causal vocoder (`4T -> 1920T`)
        wav = _causal_conv1d(hidden, self.voc_in_w, self.voc_in_b)
        for vb in self.voc_blocks:
            wav = _snake_beta(wav, vb.snake_alpha, vb.snake_beta)
            wav = _causal_conv_transpose1d(wav, vb.trans_w, vb.trans_b, stride=vb.rate)
            for ru in vb.res_units:
                ry = _snake_beta(wav, ru.act1_alpha, ru.act1_beta)
                ry = _causal_conv1d(ry, ru.conv1_w, ru.conv1_b, dilation=ru.dilation)
                ry = _snake_beta(ry, ru.act2_alpha, ru.act2_beta)
                ry = _causal_conv1d(ry, ru.conv2_w, ru.conv2_b, dilation=1)
                wav = wav + ry
        wav = _snake_beta(wav, self.voc_out_alpha, self.voc_out_beta)
        wav = _causal_conv1d(wav, self.voc_out_w, self.voc_out_b)
        return wav.float().clamp(min=-1.0, max=1.0)

    @torch.inference_mode()
    def chunked_decode(
        self,
        codes_list: list[torch.Tensor],
        *,
        chunk_size: int = 300,
        left_context_size: int = 25,
    ) -> list[torch.Tensor]:
        """Decode a batch of `[T_b, 16]` int64 frame matrices into 1D float32 CPU waveforms (`24 kHz`)."""
        if not codes_list:
            return []
        frame_counts = [int(c.shape[0]) for c in codes_list]
        t_max = max(frame_counts)
        if t_max <= 0:
            return [torch.zeros((0,), dtype=torch.float32) for _ in codes_list]

        bsz = len(codes_list)
        padded = torch.zeros((bsz, t_max, self.num_quantizers), dtype=torch.int64, device=self.device)
        for idx, c in enumerate(codes_list):
            if c.shape[0] > 0:
                padded[idx, : c.shape[0]].copy_(c.to(device=self.device, dtype=torch.int64).clamp(0, self.codebook_size - 1))
        codes_bqt = padded.transpose(1, 2).contiguous()  # [B, 16, T_max]

        chunks_out: list[torch.Tensor] = []
        for start in range(0, t_max, chunk_size):
            end = min(start + chunk_size, t_max)
            ctx = left_context_size if start >= left_context_size else start
            wav_chunk = self.decode_window(codes_bqt[:, :, start - ctx : end])  # [B, 1, (end - start + ctx) * 1920]
            chunks_out.append(wav_chunk[:, 0, ctx * self.upsample_rate :])
        full_wav = torch.cat(chunks_out, dim=-1).cpu()
        return [full_wav[b, : frame_counts[b] * self.upsample_rate].contiguous() for b in range(bsz)]


__all__ = [
    "QWEN_TTS_SAMPLE_RATE",
    "QWEN_TTS_UPSAMPLE_RATE",
    "Qwen12HzSpeechDecoder",
]
