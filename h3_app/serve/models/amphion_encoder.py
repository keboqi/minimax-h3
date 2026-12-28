"""Native PyTorch streaming Nemotron-3.5-ASR-0.6B FastConformer encoder (`h3_app.serve.models.amphion_encoder`).

Loads `encoder.*` directly from `nvidia/nemotron-3.5-asr-streaming-0.6b/model.safetensors` with zero
`nemo_toolkit` or `transformers` dependencies, providing:
- Exact NeMo 128-bin log-mel frontend (`16 kHz`, `n_fft=512`, `win=400`, `hop=160`, `preemph=0.97`,
  `pad_mode='constant'`, `log(mel + 2^-24)`, `normalize=None`).
- 8× causal depthwise-separable Conv2d subsampling (`256` channels -> `1024`-dim frames at `12.5 Hz` / `80 ms`).
- 24-layer cache-aware FastConformer (`hidden=1024`, `8` heads, `intermediate=4096`, `conv_kernel=9`,
  relative positional self-attention with `[56, 1]` sliding window).
- Per-session incremental streaming state (`StreamState`) + `<0.2s` pinned-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    offload_module_to_pinned_cpu,
    restore_module_to_device,
)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms @ 16 kHz
ENCODER_DIM = 1024
HOP_LENGTH = 160
WIN_LENGTH = 400
N_FFT = 512
N_MELS = 128


def _build_slaney_mel_fb(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> torch.Tensor:
    """Slaney-scale area-normalized mel filterbank `[n_mels, n_fft // 2 + 1]` matching NeMo/librosa."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    def _hz_to_mel(f: np.ndarray | float) -> np.ndarray:
        f_arr = np.asarray(f, dtype=np.float64)
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return np.where(
            f_arr >= min_log_hz,
            min_log_mel + np.log(np.maximum(f_arr, 1e-12) / min_log_hz) / logstep,
            f_arr / f_sp,
        )

    def _mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return np.where(
            m >= min_log_mel,
            min_log_hz * np.exp(logstep * (m - min_log_mel)),
            m * f_sp,
        )

    m_min = float(_hz_to_mel(f_min))
    m_max = float(_hz_to_mel(f_max))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz(m_pts)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - all_freqs[None, :]
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / max(f_diff[i], 1e-12)
        upper = ramps[i + 2] / max(f_diff[i + 1], 1e-12)
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
    fb *= enorm[:, None]
    return torch.from_numpy(fb.astype(np.float32))


@dataclass(frozen=True)
class NemotronEncoderConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 8
    conv_kernel_size: int = 9
    subsampling_conv_channels: int = 256
    subsampling_factor: int = 8
    num_mel_bins: int = 128
    sliding_window: int = 57  # 56 left + 1 current

    @classmethod
    def from_dir(cls, model_dir: Path) -> "NemotronEncoderConfig":
        cfg_path = model_dir / "config.json"
        if not cfg_path.is_file():
            return cls()
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        ec = raw.get("encoder_config") if isinstance(raw.get("encoder_config"), dict) else raw
        return cls(
            hidden_size=int(ec.get("hidden_size", 1024)),
            intermediate_size=int(ec.get("intermediate_size", 4096)),
            num_hidden_layers=int(ec.get("num_hidden_layers", 24)),
            num_attention_heads=int(ec.get("num_attention_heads", 8)),
            conv_kernel_size=int(ec.get("conv_kernel_size", 9)),
            subsampling_conv_channels=int(ec.get("subsampling_conv_channels", 256)),
            subsampling_factor=int(ec.get("subsampling_factor", 8)),
            num_mel_bins=int(ec.get("num_mel_bins", 128)),
            sliding_window=int(ec.get("sliding_window", 57)),
        )


def _causal_conv2d_stride2(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    groups: int = 1,
) -> torch.Tensor:
    """Causal time-axis + symmetric freq-axis Conv2d with kernel=3, stride=2."""
    # x: [B, C, T, F] -> pad F by (1, 1) and T by (2, 0) for causal stride-2
    x_pad = F.pad(x, (1, 1, 2, 0))
    return F.conv2d(x_pad, weight, bias, stride=2, padding=0, groups=groups)


class _DepthwiseSepStage(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, groups=channels, bias=True)
        self.pointwise_conv = nn.Conv2d(channels, channels, kernel_size=1, stride=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _causal_conv2d_stride2(x, self.depthwise_conv.weight, self.depthwise_conv.bias, groups=x.shape[1])
        return self.pointwise_conv(x)


class _CausalSubsampling(nn.Module):
    def __init__(self, cfg: NemotronEncoderConfig) -> None:
        super().__init__()
        c = cfg.subsampling_conv_channels
        self.conv_in = nn.Conv2d(1, c, kernel_size=3, stride=2, bias=True)
        self.layers = nn.ModuleList([_DepthwiseSepStage(c), _DepthwiseSepStage(c)])
        # Freq dim after 3× stride-2 with pad (1, 1): 128 -> 64 -> 32 -> 16 (or 17 with causal freq pad)
        # Inferred dynamically from loaded linear weight shape.
        self.linear = nn.Linear(c * 17, cfg.hidden_size, bias=True)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, T, F] -> [B, 1, T, F]
        x = mel.unsqueeze(1)
        # Match NeMo / HF Nemotron 3.5 CausalConv2D(kernel=3, stride=2) padding (left=2, right=1):
        # 128 -> 65 -> 33 -> 17 frequency bins (256 * 17 = 4352 exact linear input features).
        expected_f = self.linear.in_features // self.conv_in.out_channels
        if expected_f == 17:
            x = F.relu(F.conv2d(F.pad(x, (2, 1, 2, 1)), self.conv_in.weight, self.conv_in.bias, stride=2))
            for stage in self.layers:
                x = F.conv2d(
                    F.pad(x, (2, 1, 2, 1)),
                    stage.depthwise_conv.weight,
                    stage.depthwise_conv.bias,
                    stride=2,
                    groups=x.shape[1],
                )
                x = F.relu(stage.pointwise_conv(x))
        else:
            x = F.relu(_causal_conv2d_stride2(x, self.conv_in.weight, self.conv_in.bias))
            for stage in self.layers:
                x = F.relu(stage(x))
        b, c, t_out, f_out = x.shape
        x = x.transpose(1, 2).reshape(b, t_out, c * f_out)
        if x.shape[-1] != self.linear.in_features:
            if x.shape[-1] < self.linear.in_features:
                x = F.pad(x, (0, self.linear.in_features - x.shape[-1]))
            else:
                x = x[..., : self.linear.in_features]
        return self.linear(x)


class _ConformerFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.silu(self.linear1(x)))


class _ConformerConv(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 9) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1, bias=False)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor, conv_cache: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, D]
        xt = x.transpose(1, 2)  # [B, D, T]
        xt = F.glu(self.pointwise_conv1(xt), dim=1)  # [B, D, T]
        pad_left = self.kernel_size - 1
        if conv_cache is not None:
            cat = torch.cat((conv_cache, xt), dim=-1)
        else:
            cat = F.pad(xt, (pad_left, 0))
        new_cache = cat[:, :, -pad_left:].contiguous()
        xt = self.depthwise_conv(cat)
        xt = self.norm(xt.transpose(1, 2)).transpose(1, 2)
        xt = F.silu(xt)
        xt = self.pointwise_conv2(xt)
        return xt.transpose(1, 2), new_cache


class _RelPosSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, left_ctx: int = 56) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.left_ctx = left_ctx
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.relative_k_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.bias_u = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.zeros(n_heads, self.head_dim))

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        kv_cache: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T_cur, D]; kv_cache: [B, T_prev, D]
        b, t_cur, d = x.shape
        h, hd = self.n_heads, self.head_dim
        kv_in = torch.cat((kv_cache, x), dim=1) if kv_cache is not None and kv_cache.shape[1] > 0 else x
        if kv_in.shape[1] > self.left_ctx + t_cur:
            kv_in = kv_in[:, -(self.left_ctx + t_cur) :]
        t_kv = kv_in.shape[1]
        new_cache = kv_in[:, -self.left_ctx :].contiguous()

        q = self.q_proj(x).view(b, t_cur, h, hd)
        k = self.k_proj(kv_in).view(b, t_kv, h, hd).transpose(1, 2)  # [B, H, T_kv, hd]
        v = self.v_proj(kv_in).view(b, t_kv, h, hd).transpose(1, 2)

        q_u = (q + self.bias_u).transpose(1, 2)  # [B, H, T_cur, hd]
        q_v = (q + self.bias_v).transpose(1, 2)

        scale = 1.0 / math.sqrt(hd)
        ac = torch.matmul(q_u, k.transpose(-2, -1))  # [B, H, T_cur, T_kv]

        # Relative positional term using symmetric sinusoidal pos_emb [1, 2*T_kv - 1, D]
        p = self.relative_k_proj(pos_emb).view(1, -1, h, hd).transpose(1, 2)  # [1, H, P, hd]
        bd = torch.matmul(q_v, p.transpose(-2, -1))  # [B, H, T_cur, P]
        # Slice relative offsets (q_pos - k_pos) centered at P // 2
        center = p.shape[2] // 2
        q_pos = torch.arange(t_kv - t_cur, t_kv, device=x.device).unsqueeze(1)
        k_pos = torch.arange(t_kv, device=x.device).unsqueeze(0)
        rel_idx = (q_pos - k_pos + center).clamp(0, p.shape[2] - 1)  # [T_cur, T_kv]
        bd_aligned = bd.gather(-1, rel_idx.unsqueeze(0).unsqueeze(0).expand(b, h, t_cur, t_kv))

        scores = (ac + bd_aligned) * scale
        # Causal + left sliding window mask (allow right_ctx=1 within current chunk)
        dist = q_pos - k_pos
        mask = (dist < -1) | (dist > self.left_ctx)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t_cur, d)
        return self.o_proj(out), new_cache


class _ConformerLayer(nn.Module):
    def __init__(self, cfg: NemotronEncoderConfig) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.norm_feed_forward1 = nn.LayerNorm(d)
        self.feed_forward1 = _ConformerFFN(d, cfg.intermediate_size)
        self.norm_self_att = nn.LayerNorm(d)
        self.self_attn = _RelPosSelfAttn(d, cfg.num_attention_heads, left_ctx=max(1, cfg.sliding_window - 1))
        self.norm_conv = nn.LayerNorm(d)
        self.conv = _ConformerConv(d, cfg.conv_kernel_size)
        self.norm_feed_forward2 = nn.LayerNorm(d)
        self.feed_forward2 = _ConformerFFN(d, cfg.intermediate_size)
        self.norm_out = nn.LayerNorm(d)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        kv_cache: Optional[torch.Tensor] = None,
        conv_cache: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        sa, new_kv = self.self_attn(self.norm_self_att(x), pos_emb, kv_cache)
        x = x + sa
        cv, new_cv = self.conv(self.norm_conv(x), conv_cache)
        x = x + cv
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x), new_kv, new_cv


@dataclass
class EncoderStreamState:
    """Per-session streaming audio cache for `NemotronStreamingEncoder`."""

    pcm_tail: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    kv_caches: list[Optional[torch.Tensor]] = field(default_factory=list)
    conv_caches: list[Optional[torch.Tensor]] = field(default_factory=list)


_LEAD_PUNCT = " \t.,!?;:。，、！？；：…"


class _LSTMLayer(nn.Module):
    """Pure-linear LSTM cell avoiding cuDNN `_flat_weights` pointer staleness across pinned-RAM sleep/wake."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.hh = nn.Linear(hidden_size, 4 * hidden_size, bias=True)

    def step(self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gates = self.ih(x) + self.hh(h)
        i, f, g, o = gates.chunk(4, dim=-1)
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next


class NemotronRnntDecoder(nn.Module):
    """Greedy language-prompted RNNT head from `nvidia/nemotron-3.5-asr-streaming-0.6b`."""

    def __init__(
        self,
        *,
        enc_dim: int = 1024,
        prompt_hidden: int = 2048,
        pred_hidden: int = 640,
        pred_layers: int = 2,
        joint_hidden: int = 640,
        vocab_size: int = 13088,
        blank_id: int = 13087,
        max_symbols: int = 6,
        decode_fn: Callable[[list[int]], str],
    ) -> None:
        super().__init__()
        self.blank_id = int(blank_id)
        self.pred_hidden = int(pred_hidden)
        self.pred_layers = int(pred_layers)
        self.max_symbols = max(1, int(max_symbols))
        self.decode_fn = decode_fn
        # Fold constant `default_prompt_id` one-hot into `prompt_in.bias` (zero per-frame concat overhead).
        self.prompt_in = nn.Linear(enc_dim, prompt_hidden, bias=True)
        self.prompt_out = nn.Linear(prompt_hidden, enc_dim, bias=True)
        self.joint_enc = nn.Linear(enc_dim, joint_hidden, bias=True)
        self.embed = nn.Embedding(vocab_size, pred_hidden)
        self.lstm_layers = nn.ModuleList([_LSTMLayer(pred_hidden, pred_hidden) for _ in range(pred_layers)])
        self.joint_pred = nn.Linear(pred_hidden, joint_hidden, bias=True)
        self.joint_out = nn.Linear(joint_hidden, vocab_size, bias=True)

    @torch.inference_mode()
    def _predict_step(
        self,
        token_id: int,
        h_list: list[torch.Tensor],
        c_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        dev = self.prompt_in.weight.device
        dt = self.prompt_in.weight.dtype
        if token_id == self.blank_id:
            x = torch.zeros((1, self.pred_hidden), device=dev, dtype=dt)
        else:
            tok_t = torch.tensor([min(max(0, token_id), self.embed.num_embeddings - 1)], dtype=torch.long, device=dev)
            x = self.embed(tok_t).to(dt)
        next_h: list[torch.Tensor] = []
        next_c: list[torch.Tensor] = []
        for idx, cell in enumerate(self.lstm_layers):
            x, c_new = cell.step(x, h_list[idx], c_list[idx])
            next_h.append(x)
            next_c.append(c_new)
        return self.joint_pred(x), next_h, next_c

    @torch.inference_mode()
    def decode_frames(self, enc_frames: torch.Tensor) -> str:
        """Greedy RNNT decode `[T, enc_dim]` encoder frames into clean spoken text."""
        if enc_frames.ndim != 2 or enc_frames.shape[0] == 0:
            return ""
        dev = self.prompt_in.weight.device
        dt = self.prompt_in.weight.dtype
        f_proj = self.joint_enc(self.prompt_out(F.relu(self.prompt_in(enc_frames.to(device=dev, dtype=dt)))))
        h_list = [torch.zeros((1, self.pred_hidden), device=dev, dtype=dt) for _ in range(self.pred_layers)]
        c_list = [torch.zeros((1, self.pred_hidden), device=dev, dtype=dt) for _ in range(self.pred_layers)]
        g_cur, h_list, c_list = self._predict_step(self.blank_id, h_list, c_list)
        out_ids: list[int] = []
        for t in range(int(f_proj.shape[0])):
            ft = f_proj[t : t + 1]
            for _ in range(self.max_symbols):
                tok = int(self.joint_out(F.relu(ft + g_cur)).argmax(dim=-1).item())
                if tok == self.blank_id:
                    break
                out_ids.append(tok)
                g_cur, h_list, c_list = self._predict_step(tok, h_list, c_list)
        if not out_ids:
            return ""
        return self.decode_fn(out_ids).lstrip(_LEAD_PUNCT).strip()

    @classmethod
    def try_from_safetensors(
        cls,
        model_dir: Path,
        st_path: Path,
        raw_cfg: dict[str, Any],
        hdr: dict[str, Any],
        bulk: PinnedBulkLoader,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional["NemotronRnntDecoder"]:
        req_keys = (
            "prompt_projector.linear_1.weight",
            "prompt_projector.linear_1.bias",
            "prompt_projector.linear_2.weight",
            "prompt_projector.linear_2.bias",
            "encoder_projector.weight",
            "encoder_projector.bias",
            "decoder.embedding.weight",
            "decoder.decoder_projector.weight",
            "decoder.decoder_projector.bias",
            "joint.head.weight",
            "joint.head.bias",
        )
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.is_file() or not all(k in hdr for k in req_keys):
            return None
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        if not hasattr(tok, "decode") and hasattr(tok, "compile"):
            tok = tok.compile()
        vsize = int(tok.get_vocab_size())
        skip_ids: set[int] = set()
        for tid in range(vsize):
            piece = tok.id_to_token(tid)
            if isinstance(piece, str) and piece.startswith("<") and piece.endswith(">"):
                skip_ids.add(tid)

        def _decode_ids(ids: list[int]) -> str:
            filtered = [i for i in ids if 0 <= i < vsize and i not in skip_ids]
            return tok.decode(filtered, skip_special_tokens=True) if filtered else ""

        dec_keys = [k for k in hdr.keys() if not k.startswith("encoder.")]
        sd, _ = bulk.load_tensors_to_device(st_path, dec_keys)

        w1 = sd["prompt_projector.linear_1.weight"]
        b1 = sd["prompt_projector.linear_1.bias"]
        enc_dim = int(sd["encoder_projector.weight"].shape[1])
        prompt_hidden = int(w1.shape[0])
        num_prompts = max(0, int(w1.shape[1]) - enc_dim)
        prompt_idx = int(raw_cfg.get("default_prompt_id", 101))
        pred_hidden = int(sd["decoder.embedding.weight"].shape[1])
        vocab_out = int(sd["joint.head.weight"].shape[0])
        blank_id = int(raw_cfg.get("blank_token_id", vocab_out - 1))
        joint_hidden = int(sd["encoder_projector.weight"].shape[0])
        pred_layers = int(raw_cfg.get("num_decoder_layers", 2))

        rnnt = cls(
            enc_dim=enc_dim,
            prompt_hidden=prompt_hidden,
            pred_hidden=pred_hidden,
            pred_layers=pred_layers,
            joint_hidden=joint_hidden,
            vocab_size=vocab_out,
            blank_id=blank_id,
            decode_fn=_decode_ids,
        )
        with torch.no_grad():
            rnnt.prompt_in.weight.copy_(w1[:, :enc_dim])
            folded_bias = b1 + (w1[:, enc_dim + prompt_idx] if 0 <= prompt_idx < num_prompts else 0.0)
            rnnt.prompt_in.bias.copy_(folded_bias)
            rnnt.prompt_out.weight.copy_(sd["prompt_projector.linear_2.weight"])
            rnnt.prompt_out.bias.copy_(sd["prompt_projector.linear_2.bias"])
            rnnt.joint_enc.weight.copy_(sd["encoder_projector.weight"])
            rnnt.joint_enc.bias.copy_(sd["encoder_projector.bias"])
            rnnt.embed.weight.copy_(sd["decoder.embedding.weight"])
            for li in range(pred_layers):
                rnnt.lstm_layers[li].ih.weight.copy_(sd[f"decoder.lstm.weight_ih_l{li}"])
                rnnt.lstm_layers[li].ih.bias.copy_(sd[f"decoder.lstm.bias_ih_l{li}"])
                rnnt.lstm_layers[li].hh.weight.copy_(sd[f"decoder.lstm.weight_hh_l{li}"])
                rnnt.lstm_layers[li].hh.bias.copy_(sd[f"decoder.lstm.bias_hh_l{li}"])
            rnnt.joint_pred.weight.copy_(sd["decoder.decoder_projector.weight"])
            rnnt.joint_pred.bias.copy_(sd["decoder.decoder_projector.bias"])
            rnnt.joint_out.weight.copy_(sd["joint.head.weight"])
            rnnt.joint_out.bias.copy_(sd["joint.head.bias"])
        rnnt.to(device=device, dtype=dtype)
        rnnt.eval()
        return rnnt


class NemotronStreamingEncoder(nn.Module):
    """Pure-PyTorch cache-aware streaming Nemotron 0.6B FastConformer encoder (+ optional RNNT head)."""

    def __init__(
        self,
        cfg: NemotronEncoderConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        rnnt_decoder: Optional[NemotronRnntDecoder] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.subsampling = _CausalSubsampling(cfg)
        self.layers = nn.ModuleList([_ConformerLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.rnnt_decoder: Optional[NemotronRnntDecoder] = rnnt_decoder
        self.register_buffer("mel_fb", _build_slaney_mel_fb(), persistent=False)
        self.register_buffer("stft_window", torch.hann_window(WIN_LENGTH, periodic=False), persistent=False)
        self._sleeping = False

    @property
    def has_rnnt(self) -> bool:
        return self.rnnt_decoder is not None

    def _sinusoidal_rel_pos(self, max_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        d = self.cfg.hidden_size
        pos = torch.arange(max_len - 1, -max_len, -1, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe = torch.zeros(2 * max_len - 1, d, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0).to(dtype)

    def _mel(self, samples: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        if wav.numel() > 1:
            wav = torch.cat((wav[:1], wav[1:] - 0.97 * wav[:-1]), dim=0)
        if wav.numel() < WIN_LENGTH:
            wav = F.pad(wav, (0, WIN_LENGTH - wav.numel()))
        stft = torch.stft(
            wav,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            window=self.stft_window.to(device=self.device, dtype=torch.float32),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = stft.abs().pow(2.0)
        mel = torch.matmul(self.mel_fb.to(device=self.device, dtype=torch.float32), power)
        return torch.log(mel + (2.0 ** -24)).transpose(0, 1).unsqueeze(0).to(self.dtype)  # [1, T, 128]

    def new_state(self) -> EncoderStreamState:
        n = len(self.layers)
        return EncoderStreamState(kv_caches=[None] * n, conv_caches=[None] * n)

    @torch.inference_mode()
    def encode_chunk(
        self,
        pcm_16k: np.ndarray,
        state: Optional[EncoderStreamState] = None,
    ) -> torch.Tensor:
        """Encode 16 kHz mono float32 waveform into `[T_frames, 1024]` 80 ms encoder frames."""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return torch.empty((0, self.cfg.hidden_size), device=self.device, dtype=self.dtype)
        mel = self._mel(arr)
        x = self.subsampling(mel)  # [1, T', D]
        t_cur = x.shape[1]
        if t_cur == 0:
            return torch.empty((0, self.cfg.hidden_size), device=self.device, dtype=self.dtype)
        max_kv = self.cfg.sliding_window + t_cur
        pos_emb = self._sinusoidal_rel_pos(max_kv, self.device, self.dtype)
        for i, layer in enumerate(self.layers):
            kv_c = state.kv_caches[i] if state is not None else None
            cv_c = state.conv_caches[i] if state is not None else None
            x, new_kv, new_cv = layer(x, pos_emb, kv_c, cv_c)
            if state is not None:
                state.kv_caches[i] = new_kv
                state.conv_caches[i] = new_cv
        return x.squeeze(0)  # [T', 1024]

    @torch.inference_mode()
    def transcribe_pcm_16k(self, pcm_16k: np.ndarray) -> str:
        """Encode and greedy-RNNT-transcribe a 16 kHz mono float32 utterance into text."""
        if self.rnnt_decoder is None or self._sleeping:
            return ""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size < HOP_LENGTH * 4:
            return ""
        max_frames = (arr.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES
        frames = self.encode_chunk(arr, state=None)
        if frames.shape[0] > max_frames:
            frames = frames[:max_frames]
        return self.rnnt_decoder.decode_frames(frames)

    def sleep(self) -> None:
        if self._sleeping:
            return
        offload_module_to_pinned_cpu(self, self.device)
        cuda_sync_and_empty_cache(self.device)
        self._sleeping = True

    def wake_up(self) -> None:
        if not self._sleeping:
            return
        restore_module_to_device(self, self.device)
        cuda_sync(self.device)
        self._sleeping = False

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "NemotronStreamingEncoder":
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        root = Path(model_dir).resolve()
        cfg = NemotronEncoderConfig.from_dir(root)
        st_path = root / "model.safetensors"
        if not st_path.is_file():
            cands = sorted(root.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No model.safetensors found in Nemotron encoder dir: {root}")
            st_path = cands[0]

        stamp(f"Loading Nemotron 0.6B streaming encoder ({root.name}) onto {dev}")
        raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8")) if (root / "config.json").is_file() else {}
        model = cls(cfg, device=dev, dtype=dt)
        rnnt_dec: Optional[NemotronRnntDecoder] = None
        with PinnedBulkLoader(dev) as bulk:
            _, hdr, _ = bulk.read_header(st_path)
            enc_keys = [k for k in hdr.keys() if k.startswith("encoder.")]
            sd_raw, _ = bulk.load_tensors_to_device(st_path, enc_keys)
            try:
                rnnt_dec = NemotronRnntDecoder.try_from_safetensors(
                    root, st_path, raw_cfg, hdr, bulk, device=dev, dtype=dt
                )
            except Exception as exc:
                stamp(f"Nemotron RNNT decoder load skipped ({exc}); encoder-only mode active")

        # Adapt linear in_features if checkpoint uses 16 vs 17 freq bins
        lin_w = sd_raw.get("encoder.subsampling.linear.weight")
        if lin_w is not None and lin_w.shape[1] != model.subsampling.linear.in_features:
            model.subsampling.linear = nn.Linear(lin_w.shape[1], cfg.hidden_size, bias=True)

        remapped = {k[len("encoder.") :]: v.to(device=dev, dtype=dt) for k, v in sd_raw.items()}
        model.to(device=dev, dtype=dt)
        model.mel_fb = model.mel_fb.to(device=dev, dtype=torch.float32)
        model.stft_window = model.stft_window.to(device=dev, dtype=torch.float32)
        model.load_state_dict(remapped, strict=False)
        model.rnnt_decoder = rnnt_dec
        model.eval()
        return model


__all__ = [
    "ENCODER_DIM",
    "EncoderStreamState",
    "FRAME_SAMPLES",
    "NemotronEncoderConfig",
    "NemotronStreamingEncoder",
    "SAMPLE_RATE",
]
