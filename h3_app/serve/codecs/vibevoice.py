"""Pure-PyTorch causal 24 kHz 7.5 Hz `VibeVoiceCodec` for Haru Full-Duplex (`h3_app.serve.codecs.vibevoice`).

Implements bit-exact numerical parity with `higurashi-ai/Haru` (`vibevoice_codec.py`):
- 33-state causal encoder (`[B, 1, T_pcm] -> [B, ceil(T_pcm / 3200), 64]`, strides `[2, 2, 4, 5, 5, 8]`)
- 33-state causal decoder (`[B, T_lat, 64] -> [B, T_lat * 3200]`, transposed strides `[8, 5, 5, 4, 2, 2]`)
- 1-centered `RMSNorm(eps=1e-5)` + depthwise `k=7` causal ConvNeXt-style blocks with `gamma` & `ffn_gamma`
- Stochastic `sample(mean)` (`mean + randn(B, 1, 1) * (latent_std / 0.8) * randn(B, T, D)`)
- Exact streaming equivalence: whole-clip `encode`/`decode` with zero initial state is bit-identical
  to frame-by-frame `VibeVoiceCodecStream` stepping at `7.5 Hz` (`3200` samples/frame).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

HARU_SAMPLE_RATE = 24000
HARU_FRAME_SAMPLES = 3200  # 24000 / 7.5 = 3200 (133.33 ms)
HARU_FRAME_RATE = 7.5


def _rms_norm_1centered(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
    return y.to(x.dtype)


def _causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    state: torch.Tensor | None,
    *,
    stride: int = 1,
    groups: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal 1D convolution with explicit `[B, C_in, kernel - stride]` left-context state."""
    b, c_in, t_len = x.shape
    kernel = int(weight.shape[-1])
    ctx = max(0, kernel - int(stride))
    if state is None:
        state = torch.zeros((b, c_in, ctx), dtype=x.dtype, device=x.device)
    if stride > 1 and (t_len % stride) != 0:
        pad_r = stride - (t_len % stride)
        x = F.pad(x, (0, pad_r))
    x_ext = torch.cat((state, x), dim=-1) if ctx > 0 else x
    y = F.conv1d(x_ext, weight, bias, stride=stride, groups=groups)
    new_state = x_ext[..., x_ext.shape[-1] - ctx :].contiguous() if ctx > 0 else state
    return y, new_state


def _causal_conv_transpose1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    state: torch.Tensor | None,
    *,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal transposed 1D convolution (`kernel = 2 * stride`) with `[B, C_out, stride]` overlap state."""
    b = int(x.shape[0])
    t_in = int(x.shape[-1])
    c_out = int(weight.shape[1])
    if state is None:
        state = torch.zeros((b, c_out, stride), dtype=x.dtype, device=x.device)
    # Upstream applies conv_transpose1d WITHOUT bias, adds overlap `state` to the leading `stride` samples,
    # adds `bias[:, None]` to the emitted `T_in * stride` samples, and saves the trailing `stride` tail!
    y = F.conv_transpose1d(x, weight, bias=None, stride=stride)
    n_emit = t_in * stride
    head = torch.cat((y[..., :stride] + state, y[..., stride:n_emit]), dim=-1) + bias.view(1, c_out, 1)
    new_state = y[..., n_emit:].contiguous()
    return head, new_state


@dataclass
class _VibeBlockWeights:
    norm_w: torch.Tensor
    conv_w: torch.Tensor
    conv_b: torch.Tensor
    gamma: torch.Tensor
    ffn_norm_w: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor
    ffn_gamma: torch.Tensor


def _vibe_block_forward(
    x_bct: torch.Tensor,
    w: _VibeBlockWeights,
    state: torch.Tensor | None,
    *,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    c_dim = int(x_bct.shape[1])
    normed = _rms_norm_1centered(x_bct.transpose(1, 2), w.norm_w, eps=norm_eps).transpose(1, 2)
    y, new_state = _causal_conv1d(normed, w.conv_w, w.conv_b, state, stride=1, groups=c_dim)
    x_mid = (x_bct.float() + y.float() * w.gamma.float().view(1, c_dim, 1)).to(x_bct.dtype)

    ffn_in = _rms_norm_1centered(x_mid.transpose(1, 2), w.ffn_norm_w, eps=norm_eps)
    h = F.linear(F.gelu(F.linear(ffn_in, w.fc1_w, w.fc1_b)), w.fc2_w, w.fc2_b)
    out = (x_mid.float() + (h.float() * w.ffn_gamma.float()).transpose(1, 2)).to(x_bct.dtype)
    return out, new_state


def _causal_conv1d_slots(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    pool_state: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    stride: int = 1,
    groups: int = 1,
) -> torch.Tensor:
    """Slot-indexed causal 1D convolution updating `pool_state[slot_ids]` in-place (CUDA-graph safe)."""
    ctx = int(pool_state.shape[-1])
    t_len = int(x.shape[-1])
    if stride > 1 and (t_len % stride) != 0:
        x = F.pad(x, (0, stride - (t_len % stride)))
    if ctx > 0:
        prev = pool_state.index_select(0, slot_ids)
        x_ext = torch.cat((prev, x), dim=-1)
        y = F.conv1d(x_ext, weight, bias, stride=stride, groups=groups)
        pool_state.index_copy_(0, slot_ids, x_ext[..., x_ext.shape[-1] - ctx :].contiguous())
        return y
    return F.conv1d(x, weight, bias, stride=stride, groups=groups)


def _causal_conv_transpose1d_slots(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    pool_state: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    stride: int,
) -> torch.Tensor:
    """Slot-indexed causal transposed 1D convolution updating `pool_state[slot_ids]` in-place (CUDA-graph safe)."""
    t_in = int(x.shape[-1])
    c_out = int(weight.shape[1])
    prev = pool_state.index_select(0, slot_ids)
    y = F.conv_transpose1d(x, weight, bias=None, stride=stride)
    n_emit = t_in * stride
    head = torch.cat((y[..., :stride] + prev, y[..., stride:n_emit]), dim=-1) + bias.view(1, c_out, 1)
    pool_state.index_copy_(0, slot_ids, y[..., n_emit:].contiguous())
    return head


def _vibe_block_forward_slots(
    x_bct: torch.Tensor,
    w: _VibeBlockWeights,
    pool_state: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    norm_eps: float,
) -> torch.Tensor:
    c_dim = int(x_bct.shape[1])
    normed = _rms_norm_1centered(x_bct.transpose(1, 2), w.norm_w, eps=norm_eps).transpose(1, 2)
    y = _causal_conv1d_slots(normed, w.conv_w, w.conv_b, pool_state, slot_ids, stride=1, groups=c_dim)
    x_mid = (x_bct.float() + y.float() * w.gamma.float().view(1, c_dim, 1)).to(x_bct.dtype)

    ffn_in = _rms_norm_1centered(x_mid.transpose(1, 2), w.ffn_norm_w, eps=norm_eps)
    h = F.linear(F.gelu(F.linear(ffn_in, w.fc1_w, w.fc1_b)), w.fc2_w, w.fc2_b)
    return (x_mid.float() + (h.float() * w.ffn_gamma.float()).transpose(1, 2)).to(x_bct.dtype)


@dataclass
class VibeVoiceCodecState:
    enc_states: list[torch.Tensor | None]
    dec_states: list[torch.Tensor | None]


class VibeVoiceCodecSlotPool:
    """Slot-indexed causal convolution state pool enabling batched, CUDA-graph-captured codec encode/decode.

    Reserves `scratch_slot = max_slots` so padded CUDA graph bucket rows never corrupt live sessions.
    Exposes `.generation` compatible with `DecodeGraphs`.
    """

    def __init__(
        self,
        *,
        max_slots: int,
        enc_specs: list[tuple[int, int]],
        dec_specs: list[tuple[int, int]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_slots = max(1, int(max_slots))
        self.scratch_slot = self.max_slots
        self.total_slots = self.max_slots + 1
        self._enc_specs = list(enc_specs)
        self._dec_specs = list(dec_specs)
        self.device = device
        self.dtype = dtype
        self.enc_states: list[torch.Tensor] = []
        self.dec_states: list[torch.Tensor] = []
        self.generation = 0
        self._allocate()

    def _allocate(self) -> None:
        self.generation += 1
        with torch.inference_mode(False), torch.no_grad():
            self.enc_states = [
                torch.zeros((self.total_slots, c_dim, ctx), dtype=self.dtype, device=self.device)
                for c_dim, ctx in self._enc_specs
            ]
            self.dec_states = [
                torch.zeros((self.total_slots, c_dim, ctx), dtype=self.dtype, device=self.device)
                for c_dim, ctx in self._dec_specs
            ]

    def reset_slot(self, slot: int) -> None:
        for st in self.enc_states:
            st[slot].zero_()
        for st in self.dec_states:
            st[slot].zero_()

    def drop_all(self) -> None:
        self.generation += 1
        self.enc_states.clear()
        self.dec_states.clear()

    def restore_initial(self, device: torch.device) -> None:
        self.device = device
        self._allocate()


class VibeVoiceCodec:
    """Causal 24 kHz `VibeVoiceCodec` (`3200` samples/frame = `7.5 Hz`, `64`-dim continuous latents)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        latent_dim: int,
        frame_samples: int,
        norm_eps: float,
        latent_std: float,
        enc_stem_w: torch.Tensor,
        enc_stem_b: torch.Tensor,
        enc_down_ws: list[torch.Tensor],
        enc_down_bs: list[torch.Tensor],
        enc_strides: list[int],
        enc_stages: list[list[_VibeBlockWeights]],
        enc_head_w: torch.Tensor,
        enc_head_b: torch.Tensor,
        dec_stem_w: torch.Tensor,
        dec_stem_b: torch.Tensor,
        dec_up_ws: list[torch.Tensor],
        dec_up_bs: list[torch.Tensor],
        dec_strides: list[int],
        dec_stages: list[list[_VibeBlockWeights]],
        dec_head_w: torch.Tensor,
        dec_head_b: torch.Tensor,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.latent_dim = int(latent_dim)
        self.frame_samples = int(frame_samples)
        self.norm_eps = float(norm_eps)
        self.latent_std = float(latent_std)
        self.sample_noise_mult = self.latent_std / 0.8  # 0.5 / 0.8 = 0.625

        self.enc_stem_w = enc_stem_w
        self.enc_stem_b = enc_stem_b
        self.enc_down_ws = enc_down_ws
        self.enc_down_bs = enc_down_bs
        self.enc_strides = enc_strides
        self.enc_stages = enc_stages
        self.enc_head_w = enc_head_w
        self.enc_head_b = enc_head_b

        self.dec_stem_w = dec_stem_w
        self.dec_stem_b = dec_stem_b
        self.dec_up_ws = dec_up_ws
        self.dec_up_bs = dec_up_bs
        self.dec_strides = dec_strides
        self.dec_stages = dec_stages
        self.dec_head_w = dec_head_w
        self.dec_head_b = dec_head_b

        self.num_enc_states = 2 + len(self.enc_down_ws) + sum(len(s) for s in self.enc_stages)
        self.num_dec_states = 2 + len(self.dec_up_ws) + sum(len(s) for s in self.dec_stages)

    def weight_refs(self) -> list[tuple[Any, Any]]:
        refs: list[tuple[Any, Any]] = [
            (self, "enc_stem_w"),
            (self, "enc_stem_b"),
            (self, "enc_head_w"),
            (self, "enc_head_b"),
            (self, "dec_stem_w"),
            (self, "dec_stem_b"),
            (self, "dec_head_w"),
            (self, "dec_head_b"),
        ]
        for lst_name in ("enc_down_ws", "enc_down_bs", "dec_up_ws", "dec_up_bs"):
            lst = getattr(self, lst_name)
            for idx in range(len(lst)):
                refs.append((lst, idx))
        for stage_group in (self.enc_stages, self.dec_stages):
            for st in stage_group:
                for blk in st:
                    refs.extend(
                        (blk, a)
                        for a in (
                            "norm_w",
                            "conv_w",
                            "conv_b",
                            "gamma",
                            "ffn_norm_w",
                            "fc1_w",
                            "fc1_b",
                            "fc2_w",
                            "fc2_b",
                            "ffn_gamma",
                        )
                    )
        return refs

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        ccfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        prefix: str = "codec.",
    ) -> "VibeVoiceCodec":
        latent_dim = int(ccfg.get("latent_dim", 64))
        norm_eps = float(ccfg.get("norm_eps", 1e-5))
        latent_std = float(ccfg.get("latent_std", 0.5))

        def _pop_stages(side_pfx: str) -> list[list[_VibeBlockWeights]]:
            stages: list[list[_VibeBlockWeights]] = []
            si = 0
            while f"{side_pfx}stages.{si}.0.norm.weight" in raw:
                blocks: list[_VibeBlockWeights] = []
                bi = 0
                while f"{side_pfx}stages.{si}.{bi}.norm.weight" in raw:
                    bp = f"{side_pfx}stages.{si}.{bi}"
                    blocks.append(
                        _VibeBlockWeights(
                            norm_w=raw.pop(f"{bp}.norm.weight"),
                            conv_w=raw.pop(f"{bp}.conv.weight"),
                            conv_b=raw.pop(f"{bp}.conv.bias"),
                            gamma=raw.pop(f"{bp}.gamma"),
                            ffn_norm_w=raw.pop(f"{bp}.ffn_norm.weight"),
                            fc1_w=raw.pop(f"{bp}.fc1.weight"),
                            fc1_b=raw.pop(f"{bp}.fc1.bias"),
                            fc2_w=raw.pop(f"{bp}.fc2.weight"),
                            fc2_b=raw.pop(f"{bp}.fc2.bias"),
                            ffn_gamma=raw.pop(f"{bp}.ffn_gamma"),
                        )
                    )
                    bi += 1
                stages.append(blocks)
                si += 1
            return stages

        ep = f"{prefix}encoder."
        enc_stem_w = raw.pop(f"{ep}stem.weight")
        enc_stem_b = raw.pop(f"{ep}stem.bias")
        enc_down_ws: list[torch.Tensor] = []
        enc_down_bs: list[torch.Tensor] = []
        enc_strides: list[int] = []
        di = 0
        while f"{ep}down.{di}.weight" in raw:
            dw = raw.pop(f"{ep}down.{di}.weight")
            db = raw.pop(f"{ep}down.{di}.bias")
            enc_down_ws.append(dw)
            enc_down_bs.append(db)
            enc_strides.append(max(1, int(dw.shape[-1]) // 2))
            di += 1
        enc_stages = _pop_stages(ep)
        enc_head_w = raw.pop(f"{ep}head.weight")
        enc_head_b = raw.pop(f"{ep}head.bias")

        dp = f"{prefix}decoder."
        dec_stem_w = raw.pop(f"{dp}stem.weight")
        dec_stem_b = raw.pop(f"{dp}stem.bias")
        dec_up_ws: list[torch.Tensor] = []
        dec_up_bs: list[torch.Tensor] = []
        dec_strides: list[int] = []
        ui = 0
        while f"{dp}up.{ui}.weight" in raw:
            uw = raw.pop(f"{dp}up.{ui}.weight")
            ub = raw.pop(f"{dp}up.{ui}.bias")
            dec_up_ws.append(uw)
            dec_up_bs.append(ub)
            dec_strides.append(max(1, int(uw.shape[-1]) // 2))
            ui += 1
        dec_stages = _pop_stages(dp)
        dec_head_w = raw.pop(f"{dp}head.weight")
        dec_head_b = raw.pop(f"{dp}head.bias")

        frame_samples = math.prod(enc_strides) if enc_strides else HARU_FRAME_SAMPLES

        return cls(
            device=device,
            dtype=dtype,
            latent_dim=latent_dim,
            frame_samples=frame_samples,
            norm_eps=norm_eps,
            latent_std=latent_std,
            enc_stem_w=enc_stem_w,
            enc_stem_b=enc_stem_b,
            enc_down_ws=enc_down_ws,
            enc_down_bs=enc_down_bs,
            enc_strides=enc_strides,
            enc_stages=enc_stages,
            enc_head_w=enc_head_w,
            enc_head_b=enc_head_b,
            dec_stem_w=dec_stem_w,
            dec_stem_b=dec_stem_b,
            dec_up_ws=dec_up_ws,
            dec_up_bs=dec_up_bs,
            dec_strides=dec_strides,
            dec_stages=dec_stages,
            dec_head_w=dec_head_w,
            dec_head_b=dec_head_b,
        )

    def new_state(self) -> VibeVoiceCodecState:
        return VibeVoiceCodecState(
            enc_states=[None] * self.num_enc_states,
            dec_states=[None] * self.num_dec_states,
        )

    def new_slot_pool(self, max_slots: int) -> VibeVoiceCodecSlotPool:
        """Allocate a slot-indexed `(enc_states, dec_states)` pool matching every conv layer's exact context."""
        enc_specs: list[tuple[int, int]] = [
            (int(self.enc_stem_w.shape[1]), max(0, int(self.enc_stem_w.shape[-1]) - 1))
        ]
        for s_idx, blocks in enumerate(self.enc_stages):
            if s_idx > 0:
                d_idx = s_idx - 1
                dw = self.enc_down_ws[d_idx]
                enc_specs.append((int(dw.shape[1]), max(0, int(dw.shape[-1]) - int(self.enc_strides[d_idx]))))
            for blk in blocks:
                enc_specs.append((int(blk.conv_w.shape[0]), max(0, int(blk.conv_w.shape[-1]) - 1)))
        enc_specs.append((int(self.enc_head_w.shape[1]), max(0, int(self.enc_head_w.shape[-1]) - 1)))

        dec_specs: list[tuple[int, int]] = [
            (int(self.dec_stem_w.shape[1]), max(0, int(self.dec_stem_w.shape[-1]) - 1))
        ]
        for s_idx, blocks in enumerate(self.dec_stages):
            if s_idx > 0:
                u_idx = s_idx - 1
                uw = self.dec_up_ws[u_idx]
                dec_specs.append((int(uw.shape[1]), int(self.dec_strides[u_idx])))
            for blk in blocks:
                dec_specs.append((int(blk.conv_w.shape[0]), max(0, int(blk.conv_w.shape[-1]) - 1)))
        dec_specs.append((int(self.dec_head_w.shape[1]), max(0, int(self.dec_head_w.shape[-1]) - 1)))

        return VibeVoiceCodecSlotPool(
            max_slots=max_slots,
            enc_specs=enc_specs,
            dec_specs=dec_specs,
            device=self.device,
            dtype=self.dtype,
        )

    @torch.inference_mode()
    def encode_frame_slots(
        self,
        pcm: torch.Tensor,
        slot_ids: torch.Tensor,
        pool: VibeVoiceCodecSlotPool,
    ) -> torch.Tensor:
        """Batched slot-indexed single-frame encode (`[B, frame_samples]` -> `[B, 1, latent_dim]`, CUDA-graph safe)."""
        x = pcm.unsqueeze(1) if pcm.ndim == 2 else pcm
        x = x.to(device=self.device, dtype=self.dtype)
        slots_l = slot_ids if slot_ids.dtype == torch.long else slot_ids.to(torch.long)
        st_list = pool.enc_states
        cursor = 0

        x = _causal_conv1d_slots(x, self.enc_stem_w, self.enc_stem_b, st_list[cursor], slots_l, stride=1)
        cursor += 1
        for s_idx, blocks in enumerate(self.enc_stages):
            if s_idx > 0:
                d_idx = s_idx - 1
                x = _causal_conv1d_slots(
                    x,
                    self.enc_down_ws[d_idx],
                    self.enc_down_bs[d_idx],
                    st_list[cursor],
                    slots_l,
                    stride=self.enc_strides[d_idx],
                )
                cursor += 1
            for blk in blocks:
                x = _vibe_block_forward_slots(x, blk, st_list[cursor], slots_l, norm_eps=self.norm_eps)
                cursor += 1
        x = _causal_conv1d_slots(x, self.enc_head_w, self.enc_head_b, st_list[cursor], slots_l, stride=1)
        return x.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def decode_frame_slots(
        self,
        latents: torch.Tensor,
        slot_ids: torch.Tensor,
        pool: VibeVoiceCodecSlotPool,
    ) -> torch.Tensor:
        """Batched slot-indexed single-frame decode (`[B, 1, latent_dim]` -> `[B, frame_samples]`, CUDA-graph safe)."""
        if latents.ndim == 2:
            latents = latents.unsqueeze(1)
        x = latents.to(device=self.device, dtype=self.dtype).transpose(1, 2).contiguous()
        slots_l = slot_ids if slot_ids.dtype == torch.long else slot_ids.to(torch.long)
        st_list = pool.dec_states
        cursor = 0

        x = _causal_conv1d_slots(x, self.dec_stem_w, self.dec_stem_b, st_list[cursor], slots_l, stride=1)
        cursor += 1
        for s_idx, blocks in enumerate(self.dec_stages):
            if s_idx > 0:
                u_idx = s_idx - 1
                x = _causal_conv_transpose1d_slots(
                    x,
                    self.dec_up_ws[u_idx],
                    self.dec_up_bs[u_idx],
                    st_list[cursor],
                    slots_l,
                    stride=self.dec_strides[u_idx],
                )
                cursor += 1
            for blk in blocks:
                x = _vibe_block_forward_slots(x, blk, st_list[cursor], slots_l, norm_eps=self.norm_eps)
                cursor += 1
        x = _causal_conv1d_slots(x, self.dec_head_w, self.dec_head_b, st_list[cursor], slots_l, stride=1)
        return x[:, 0, :].contiguous()

    @torch.inference_mode()
    def encode(
        self,
        pcm: torch.Tensor,
        state: VibeVoiceCodecState | None = None,
    ) -> torch.Tensor:
        """Encode `[B, T_pcm]` or `[B, 1, T_pcm]` -> `[B, ceil(T_pcm / frame_samples), latent_dim]`."""
        if pcm.ndim == 1:
            x = pcm.view(1, 1, -1)
        elif pcm.ndim == 2:
            x = pcm.unsqueeze(1)
        else:
            x = pcm
        x = x.to(device=self.device, dtype=self.dtype)
        if int(x.shape[-1]) == 0:
            return torch.zeros((x.shape[0], 0, self.latent_dim), dtype=self.dtype, device=self.device)
        if (int(x.shape[-1]) % self.frame_samples) != 0:
            pad_tail = self.frame_samples - (int(x.shape[-1]) % self.frame_samples)
            x = F.pad(x, (0, pad_tail))

        st_list = state.enc_states if state is not None else [None] * self.num_enc_states
        cursor = 0

        x, st_list[cursor] = _causal_conv1d(x, self.enc_stem_w, self.enc_stem_b, st_list[cursor], stride=1)
        cursor += 1

        for s_idx, blocks in enumerate(self.enc_stages):
            if s_idx > 0:
                d_idx = s_idx - 1
                x, st_list[cursor] = _causal_conv1d(
                    x,
                    self.enc_down_ws[d_idx],
                    self.enc_down_bs[d_idx],
                    st_list[cursor],
                    stride=self.enc_strides[d_idx],
                )
                cursor += 1
            for blk in blocks:
                x, st_list[cursor] = _vibe_block_forward(x, blk, st_list[cursor], norm_eps=self.norm_eps)
                cursor += 1

        x, st_list[cursor] = _causal_conv1d(x, self.enc_head_w, self.enc_head_b, st_list[cursor], stride=1)
        return x.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def sample(
        self,
        mean: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Exact `codec.sample(mean [B, T, 64]) -> float32 [B, T, 64]` (`scale * 0.625 * noise`)."""
        b, t_len, d = mean.shape
        if generator is not None and generator.device.type == "cpu":
            scale = torch.randn((b, 1, 1), generator=generator, dtype=torch.float32).to(
                device=mean.device, dtype=mean.dtype
            )
            noise = torch.randn((b, t_len, d), generator=generator, dtype=torch.float32).to(
                device=mean.device, dtype=mean.dtype
            )
        else:
            scale = torch.randn((b, 1, 1), generator=generator, device=mean.device, dtype=mean.dtype)
            noise = torch.randn((b, t_len, d), generator=generator, device=mean.device, dtype=mean.dtype)
        return (mean + scale * self.sample_noise_mult * noise).float()

    @torch.inference_mode()
    def decode(
        self,
        latents: torch.Tensor,
        state: VibeVoiceCodecState | None = None,
    ) -> torch.Tensor:
        """Decode `[B, T_lat, latent_dim]` -> `[B, T_lat * frame_samples]` in `self.dtype`."""
        if latents.ndim == 2:
            latents = latents.unsqueeze(0)
        x = latents.to(device=self.device, dtype=self.dtype).transpose(1, 2).contiguous()
        if int(x.shape[-1]) == 0:
            return torch.zeros((x.shape[0], 0), dtype=self.dtype, device=self.device)

        st_list = state.dec_states if state is not None else [None] * self.num_dec_states
        cursor = 0

        x, st_list[cursor] = _causal_conv1d(x, self.dec_stem_w, self.dec_stem_b, st_list[cursor], stride=1)
        cursor += 1

        for s_idx, blocks in enumerate(self.dec_stages):
            if s_idx > 0:
                u_idx = s_idx - 1
                x, st_list[cursor] = _causal_conv_transpose1d(
                    x,
                    self.dec_up_ws[u_idx],
                    self.dec_up_bs[u_idx],
                    st_list[cursor],
                    stride=self.dec_strides[u_idx],
                )
                cursor += 1
            for blk in blocks:
                x, st_list[cursor] = _vibe_block_forward(x, blk, st_list[cursor], norm_eps=self.norm_eps)
                cursor += 1

        x, st_list[cursor] = _causal_conv1d(x, self.dec_head_w, self.dec_head_b, st_list[cursor], stride=1)
        return x[:, 0, :].contiguous()

    @staticmethod
    def to_pcm16(audio: torch.Tensor) -> torch.Tensor:
        """Exact `_bf16_to_pcm16`: `(nan_to_num(audio.float(), 0.0).clamp(-1, 1) * 32767.0).round().to(int16)`."""
        clean = torch.nan_to_num(audio.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        return (clean * 32767.0).round().to(torch.int16)


__all__ = [
    "HARU_FRAME_RATE",
    "HARU_FRAME_SAMPLES",
    "HARU_SAMPLE_RATE",
    "VibeVoiceCodec",
    "VibeVoiceCodecSlotPool",
    "VibeVoiceCodecState",
]
