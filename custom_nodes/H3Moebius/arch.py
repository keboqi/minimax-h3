"""Minimal inference-only architecture for hustvl/Moebius (0.22B Lambda inpainting UNet).

Matches the exact module names and state_dict layout of:
  https://github.com/hustvl/Moebius (commit main, config/model_cfg/moebius.yaml)
  https://huggingface.co/hustvl/Moebius (ft_places2/diffusion_pytorch_model.bin)
  https://huggingface.co/hustvl/PixelHacker (vae/diffusion_pytorch_model.bin)

Licensed under HUSTVL License 1.0 (see LICENSE). No timm, einops, or
flash-linear-attention dependency is required for inference.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from diffusers.configuration_utils import register_to_config
from diffusers.models.activations import get_activation
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.embeddings import TimestepEmbedding
from diffusers.models.resnet import Downsample2D, Upsample2D
from diffusers.models.transformers.transformer_2d import Transformer2DModel
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel, UNet2DConditionOutput
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.utils.torch_utils import apply_freeu

MOEBIUS_MODEL_CONFIG: dict[str, Any] = {
    "sample_size": 64,
    "in_channels": 9,
    "out_channels": 4,
    "attention_head_dim": 8,
    "conv_in_kernel": 3,
    "conv_out_kernel": 3,
    "cross_attention_dim": 768,
    "encoder_hid_dim": 3072,
    "encoder_hid_dim_type": "text_proj",
    "projection_class_embeddings_input_dim": 2560,
    "use_lambda_cross_attn": True,
    "use_local_self_attn": True,
    "down_block_types": (
        "DWMixTFDownBlock2D",
        "DWMixTFDownBlock2D",
        "DWMixTFDownBlock2D",
    ),
    "mid_block_type": None,
    "up_block_types": (
        "DWMixTFUpBlock2D",
        "DWMixTFUpBlock2D",
        "DWMixTFUpBlock2D",
    ),
    "block_out_channels": (320, 640, 1280),
    "mix_mlp_ratio": 2.5,
    "num_embeddings": 20,
}

# Exact config from hustvl/PixelHacker vae/config.json
MOEBIUS_VAE_CONFIG: dict[str, Any] = {
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": [
        "DownEncoderBlock2D",
        "DownEncoderBlock2D",
        "DownEncoderBlock2D",
        "DownEncoderBlock2D",
    ],
    "force_upcast": False,
    "in_channels": 3,
    "latent_channels": 4,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 512,
    "scaling_factor": 0.13025,
    "shift_factor": None,
    "up_block_types": [
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
        "UpDecoderBlock2D",
    ],
    "use_post_quant_conv": True,
    "use_quant_conv": True,
}


class _BatchNormAct2d(nn.BatchNorm2d):
    """Drop-in for timm's BatchNormAct2d with identical state_dict keys."""

    def __init__(self, num_features: int, apply_act: bool = True, inplace: bool = True):
        super().__init__(num_features)
        self.act = nn.ReLU(inplace=inplace) if apply_act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(super().forward(x))


class DepthwiseSeparableConv(nn.Module):
    """Matches timm DepthwiseSeparableConv state_dict keys (conv_dw, bn1, conv_pw, bn2)."""

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        dw_kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        noskip: bool = False,
        pw_kernel_size: int = 1,
        pw_act: bool = False,
    ):
        super().__init__()
        self.has_skip = (stride == 1 and in_chs == out_chs) and not noskip
        self.has_pw_act = pw_act
        self.conv_s2d = None
        self.bn_s2d = None
        pad_dw = ((dw_kernel_size - 1) * dilation) // 2
        pad_pw = (pw_kernel_size - 1) // 2
        self.conv_dw = nn.Conv2d(
            in_chs,
            in_chs,
            kernel_size=dw_kernel_size,
            stride=stride,
            padding=pad_dw,
            dilation=dilation,
            groups=in_chs,
            bias=False,
        )
        self.bn1 = _BatchNormAct2d(in_chs, apply_act=True, inplace=True)
        self.aa = nn.Identity()
        self.se = nn.Identity()
        self.conv_pw = nn.Conv2d(in_chs, out_chs, kernel_size=pw_kernel_size, padding=pad_pw, bias=False)
        self.bn2 = _BatchNormAct2d(out_chs, apply_act=self.has_pw_act, inplace=True)
        self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = self.bn1(x)
        x = self.aa(x)
        x = self.se(x)
        x = self.conv_pw(x)
        x = self.bn2(x)
        if self.has_skip:
            x = self.drop_path(x) + shortcut
        return x


class ConvLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        padding: Optional[int] = None,
        use_bias: bool = False,
        act: Optional[str] = "relu",
    ):
        super().__init__()
        if padding is None:
            padding = (kernel_size // 2) * dilation
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=padding,
            dilation=(dilation, dilation),
            groups=groups,
            bias=use_bias,
        )
        self.norm = None
        if act == "silu":
            self.act = nn.SiLU(inplace=True)
        elif act == "relu":
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.act is not None:
            x = self.act(x)
        return x


class GLUMBConv(nn.Module):
    """Mix-FFN from Sana / Moebius."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_feature: Optional[int] = None,
        kernel_size: int = 3,
        stride: int = 1,
        use_bias: Tuple[bool, bool, bool] = (True, True, False),
        act: Tuple[Optional[str], Optional[str], Optional[str]] = ("silu", "silu", None),
        dilation: int = 1,
    ):
        super().__init__()
        out_feature = out_feature or in_features
        self.glu_act = nn.SiLU(inplace=False)
        self.inverted_conv = ConvLayer(in_features, hidden_features * 2, 1, use_bias=use_bias[0], act=act[0])
        self.depth_conv = ConvLayer(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size,
            stride=stride,
            groups=hidden_features * 2,
            use_bias=use_bias[1],
            act=None,
            dilation=dilation,
        )
        self.point_conv = ConvLayer(hidden_features, out_feature, 1, use_bias=use_bias[2], act=act[2])

    def forward(self, x: torch.Tensor, HW=None) -> torch.Tensor:
        b, n, c = x.shape
        if HW is None:
            h = w = int(n ** 0.5)
        else:
            h, w = HW
        x = x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        x = self.inverted_conv(x)
        x = self.depth_conv(x)
        x, gate = torch.chunk(x, 2, dim=1)
        x = x * self.glu_act(gate)
        x = self.point_conv(x)
        return x.reshape(b, c, n).permute(0, 2, 1).contiguous()


class MultiQuerySelfLambda(nn.Module):
    def __init__(self, dim: int, *, dim_k: int = 16, n: Optional[int] = None, r: Optional[int] = None,
                 heads: int = 4, dim_out: Optional[int] = None, dim_u: int = 1):
        super().__init__()
        dim_out = dim if dim_out is None else dim_out
        self.u = dim_u
        self.heads = heads
        assert dim_out % heads == 0
        dim_v = dim_out // heads

        self.to_q = nn.Conv2d(dim, dim_k * heads, 1, bias=False)
        self.to_k = nn.Conv2d(dim, dim_k * dim_u, 1, bias=False)
        self.to_v = nn.Conv2d(dim, dim_v * dim_u, 1, bias=False)
        self.norm_q = nn.BatchNorm2d(dim_k * heads)
        self.norm_v = nn.BatchNorm2d(dim_v * dim_u)

        self.local_contexts = r is not None
        if self.local_contexts:
            assert r % 2 == 1
            self.pos_conv = nn.Conv3d(dim_u, dim_k, (1, r, r), padding=(0, r // 2, r // 2))
        else:
            assert n is not None
            rel_lengths = 2 * n - 1
            self.rel_pos_emb = nn.Parameter(torch.randn(rel_lengths, rel_lengths, dim_k, dim_u))
            pos = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")).reshape(2, -1).T
            rel_pos = pos[None, :] - pos[:, None] + (n - 1)
            self.register_buffer("rel_pos", rel_pos, persistent=False)

    def forward(self, x: torch.Tensor, encoder_hidden_states=None, attention_mask=None, **_kwargs) -> torch.Tensor:
        b, hw, c = x.shape
        hh = ww = int(hw ** 0.5)
        u, h = self.u, self.heads
        x2d = x.reshape(b, hh, ww, c).permute(0, 3, 1, 2).contiguous()

        Q = self.norm_q(self.to_q(x2d))
        k = self.to_k(x2d)
        V = self.norm_v(self.to_v(x2d))

        Q = Q.reshape(b, h, -1, hw).contiguous()
        k = k.reshape(b, u, -1, hw).softmax(dim=-1).contiguous()
        V = V.reshape(b, u, -1, hw).contiguous()

        lam_c = torch.einsum("b u k m, b u v m -> b k v", k, V).contiguous()
        Yc = torch.einsum("b h k n, b k v -> b h v n", Q, lam_c).contiguous()

        if self.local_contexts:
            V3 = V.reshape(b, u, -1, hh, ww).contiguous()
            lam_p = self.pos_conv(V3)
            Yp = torch.einsum("b h k n, b k v n -> b h v n", Q, lam_p.flatten(3)).contiguous()
        else:
            ri, rj = self.rel_pos.unbind(dim=-1)
            rel_emb = self.rel_pos_emb[ri, rj]
            lam_p = torch.einsum("n m k u, b u v m -> b n k v", rel_emb, V).contiguous()
            Yp = torch.einsum("b h k n, b n k v -> b h v n", Q, lam_p).contiguous()

        Y = Yc + Yp
        return Y.reshape(b, -1, hw).permute(0, 2, 1).contiguous()


class MultiQueryCrossLambda(nn.Module):
    def __init__(self, dim: int, *, dim_k: int = 16, dim_cross: Optional[int] = None,
                 n: Optional[int] = None, m: Optional[int] = None, r: Optional[int] = None,
                 heads: int = 4, dim_out: Optional[int] = None, dim_u: int = 1):
        super().__init__()
        dim_out = dim if dim_out is None else dim_out
        self.u = dim_u
        self.heads = heads
        assert dim_out % heads == 0
        dim_v = dim_out // heads
        if dim_cross is None:
            dim_cross = dim

        self.to_q = nn.Conv2d(dim, dim_k * heads, 1, bias=False)
        self.to_k = nn.Linear(dim_cross, dim_k * dim_u, bias=False)
        self.to_v = nn.Linear(dim_cross, dim_v * dim_u, bias=False)
        self.norm_q = nn.BatchNorm2d(dim_k * heads)
        self.norm_v = nn.BatchNorm1d(dim_v * dim_u)

        self.local_contexts = r is not None
        if self.local_contexts:
            assert r % 2 == 1
            self.pos_conv = nn.Conv2d(dim_u, dim_k, (1, r), padding=(0, r // 2))
        else:
            assert n is not None and m is not None
            self.rel_pos_emb = nn.Parameter(torch.randn(n * n, m, dim_k, dim_u))
            rel_pos = torch.stack(torch.meshgrid(torch.arange(n * n), torch.arange(m), indexing="ij"), dim=-1)
            self.register_buffer("rel_pos", rel_pos, persistent=False)

    def forward(self, x: torch.Tensor, encoder_hidden_states: torch.Tensor, attention_mask=None, **_kwargs) -> torch.Tensor:
        b, hw, c = x.shape
        hh = ww = int(hw ** 0.5)
        u, h = self.u, self.heads
        x2d = x.reshape(b, hh, ww, c).permute(0, 3, 1, 2).contiguous()

        Q = self.norm_q(self.to_q(x2d))
        k = self.to_k(encoder_hidden_states).permute(0, 2, 1).contiguous()
        v = self.to_v(encoder_hidden_states).permute(0, 2, 1).contiguous()
        V = self.norm_v(v)

        Q = Q.reshape(b, h, -1, hw).contiguous()
        k = k.reshape(b, u, -1, k.shape[-1]).softmax(dim=-1).contiguous()
        V = V.reshape(b, u, -1, V.shape[-1]).contiguous()

        lam_c = torch.einsum("b u k l, b u v l -> b k v", k, V).contiguous()
        Yc = torch.einsum("b h k n, b k v -> b h v n", Q, lam_c).contiguous()

        if self.local_contexts:
            V2 = V.reshape(b, u, -1, hh, ww).contiguous()
            lam_p = self.pos_conv(V2)
            Yp = torch.einsum("b h k n, b k v n -> b h v n", Q, lam_p.flatten(3)).contiguous()
        else:
            ri, rj = self.rel_pos.unbind(dim=-1)
            rel_emb = self.rel_pos_emb[ri, rj]
            lam_p = torch.einsum("n m k u, b u v m -> b n k v", rel_emb, V).contiguous()
            Yp = torch.einsum("b h k n, b n k v -> b h v n", Q, lam_p).contiguous()

        Y = Yc + Yp
        return Y.reshape(b, -1, hw).permute(0, 2, 1).contiguous()


class DWResnetBlock2D(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: Optional[int] = None,
        dropout: float = 0.0,
        temb_channels: int = 512,
        groups: int = 32,
        groups_out: Optional[int] = None,
        eps: float = 1e-6,
        non_linearity: str = "swish",
        skip_time_act: bool = False,
        time_embedding_norm: str = "default",
        output_scale_factor: float = 1.0,
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        groups_out = groups if groups_out is None else groups_out
        self.output_scale_factor = output_scale_factor
        self.skip_time_act = skip_time_act
        self.time_embedding_norm = time_embedding_norm
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True)
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, dw_kernel_size=3, stride=1)
        self.time_emb_proj = nn.Linear(temb_channels, out_channels) if temb_channels is not None else None
        self.norm2 = nn.GroupNorm(num_groups=groups_out, num_channels=out_channels, eps=eps, affine=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels, dw_kernel_size=3, stride=1)
        self.nonlinearity = get_activation(non_linearity)
        self.conv_shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
            if in_channels != out_channels
            else None
        )

    def forward(self, input_tensor: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.nonlinearity(self.norm1(input_tensor)))
        if self.time_emb_proj is not None and temb is not None:
            t = temb if self.skip_time_act else self.nonlinearity(temb)
            h = h + self.time_emb_proj(t)[:, :, None, None]
        h = self.conv2(self.dropout(self.nonlinearity(self.norm2(h))))
        if self.conv_shortcut is not None:
            input_tensor = self.conv_shortcut(input_tensor.contiguous())
        return (input_tensor + h) / self.output_scale_factor


class MixTransformerBlock(BasicTransformerBlock):
    def __init__(self, mlp_ratio: float, dim: int, num_attention_heads: int, attention_head_dim: int, **kwargs):
        super().__init__(dim, num_attention_heads, attention_head_dim, **kwargs)
        self.ff = GLUMBConv(in_features=dim, hidden_features=int(dim * mlp_ratio), out_feature=dim)


class MixTransformer2DModel(Transformer2DModel):
    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 16,
        attention_head_dim: int = 88,
        in_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
        norm_num_groups: int = 32,
        cross_attention_dim: Optional[int] = None,
        attention_bias: bool = False,
        sample_size: Optional[int] = None,
        num_vector_embeds: Optional[int] = None,
        patch_size: Optional[int] = None,
        activation_fn: str = "geglu",
        num_embeds_ada_norm: Optional[int] = None,
        use_linear_projection: bool = False,
        only_cross_attention: bool = False,
        double_self_attention: bool = False,
        upcast_attention: bool = False,
        norm_type: str = "layer_norm",
        norm_elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        attention_type: str = "default",
        caption_channels: Optional[int] = None,
        interpolation_scale: Optional[float] = None,
        use_additional_conditions: Optional[bool] = None,
        mlp_ratio: float = 2.5,
    ):
        super(Transformer2DModel, self).__init__()
        self.use_linear_projection = use_linear_projection
        self.interpolation_scale = interpolation_scale
        self.caption_channels = caption_channels
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.inner_dim = num_attention_heads * attention_head_dim
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.gradient_checkpointing = False
        self.use_additional_conditions = False
        self.is_input_continuous = True

        self.norm = nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)
        self.proj_in = (
            nn.Linear(in_channels, self.inner_dim)
            if use_linear_projection
            else nn.Conv2d(in_channels, self.inner_dim, kernel_size=1, stride=1, padding=0)
        )
        self.transformer_blocks = nn.ModuleList([
            MixTransformerBlock(
                mlp_ratio,
                self.inner_dim,
                num_attention_heads,
                attention_head_dim,
                dropout=dropout,
                cross_attention_dim=cross_attention_dim,
                activation_fn=activation_fn,
                num_embeds_ada_norm=num_embeds_ada_norm,
                attention_bias=attention_bias,
                only_cross_attention=only_cross_attention,
                double_self_attention=double_self_attention,
                upcast_attention=upcast_attention,
                norm_type=norm_type,
                norm_elementwise_affine=norm_elementwise_affine,
                norm_eps=norm_eps,
                attention_type=attention_type,
            )
            for _ in range(num_layers)
        ])
        self.proj_out = (
            nn.Linear(self.inner_dim, self.out_channels)
            if use_linear_projection
            else nn.Conv2d(self.inner_dim, self.out_channels, kernel_size=1, stride=1, padding=0)
        )


class DWMixTFDownBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        dropout: float = 0.0,
        num_layers: int = 2,
        transformer_layers_per_block: Union[int, Tuple[int]] = 1,
        resnet_eps: float = 1e-5,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "silu",
        resnet_groups: int = 32,
        num_attention_heads: int = 8,
        cross_attention_dim: int = 768,
        output_scale_factor: float = 1.0,
        downsample_padding: int = 1,
        add_downsample: bool = True,
        use_linear_projection: bool = False,
        only_cross_attention: bool = False,
        upcast_attention: bool = False,
        attention_type: str = "default",
        mlp_ratio: float = 2.5,
    ):
        super().__init__()
        self.has_cross_attention = True
        self.num_attention_heads = num_attention_heads
        if isinstance(transformer_layers_per_block, int):
            transformer_layers_per_block = [transformer_layers_per_block] * num_layers
        resnets, attentions = [], []
        for i in range(num_layers):
            res_in = in_channels if i == 0 else out_channels
            resnets.append(DWResnetBlock2D(
                in_channels=res_in, out_channels=out_channels, temb_channels=temb_channels,
                eps=resnet_eps, groups=resnet_groups, dropout=dropout,
                time_embedding_norm=resnet_time_scale_shift, non_linearity=resnet_act_fn,
                output_scale_factor=output_scale_factor,
            ))
            attentions.append(MixTransformer2DModel(
                num_attention_heads, out_channels // num_attention_heads,
                in_channels=out_channels, num_layers=transformer_layers_per_block[i],
                cross_attention_dim=cross_attention_dim, norm_num_groups=resnet_groups,
                use_linear_projection=use_linear_projection, only_cross_attention=only_cross_attention,
                upcast_attention=upcast_attention, attention_type=attention_type, mlp_ratio=mlp_ratio,
            ))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        self.downsamplers = (
            nn.ModuleList([Downsample2D(out_channels, use_conv=True, out_channels=out_channels,
                                        padding=downsample_padding, name="op")])
            if add_downsample
            else None
        )

    def forward(self, hidden_states, temb=None, encoder_hidden_states=None, attention_mask=None,
                cross_attention_kwargs=None, encoder_attention_mask=None):
        output_states = ()
        for resnet, attn in zip(self.resnets, self.attentions):
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attn(
                hidden_states, encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs, attention_mask=attention_mask,
                encoder_attention_mask=encoder_attention_mask, return_dict=False,
            )[0]
            output_states = output_states + (hidden_states,)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
            output_states = output_states + (hidden_states,)
        return hidden_states, output_states


class DWMixTFUpBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prev_output_channel: int,
        temb_channels: int,
        resolution_idx: Optional[int] = None,
        dropout: float = 0.0,
        num_layers: int = 3,
        transformer_layers_per_block: Union[int, Tuple[int]] = 1,
        resnet_eps: float = 1e-5,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "silu",
        resnet_groups: int = 32,
        num_attention_heads: int = 8,
        cross_attention_dim: int = 768,
        output_scale_factor: float = 1.0,
        add_upsample: bool = True,
        use_linear_projection: bool = False,
        only_cross_attention: bool = False,
        upcast_attention: bool = False,
        attention_type: str = "default",
        mlp_ratio: float = 2.5,
    ):
        super().__init__()
        self.has_cross_attention = True
        self.num_attention_heads = num_attention_heads
        self.resolution_idx = resolution_idx
        if isinstance(transformer_layers_per_block, int):
            transformer_layers_per_block = [transformer_layers_per_block] * num_layers
        resnets, attentions = [], []
        for i in range(num_layers):
            res_skip = in_channels if (i == num_layers - 1) else out_channels
            res_in = prev_output_channel if i == 0 else out_channels
            resnets.append(DWResnetBlock2D(
                in_channels=res_in + res_skip, out_channels=out_channels, temb_channels=temb_channels,
                eps=resnet_eps, groups=resnet_groups, dropout=dropout,
                time_embedding_norm=resnet_time_scale_shift, non_linearity=resnet_act_fn,
                output_scale_factor=output_scale_factor,
            ))
            attentions.append(MixTransformer2DModel(
                num_attention_heads, out_channels // num_attention_heads,
                in_channels=out_channels, num_layers=transformer_layers_per_block[i],
                cross_attention_dim=cross_attention_dim, norm_num_groups=resnet_groups,
                use_linear_projection=use_linear_projection, only_cross_attention=only_cross_attention,
                upcast_attention=upcast_attention, attention_type=attention_type, mlp_ratio=mlp_ratio,
            ))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = (
            nn.ModuleList([Upsample2D(out_channels, use_conv=True, out_channels=out_channels)])
            if add_upsample
            else None
        )

    def forward(self, hidden_states, res_hidden_states_tuple, temb=None, encoder_hidden_states=None,
                cross_attention_kwargs=None, upsample_size=None, attention_mask=None,
                encoder_attention_mask=None):
        is_freeu = all(getattr(self, k, None) for k in ("s1", "s2", "b1", "b2"))
        for resnet, attn in zip(self.resnets, self.attentions):
            res = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]
            if is_freeu:
                hidden_states, res = apply_freeu(self.resolution_idx, hidden_states, res,
                                                 s1=self.s1, s2=self.s2, b1=self.b1, b2=self.b2)
            hidden_states = torch.cat([hidden_states, res], dim=1)
            hidden_states = resnet(hidden_states, temb)
            hidden_states = attn(
                hidden_states, encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs, attention_mask=attention_mask,
                encoder_attention_mask=encoder_attention_mask, return_dict=False,
            )[0]
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states, upsample_size)
        return hidden_states


@dataclass
class CustomOutput(UNet2DConditionOutput):
    sample: torch.Tensor = None
    block_outputs: Optional[List[torch.Tensor]] = None


class MoebiusUNet(UNet2DConditionModel):
    """Exact structural match for UNet2DLambdaDWConvMixFFNConditionModel_prune_down_mid_up_block_8x8."""

    @register_to_config
    def __init__(
        self,
        sample_size: int = 64,
        in_channels: int = 9,
        out_channels: int = 4,
        center_input_sample: bool = False,
        flip_sin_to_cos: bool = True,
        freq_shift: int = 0,
        down_block_types: Tuple[str, ...] = ("DWMixTFDownBlock2D", "DWMixTFDownBlock2D", "DWMixTFDownBlock2D"),
        mid_block_type: Optional[str] = None,
        up_block_types: Tuple[str, ...] = ("DWMixTFUpBlock2D", "DWMixTFUpBlock2D", "DWMixTFUpBlock2D"),
        only_cross_attention: Union[bool, Tuple[bool, ...]] = False,
        block_out_channels: Tuple[int, ...] = (320, 640, 1280),
        layers_per_block: Union[int, Tuple[int, ...]] = 2,
        downsample_padding: int = 1,
        mid_block_scale_factor: float = 1,
        dropout: float = 0.0,
        act_fn: str = "silu",
        norm_num_groups: int = 32,
        norm_eps: float = 1e-5,
        cross_attention_dim: Union[int, Tuple[int, ...]] = 768,
        transformer_layers_per_block: Union[int, Tuple[int, ...]] = 1,
        reverse_transformer_layers_per_block: Optional[Tuple[int, ...]] = None,
        encoder_hid_dim: Optional[int] = 3072,
        encoder_hid_dim_type: Optional[str] = "text_proj",
        attention_head_dim: Union[int, Tuple[int, ...]] = 8,
        num_attention_heads: Optional[Union[int, Tuple[int, ...]]] = None,
        dual_cross_attention: bool = False,
        use_linear_projection: bool = False,
        class_embed_type: Optional[str] = None,
        addition_embed_type: Optional[str] = None,
        addition_time_embed_dim: Optional[int] = None,
        num_class_embeds: Optional[int] = None,
        upcast_attention: bool = False,
        resnet_time_scale_shift: str = "default",
        resnet_skip_time_act: bool = False,
        resnet_out_scale_factor: float = 1.0,
        time_embedding_type: str = "positional",
        time_embedding_dim: Optional[int] = None,
        time_embedding_act_fn: Optional[str] = None,
        timestep_post_act: Optional[str] = None,
        time_cond_proj_dim: Optional[int] = None,
        conv_in_kernel: int = 3,
        conv_out_kernel: int = 3,
        projection_class_embeddings_input_dim: Optional[int] = 2560,
        attention_type: str = "default",
        class_embeddings_concat: bool = False,
        mid_block_only_cross_attention: Optional[bool] = None,
        cross_attention_norm: Optional[str] = None,
        addition_embed_type_num_heads: int = 64,
        use_lambda_cross_attn: bool = True,
        use_local_self_attn: bool = True,
        num_embeddings: int = 20,
        mix_mlp_ratio: float = 2.5,
    ):
        super(UNet2DConditionModel, self).__init__()
        self.sample_size = sample_size
        heads = num_attention_heads or attention_head_dim

        self.conv_in = DepthwiseSeparableConv(in_channels, block_out_channels[0], dw_kernel_size=conv_in_kernel)
        time_embed_dim, timestep_input_dim = self._set_time_proj(
            time_embedding_type,
            block_out_channels=block_out_channels,
            flip_sin_to_cos=flip_sin_to_cos,
            freq_shift=freq_shift,
            time_embedding_dim=time_embedding_dim,
        )
        self.time_embedding = TimestepEmbedding(
            timestep_input_dim, time_embed_dim, act_fn=act_fn,
            post_act_fn=timestep_post_act, cond_proj_dim=time_cond_proj_dim,
        )
        self._set_encoder_hid_proj(encoder_hid_dim_type, cross_attention_dim=cross_attention_dim,
                                   encoder_hid_dim=encoder_hid_dim)
        self._set_class_embedding(class_embed_type, act_fn=act_fn, num_class_embeds=num_class_embeds,
                                  projection_class_embeddings_input_dim=projection_class_embeddings_input_dim,
                                  time_embed_dim=time_embed_dim, timestep_input_dim=timestep_input_dim)
        self._set_add_embedding(addition_embed_type, addition_embed_type_num_heads=addition_embed_type_num_heads,
                                addition_time_embed_dim=addition_time_embed_dim,
                                cross_attention_dim=cross_attention_dim, encoder_hid_dim=encoder_hid_dim,
                                flip_sin_to_cos=flip_sin_to_cos, freq_shift=freq_shift,
                                projection_class_embeddings_input_dim=projection_class_embeddings_input_dim,
                                time_embed_dim=time_embed_dim)
        self.time_embed_act = get_activation(time_embedding_act_fn) if time_embedding_act_fn is not None else None

        if isinstance(only_cross_attention, bool):
            only_cross_attention = [only_cross_attention] * len(down_block_types)
        if isinstance(heads, int):
            heads = (heads,) * len(down_block_types)
        if isinstance(cross_attention_dim, int):
            cross_attention_dim = (cross_attention_dim,) * len(down_block_types)
        if isinstance(layers_per_block, int):
            layers_per_block = [layers_per_block] * len(down_block_types)
        if isinstance(transformer_layers_per_block, int):
            transformer_layers_per_block = [transformer_layers_per_block] * len(down_block_types)

        blocks_time_embed_dim = time_embed_dim * 2 if class_embeddings_concat else time_embed_dim
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        output_channel = block_out_channels[0]
        for i, _btype in enumerate(down_block_types):
            input_channel = output_channel
            output_channel = block_out_channels[i]
            is_final = i == len(block_out_channels) - 1
            self.down_blocks.append(DWMixTFDownBlock2D(
                num_layers=layers_per_block[i],
                transformer_layers_per_block=transformer_layers_per_block[i],
                in_channels=input_channel, out_channels=output_channel,
                temb_channels=blocks_time_embed_dim, add_downsample=not is_final,
                resnet_eps=norm_eps, resnet_act_fn=act_fn, resnet_groups=norm_num_groups,
                cross_attention_dim=cross_attention_dim[i], num_attention_heads=heads[i],
                downsample_padding=downsample_padding, use_linear_projection=use_linear_projection,
                only_cross_attention=only_cross_attention[i], upcast_attention=upcast_attention,
                resnet_time_scale_shift=resnet_time_scale_shift, attention_type=attention_type,
                dropout=dropout, mlp_ratio=mix_mlp_ratio,
            ))

        self.mid_block = None
        self.num_upsamplers = 0

        rev_channels = list(reversed(block_out_channels))
        rev_heads = list(reversed(heads))
        rev_layers = list(reversed(layers_per_block))
        rev_cross = list(reversed(cross_attention_dim))
        rev_tf = (list(reversed(transformer_layers_per_block))
                  if reverse_transformer_layers_per_block is None
                  else list(reverse_transformer_layers_per_block))
        rev_only_cross = list(reversed(only_cross_attention))

        output_channel = rev_channels[0]
        for i, _btype in enumerate(up_block_types):
            is_final = i == len(block_out_channels) - 1
            prev_output_channel = output_channel
            output_channel = rev_channels[i]
            input_channel = rev_channels[min(i + 1, len(block_out_channels) - 1)]
            add_upsample = not is_final
            if add_upsample:
                self.num_upsamplers += 1
            self.up_blocks.append(DWMixTFUpBlock2D(
                num_layers=rev_layers[i] + 1,
                transformer_layers_per_block=rev_tf[i],
                in_channels=input_channel, out_channels=output_channel,
                prev_output_channel=prev_output_channel, temb_channels=blocks_time_embed_dim,
                add_upsample=add_upsample, resnet_eps=norm_eps, resnet_act_fn=act_fn,
                resolution_idx=i, resnet_groups=norm_num_groups,
                cross_attention_dim=rev_cross[i], num_attention_heads=rev_heads[i],
                use_linear_projection=use_linear_projection, only_cross_attention=rev_only_cross[i],
                upcast_attention=upcast_attention, resnet_time_scale_shift=resnet_time_scale_shift,
                attention_type=attention_type, dropout=dropout, mlp_ratio=mix_mlp_ratio,
            ))

        self.conv_norm_out = nn.GroupNorm(num_channels=block_out_channels[0], num_groups=norm_num_groups, eps=norm_eps)
        self.conv_act = get_activation(act_fn)
        self.conv_out = DepthwiseSeparableConv(block_out_channels[0], out_channels, dw_kernel_size=conv_out_kernel)

        cur_hw = self.sample_size
        for i, block in enumerate(self.down_blocks):
            for tfmodel in block.attentions:
                self._inject_lambda(tfmodel, use_lambda_cross_attn, use_local_self_attn, cur_hw, num_embeddings)
            if i != len(block_out_channels) - 1:
                cur_hw //= 2
        for i, block in enumerate(self.up_blocks):
            for tfmodel in block.attentions:
                self._inject_lambda(tfmodel, use_lambda_cross_attn, use_local_self_attn, cur_hw, num_embeddings)
            if i != len(block_out_channels) - 1:
                cur_hw *= 2

    @staticmethod
    def _inject_lambda(tf2dmodel, use_lambda_cross_attn: bool, use_local_self_attn: bool,
                       sample_size: int, num_embeddings: int) -> None:
        cfg = tf2dmodel.config
        base = dict(
            dim_k=cfg.attention_head_dim,
            n=sample_size,
            dim=cfg.in_channels,
            heads=cfg.num_attention_heads,
            dim_out=cfg.out_channels,
            dim_u=1,
        )
        for tfblock in tf2dmodel.transformer_blocks:
            sa_cfg = deepcopy(base)
            if use_local_self_attn:
                sa_cfg["r"] = 15
            tfblock.attn1 = MultiQuerySelfLambda(**sa_cfg)
            if use_lambda_cross_attn:
                ca_cfg = deepcopy(base)
                ca_cfg["m"] = num_embeddings // 2
                ca_cfg["dim_cross"] = cfg.cross_attention_dim
                tfblock.attn2 = MultiQueryCrossLambda(**ca_cfg)

    def forward(self, sample: torch.Tensor, timestep: Union[torch.Tensor, float, int],
                encoder_hidden_states: torch.Tensor, return_dict: bool = True):
        t_emb = self.get_time_embed(sample=sample, timestep=timestep)
        emb = self.time_embedding(t_emb, None)
        if self.time_embed_act is not None:
            emb = self.time_embed_act(emb)
        encoder_hidden_states = self.process_encoder_hidden_states(
            encoder_hidden_states=encoder_hidden_states, added_cond_kwargs=None
        )
        sample = self.conv_in(sample)
        down_res = (sample,)
        for block in self.down_blocks:
            sample, res = block(hidden_states=sample, temb=emb, encoder_hidden_states=encoder_hidden_states)
            down_res += res
        for block in self.up_blocks:
            res = down_res[-len(block.resnets):]
            down_res = down_res[:-len(block.resnets)]
            sample = block(hidden_states=sample, temb=emb, res_hidden_states_tuple=res,
                           encoder_hidden_states=encoder_hidden_states)
        if self.conv_norm_out is not None:
            sample = self.conv_act(self.conv_norm_out(sample))
        sample = self.conv_out(sample)
        if not return_dict:
            return (sample,)
        return CustomOutput(sample=sample)


class RemovalModel(nn.Module):
    def __init__(self, diff_model: MoebiusUNet, num_embeddings: int = 20, embedding_dim: int = 3072):
        super().__init__()
        self.embedding_layer = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        self.diff_model = diff_model
        self.num_embeddings = num_embeddings

    def forward(self, noisy_latents: torch.Tensor, timesteps: torch.Tensor, input_ids: torch.Tensor):
        encoder_hidden_states = self.embedding_layer(input_ids)
        return self.diff_model(noisy_latents, timestep=timesteps, encoder_hidden_states=encoder_hidden_states)


def build_moebius_model() -> RemovalModel:
    cfg = dict(MOEBIUS_MODEL_CONFIG)
    num_embeddings = int(cfg["num_embeddings"])
    unet = MoebiusUNet(**cfg)
    return RemovalModel(unet, num_embeddings=num_embeddings, embedding_dim=int(unet.config.encoder_hid_dim))


def build_moebius_vae() -> AutoencoderKL:
    return AutoencoderKL.from_config(MOEBIUS_VAE_CONFIG)


def build_moebius_scheduler() -> DDIMScheduler:
    return DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        num_train_timesteps=1000,
        clip_sample=False,
    )
