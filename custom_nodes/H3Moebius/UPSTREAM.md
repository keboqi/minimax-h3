# Upstream Attribution — H3Moebius

- **Model & architecture**: [Moebius](https://github.com/hustvl/Moebius) by HUST Vision Lab (ECCV 2026)
  - Weights: `ft_places2/diffusion_pytorch_model.bin` from [hustvl/Moebius](https://huggingface.co/hustvl/Moebius) (`084ddbf609ca74d06ed3e2552341c52825415a5b`)
  - VAE: `vae/diffusion_pytorch_model.bin` from [hustvl/PixelHacker](https://huggingface.co/hustvl/PixelHacker) (`b4d6c8e8fcb428b617c8d31c4be35dcd3bfeefe8`)
- **License**: HUSTVL License 1.0 (see `LICENSE` in this directory).
- **Adaptations in `arch.py`**:
  - Minimal inference-only consolidation of `UNet2DLambdaDWConvMixFFNConditionModel_prune_down_mid_up_block_8x8`, `MultiQuerySelfLambda`, `MultiQueryCrossLambda`, `MixTransformer2DModel`, `DWMixTFDownBlock2D`, `DWMixTFUpBlock2D`, `DWResnetBlock2D`, `GLUMBConv`, and `RemovalModel`.
  - Removed unused training code, `timm`, `einops`, and `flash-linear-attention` dependencies while preserving exact `state_dict` keys for `strict=True` loading.
