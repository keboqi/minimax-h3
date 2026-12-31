"""Pinned external source catalog shared by local and Modal provisioning."""

COMFY_REPO = "https://github.com/Comfy-Org/ComfyUI.git"
QWEN35_H3_REPO = "https://github.com/alisson-anjos/ComfyUI-Qwen3.5-H3.git"
QWEN35_H3_REF = "de9835a31a0c200b6149bb84e84d2df015c2b622"
CONTROLNET_AUX_REF = "31f5a0558a8453ba1305d5fc10b4f75ed8f82b7c"
CONTROLNET_AUX_REPO = "https://github.com/Fannovel16/comfyui_controlnet_aux.git"
KJNODES_REF = "01cec8f4519e35fdbd4f3e40c8e72bcf3fe692db"
KJNODES_REPO = "https://github.com/kijai/ComfyUI-KJNodes.git"
LARRY_TURBO_REF = (
    "4274783a23afcfdbea3b4876cb79effd6c510785"  # v1.2.3+ audio/reference fixes
)
LARRY_TURBO_REPO = "https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo.git"
LTXVIDEO_REF = "ced6bad92b82f90028e1e1fd5a37527302550fc5"  # HDR via core color/video nodes
LTXVIDEO_REPO = "https://github.com/Lightricks/ComfyUI-LTXVideo.git"
SAGE_WHEEL_NAME = "sageattention-2.2.0-cp312-cp312-linux_x86_64.whl"
SAGE_WHEEL_URL = "https://huggingface.co/JahJedi/sageattention-flashattn-blackwell-cu130-torch211-cp312/resolve/main/sageattention-2.2.0-cp312-cp312-linux_x86_64.whl"
SLA_REF = "6f143cb7b87cb3e93f4c6006134272cdbbdd5c4a"  # v1.7.4: Spark-Attn, streaming QKV & ref protection
SLA_REPO = "https://github.com/PlagueKind/ComfyUI-PlagueKind-Nodes.git"
VEDA_REF = "67e4eb5541b648555563144401ebaba832bd73ec"  # v0.3.1
VEDA_REPO = "https://github.com/veda-sparse/Veda-on-ComfyUI.git"
SOL_REF = "930a4d6e432ff8b8ed5e30ff2f72519b92d69bdf"
# The original Saganaki22 repository became unavailable. This public fork retains
# the exact reviewed v0.6.2 commit, so the node code and graph contract stay fixed.
SOL_REPO = "https://github.com/wildparky/ComfyUI-sol-attn.git"
CRISPVAE_REF = "d5081eaeb163af01731e9fee29011d79420e901a"  # v0.3.0: native comfy_kitchen INT8 ConvRot-256 + CoreModelPatcher
CRISPVAE_REPO = "https://github.com/dheeai/ComfyUI-H3-CrispVAE.git"
FACE_REFINE_REF = "9b4a7c13493272b2341d57d28739686a11f891e8"  # v1.1.3
FACE_REFINE_REPO = "https://github.com/Carasibana/ComfyUI-H3-FaceRefine.git"
SPECTRUM_REF = "578143d2021bc9b344a4f858d2a2121c824721b6"  # v0.2.31: INT8 no-dequant, history-device forecast, ER-SDE fix
SPECTRUM_REPO = "https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3.git"
H3_ACCELERATOR_REF = "9ced63c0434fd7acb5f5c2f359185148824c9907"  # Residual Forecast + mixed-precision Ref-KV cache
H3_ACCELERATOR_REPO = "https://github.com/skolastick/ComfyUI-MiniMaxH3-Accelerator.git"
SPECTRUM_QWEN_REF = "ddb5470f3a885fd912e2b01aa8e20f9768148e42"
SPECTRUM_QWEN_REPO = "https://github.com/xmarre/ComfyUI-Spectrum-Qwen-Proper.git"
SPECTRUM_MOSS_REF = "1e5eb359160b50be02ff95d1a93f22af2947888c"  # required sampler warning input
SPECTRUM_MOSS_REPO = "https://github.com/Rkkss/ComfyUI-Spectrum-MOSS.git"
VIDEO_DEPTH_REF = "a0db08e63d1ea571601c45cde4aaee0acdd0544d"
VIDEO_DEPTH_REPO = "https://github.com/yuvraj108c/ComfyUI-Video-Depth-Anything.git"
DEPTH_PRO2_REF = "aa389cbb0b74341664ed663a0966c859905cd6c0"
DEPTH_PRO2_REPO = "https://github.com/apple-aiml-research/ml-depth-pro-2.git"
MOGE_REF = "085eb036a49278290eb3d00e8d0d7b53b0fce8dc"
MOGE_REPO = "https://github.com/microsoft/MoGe.git"
UTILS3D_MOGE_REF = "62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
UTILS3D_MOGE_REPO = "https://github.com/EasternJournalist/utils3d-moge.git"
FLEX_GEMM_REF = "b2fadb29d41846c7981ade6801ffc689fae119cf"
FLEX_GEMM_REPO = "https://github.com/JeffreyXiang/FlexGEMM.git"
KANDINSKY3D_REF = "9e93523d15308afc4dfe6a247b8640a82958b531"
KANDINSKY3D_REPO = "https://github.com/ai-forever/Kandinsky3D.git"
# CodecOPSD (research/non-commercial code license): standalone ComfyUI pack lives under comfyui/.
CODECOPSD_REF = "2def493ed155260ed3340e5be4b9b963b2ea5efc"  # feat: v1.5 weight updates (all-rows LoRA + auto scope)
CODECOPSD_REPO = "https://github.com/Kiteretsu77/CodecOPSD.git"
