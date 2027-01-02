"""Ideogram 4.6 Dev graphs on ComfyUI v0.48.0 native Ideogram 4.6 nodes."""

from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL, QWEN_EDIT_SIZE_MATCH
from h3_app.graph import Graph
from h3_models import (
    DEFAULT_IDEOGRAM46_MODEL,
    DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    IDEOGRAM46_MODEL_CHOICES,
    IDEOGRAM46_TEXT_ENCODER_CHOICES,
    MODEL_SPECS,
)

IDEOGRAM46_MODELS = tuple(IDEOGRAM46_MODEL_CHOICES)
IDEOGRAM46_TEXT_ENCODERS = tuple(IDEOGRAM46_TEXT_ENCODER_CHOICES)
IDEOGRAM46_MAX_REFERENCES = 10
IDEOGRAM46_MAX_PIXELS = 4096 * 4096
IDEOGRAM46_GRID = 32
IDEOGRAM46_EDIT_SIZES = (QWEN_EDIT_SIZE_MATCH, QWEN_EDIT_SIZE_MANUAL)

IDEOGRAM46_SCHEDULER_MU = 1.25
IDEOGRAM46_SCHEDULER_STD = 2.25
IDEOGRAM46_SCHEDULER_ALPHA = 0.25
IDEOGRAM46_EDMD_3STEP_SIGMAS = "0.9999, 0.9376, 0.5, 0.0"
IDEOGRAM46_MAGIC_PROMPT_MAX_LENGTH = 8192

# All presets lie on Ideogram 4.6's 32 px latent/snapback grid.
IDEOGRAM46_1M_RESOLUTION_PRESETS = (
    "1M · 1:1 · 1024×1024",
    "1M · 4:3 · 1152×864",
    "1M · 3:2 · 1248×832",
    "1M · 16:9 · 1344×768",
    "1M · 3:4 · 864×1152",
    "1M · 2:3 · 832×1248",
    "1M · 9:16 · 768×1344",
)
IDEOGRAM46_2M_RESOLUTION_PRESETS = (
    "2M · 1:1 · 1440×1440",
    "2M · 4:3 · 1664×1248",
    "2M · 3:2 · 1728×1152",
    "2M · 16:9 · 1920×1088",
    "2M · 3:4 · 1248×1664",
    "2M · 2:3 · 1152×1728",
    "2M · 9:16 · 1088×1920",
)
IDEOGRAM46_4M_RESOLUTION_PRESETS = (
    "4M · 1:1 · 2048×2048",
    "4M · 4:3 · 2304×1728",
    "4M · 3:2 · 2496×1664",
    "4M · 16:9 · 2720×1536",
    "4M · 3:4 · 1728×2304",
    "4M · 2:3 · 1664×2496",
    "4M · 9:16 · 1536×2720",
)


def validate_ideogram46_inputs(
    model_choice,
    text_encoder_choice,
    prompt,
    reference_images=(),
    steps=12,
    magic_prompt=True,
    snapback=True,
    turbo_2step=False,
    turbo_3step=False,
):
    if model_choice not in IDEOGRAM46_MODEL_CHOICES:
        raise ValueError("Choose a valid Ideogram 4.6 Dev model precision.")
    if text_encoder_choice not in IDEOGRAM46_TEXT_ENCODER_CHOICES:
        raise ValueError("Choose a valid Ideogram 4.6 Dev text encoder.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Write an image prompt or edit instruction.")
    if len(reference_images) > IDEOGRAM46_MAX_REFERENCES:
        raise ValueError(f"Ideogram 4.6 Dev supports up to {IDEOGRAM46_MAX_REFERENCES} reference images.")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 50:
        raise ValueError("Ideogram 4.6 Dev steps must be an integer between 1 and 50.")
    if not all(isinstance(flag, bool) for flag in (magic_prompt, snapback, turbo_2step, turbo_3step)):
        raise ValueError("Magic Prompt, Snapback, and Turbo options must be boolean flags.")
    if turbo_2step and turbo_3step:
        raise ValueError("Select only one Ideogram Turbo LoRA.")


def ideogram46_model_keys(
    model_choice=DEFAULT_IDEOGRAM46_MODEL,
    text_encoder_choice=DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    magic_prompt=True,
    turbo_2step=False,
    turbo_3step=False,
):
    return (
        IDEOGRAM46_MODEL_CHOICES[model_choice],
        IDEOGRAM46_TEXT_ENCODER_CHOICES[text_encoder_choice],
        "flux3_vae",
        *(("ideogram46_magic_prompt_lora",) if magic_prompt else ()),
        *(("ideogram46_dmd2_2step_lora",) if turbo_2step else ()),
        *(("ideogram46_edmd_3step_lora",) if turbo_3step else ()),
    )


def build_ideogram46_graph(
    *,
    prompt,
    model_choice=DEFAULT_IDEOGRAM46_MODEL,
    text_encoder_choice=DEFAULT_IDEOGRAM46_TEXT_ENCODER,
    reference_images=(),
    width=1440,
    height=1440,
    seed=0,
    steps=12,
    magic_prompt=True,
    snapback=True,
    turbo_2step=False,
    turbo_3step=False,
    output_stamp="0",
    output_nonce="ideogram46",
):
    validate_ideogram46_inputs(
        model_choice,
        text_encoder_choice,
        prompt,
        reference_images=reference_images,
        steps=steps,
        magic_prompt=magic_prompt,
        snapback=snapback,
        turbo_2step=turbo_2step,
        turbo_3step=turbo_3step,
    )
    unet, text_encoder, vae_key, *adapters = ideogram46_model_keys(
        model_choice,
        text_encoder_choice,
        magic_prompt=magic_prompt,
        turbo_2step=turbo_2step,
        turbo_3step=turbo_3step,
    )
    g = Graph()

    def add(kind, **inputs):
        return Graph.out(g.add(kind, **inputs))

    model = add("UNETLoader", unet_name=MODEL_SPECS[unet].local_name, weight_dtype="default")
    clip = add("CLIPLoader", clip_name=MODEL_SPECS[text_encoder].local_name, type="ideogram4", device="default")
    vae = add("VAELoader", vae_name=MODEL_SPECS[vae_key].local_name)
    raw_images = [add("LoadImage", image=path) for path in reference_images]

    caption = prompt
    if magic_prompt:
        lora = g.add(
            "LoraLoader",
            model=model,
            clip=clip,
            lora_name=MODEL_SPECS["ideogram46_magic_prompt_lora"].local_name,
            strength_model=0.0,
            strength_clip=1.0,
        )
        magic_clip = Graph.out(lora, 1)
        magic_kwargs = {
            "clip": magic_clip,
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "max_length": IDEOGRAM46_MAGIC_PROMPT_MAX_LENGTH,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.8,
        }
        # Ideogram46MagicPrompt Autogrow is 1-indexed (images.image1..50).
        magic_kwargs.update({f"images.image{index}": img for index, img in enumerate(raw_images, 1)})
        caption = add("Ideogram46MagicPrompt", **magic_kwargs)

    # Always encode the final caption with the base un-LoRA'd text encoder.
    positive = add("CLIPTextEncode", clip=clip, text=caption)
    latent = add("EmptyFlux2LatentImage", width=int(width), height=int(height), batch_size=1)

    if raw_images:
        resized = [
            add(
                "ResizeImageMaskNode",
                input=img,
                resize_type="stretch to multiple",
                **{"resize_type.multiple": IDEOGRAM46_GRID},
                scale_method="lanczos",
            )
            for img in raw_images
        ]
        # ReferenceMultiLatent Autogrow is 0-indexed (images.image0..).
        refs = g.add(
            "ReferenceMultiLatent",
            positive=positive,
            vae=vae,
            resolution="keep resolution",
            **{f"images.image{index}": img for index, img in enumerate(resized)},
        )
        positive = Graph.out(refs, 0)

    if turbo_2step or turbo_3step:
        model = add(
            "LoraLoaderModelOnly",
            model=model,
            lora_name=MODEL_SPECS[adapters[-1]].local_name,
            strength_model=1.0,
        )
    if turbo_3step:
        # chk00035900 trains step 3 at sigma=0.5 for finer texture/detail.
        sigmas = add("ManualSigmas", sigmas=IDEOGRAM46_EDMD_3STEP_SIGMAS)
    else:
        sigmas = add(
            "Ideogram4Scheduler",
            steps=int(steps),
            width=int(width),
            height=int(height),
            mu=IDEOGRAM46_SCHEDULER_MU,
            std=IDEOGRAM46_SCHEDULER_STD,
            alpha=IDEOGRAM46_SCHEDULER_ALPHA,
        )
    noise = add("RandomNoise", noise_seed=int(seed))
    guider = add("BasicGuider", model=model, conditioning=positive)
    sampler = add("KSamplerSelect", sampler_name="euler")
    sampled = g.add(
        "SamplerCustomAdvanced",
        noise=noise,
        guider=guider,
        sampler=sampler,
        sigmas=sigmas,
        latent_image=latent,
    )
    image = add("VAEDecode", samples=Graph.out(sampled, 0), vae=vae)
    if raw_images and snapback:
        image = add(
            "Ideogram46Snapback",
            image=image,
            reference=raw_images[0],
            change_threshold=15.0,
            blur=8.0,
            feather=60.0,
            shade_match=True,
        )
    g.add(
        "SaveImage",
        images=image,
        filename_prefix=f"h3/image_staging/ideogram46_{output_stamp}_{output_nonce}",
    )
    return g.nodes
