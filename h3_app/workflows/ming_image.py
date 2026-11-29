"""Ming-Image 0.2 Design graphs on ComfyUI's native Ming-Image nodes."""

from h3_app.graph import Graph
from h3_models import (
    DEFAULT_MING_IMAGE_MODEL,
    DEFAULT_MING_IMAGE_TEXT_ENCODER,
    MING_IMAGE_MODEL_CHOICES,
    MING_IMAGE_TEXT_ENCODER_CHOICES,
    MODEL_SPECS,
)

MING_IMAGE_MODELS = tuple(MING_IMAGE_MODEL_CHOICES)
MING_IMAGE_TEXT_ENCODERS = tuple(MING_IMAGE_TEXT_ENCODER_CHOICES)
MING_IMAGE_1K_RESOLUTION_PRESETS = (
    "1K · 1:1 · 1024×1024", "1K · 4:3 · 1152×864", "1K · 3:2 · 1248×832", "1K · 16:9 · 1344×768",
    "1K · 3:4 · 864×1152", "1K · 2:3 · 832×1248", "1K · 9:16 · 768×1344",
)
MING_IMAGE_2K_RESOLUTION_PRESETS = (
    "2K · 1:1 · 2048×2048", "2K · 4:3 · 2048×1536", "2K · 3:2 · 2048×1360", "2K · 16:9 · 2048×1152",
    "2K · 3:4 · 1536×2048", "2K · 2:3 · 1360×2048", "2K · 9:16 · 1152×2048",
)


def validate_ming_image_inputs(model_choice, text_encoder_choice, prompt, steps=12):
    if model_choice not in MING_IMAGE_MODEL_CHOICES:
        raise ValueError("Choose a valid Ming-Image 0.2 Design model precision.")
    if text_encoder_choice not in MING_IMAGE_TEXT_ENCODER_CHOICES:
        raise ValueError("Choose a valid Ming-Image 0.2 Design text encoder.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Write an image prompt.")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 50:
        raise ValueError("Ming-Image steps must be an integer between 1 and 50.")


def ming_image_model_keys(model_choice=DEFAULT_MING_IMAGE_MODEL,
                          text_encoder_choice=DEFAULT_MING_IMAGE_TEXT_ENCODER):
    return (
        MING_IMAGE_MODEL_CHOICES[model_choice],
        MING_IMAGE_TEXT_ENCODER_CHOICES[text_encoder_choice],
        "ming_image_vae",
    )


def build_ming_image_graph(*, prompt, model_choice=DEFAULT_MING_IMAGE_MODEL,
                           text_encoder_choice=DEFAULT_MING_IMAGE_TEXT_ENCODER,
                           width=2048, height=2048, seed=0, steps=12,
                           output_stamp="0", output_nonce="ming"):
    validate_ming_image_inputs(model_choice, text_encoder_choice, prompt, steps)
    unet, text_encoder, vae_key = ming_image_model_keys(model_choice, text_encoder_choice)
    g = Graph()

    def add(kind, **inputs):
        return Graph.out(g.add(kind, **inputs))

    model = add("UNETLoader", unet_name=MODEL_SPECS[unet].local_name, weight_dtype="default")
    sampled_model = add("ModelSamplingFlux", model=model, max_shift=1.15, base_shift=0.5,
                        width=int(width), height=int(height))
    clip = add("CLIPLoader", clip_name=MODEL_SPECS[text_encoder].local_name, type="qwen_image", device="default")
    vae = add("VAELoader", vae_name=MODEL_SPECS[vae_key].local_name)
    positive = add("CLIPTextEncode", clip=clip, text=prompt)
    latent = add("EmptyLatentImage", width=int(width), height=int(height), batch_size=1)
    noise = add("RandomNoise", noise_seed=int(seed))
    guider = add("BasicGuider", model=sampled_model, conditioning=positive)
    sampler = add("KSamplerSelect", sampler_name="euler")
    sigmas = add("BasicScheduler", model=sampled_model, scheduler="simple", steps=int(steps), denoise=1.0)
    sampled = g.add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                    sigmas=sigmas, latent_image=latent)
    image = add("VAEDecode", samples=Graph.out(sampled, 0), vae=vae)
    g.add("SaveImage", images=image, filename_prefix=f"h3/image_staging/ming_image_{output_stamp}_{output_nonce}")
    return g.nodes
