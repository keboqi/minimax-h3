"""Nemotron-Labs-Image-30B-A3B graphs on ComfyUI-Nemotron-Image nodes."""

from h3_app.graph import Graph
from h3_models import DEFAULT_NEMOTRON_IMAGE_MODEL, MODEL_SPECS, NEMOTRON_IMAGE_MODEL_CHOICES

NEMOTRON_IMAGE_MODELS = tuple(NEMOTRON_IMAGE_MODEL_CHOICES)
NEMOTRON_IMAGE_RECOMMENDED_PRESETS = (
    "1K · 1:1 · 1024×1024", "1K · 4:3 · 1184×880", "1K · 3:2 · 1248×832", "1K · 16:9 · 1360×768",
    "1K · 3:4 · 880×1184", "1K · 2:3 · 832×1248", "1K · 9:16 · 768×1360",
)


def validate_nemotron_image_inputs(model_choice, prompt, temperature=0.9, top_p=1.0, top_k=0):
    if model_choice not in NEMOTRON_IMAGE_MODEL_CHOICES:
        raise ValueError("Choose a valid Nemotron-Labs-Image checkpoint.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Write an image prompt.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0.0 <= float(temperature) <= 2.0:
        raise ValueError("Nemotron temperature must be between 0 and 2.")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0.0 <= float(top_p) <= 1.0:
        raise ValueError("Nemotron top-p must be between 0 and 1.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 196560:
        raise ValueError("Nemotron top-k must be an integer between 0 and 196560.")


def nemotron_image_model_keys(model_choice=DEFAULT_NEMOTRON_IMAGE_MODEL):
    return (NEMOTRON_IMAGE_MODEL_CHOICES[model_choice], "nemotron_image_vae")


def build_nemotron_image_graph(*, prompt, model_choice=DEFAULT_NEMOTRON_IMAGE_MODEL,
                               width=1024, height=1024, seed=0, temperature=0.9, top_p=1.0, top_k=0,
                               output_stamp="0", output_nonce="nemotron"):
    validate_nemotron_image_inputs(model_choice, prompt, temperature, top_p, top_k)
    model_key, vae_key = nemotron_image_model_keys(model_choice)
    g = Graph()

    def add(kind, **inputs):
        return Graph.out(g.add(kind, **inputs))

    model = add("NemotronImageLoader", model_name=MODEL_SPECS[model_key].local_name, experts="auto", engine="auto")
    vae = add("NemotronImageDecoderLoader", vae_name=MODEL_SPECS[vae_key].local_name)
    latent = add("NemotronImageGenerate", model=model, prompt=prompt, width=int(width), height=int(height),
                 seed=int(seed), batch_size=1, temperature=float(temperature), top_p=float(top_p),
                 top_k=int(top_k), vae=vae)
    image = add("VAEDecode", samples=latent, vae=vae)
    g.add("SaveImage", images=image,
          filename_prefix=f"h3/image_staging/nemotron_image_{output_stamp}_{output_nonce}")
    return g.nodes
