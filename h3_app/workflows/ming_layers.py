"""Ming-Image 0.1 layer decomposition using native ComfyUI nodes."""

from h3_app.catalog import LAYER_STAGING
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_models import MODEL_SPECS

LAYER_MODEL = "Ming-Image 0.1 Design-Layer"
LAYER_MODEL_KEYS = ("ming_image_layer_int8", "ming_image_layer_text_int8", "ming_image_vae")
MIN_LAYERS, MAX_LAYERS = 2, 9
DEFAULT_LAYERS = 4


def layer_prompt(count, plan):
    if type(count) is not int or not MIN_LAYERS <= count <= MAX_LAYERS:
        raise H3Error(f"Choose a whole number of layers from {MIN_LAYERS} to {MAX_LAYERS}.")
    if not isinstance(plan, str) or len(plan) > 4000:
        raise H3Error("The layer plan must be text of up to 4,000 characters.")
    plan = plan.strip()
    if not plan:
        return f"Decompose this image into {count} layers."
    return f"Decompose this image into {count} layers, from front to back.\nNumber of layers: {count}\n{plan}"


def build_ming_layers_graph(*, source, width, height, count, prompt, seed, token):
    graph = Graph()

    def add(kind, **inputs):
        return Graph.out(graph.add(kind, **inputs))

    unet, encoder, vae_name = (MODEL_SPECS[key].local_name for key in LAYER_MODEL_KEYS)
    model = add("UNETLoader", unet_name=unet, weight_dtype="default")
    model = add("ModelSamplingFlux", model=model, max_shift=1.15, base_shift=0.5, width=width, height=height)
    clip = add("CLIPLoader", clip_name=encoder, type="qwen_image", device="default")
    vae = add("VAELoader", vae_name=vae_name)
    image = graph.add("LoadImage", image=source)
    rgba = add("JoinImageWithAlpha", image=Graph.out(image), alpha=Graph.out(image, 1))
    guide = add("ImageScale", image=rgba, upscale_method="lanczos", width=width, height=height, crop="disabled")
    reference = {"images.image_1": guide}
    positive = add("TextEncodeMingImageEdit", clip=clip, vae=vae, prompt=prompt, **reference)
    negative = add("TextEncodeMingImageEdit", clip=clip, vae=vae, prompt="", **reference)
    # This node produces [1, 16, count + 1, H/8, W/8]. Frame zero is the
    # model's composite. The following frames are layers, front to back.
    latent = add("EmptyHunyuanLatentVideo", width=width, height=height, length=4 * count + 1, batch_size=1)
    sampled = add("KSampler", model=model, positive=positive, negative=negative, latent_image=latent,
                  seed=seed, steps=12, cfg=2.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    for index in range(1, count + 1):
        frame = add("LatentCut", samples=sampled, dim="t", index=index, amount=1)
        decoded = add("VAEDecode", samples=frame, vae=vae)
        graph.add("SaveImage", images=decoded, filename_prefix=f"h3/{LAYER_STAGING}/{token}_{index:02d}")
    return graph.nodes
