"""Models, output tiers, and credentials for the additional hosted image engines."""

from dataclasses import dataclass
import os

from .catalog import GEMINI_API_ROOT
from .errors import H3Error
from .gpt_image import GptImageEndpoint, gpt_image_credentials, gpt_image_env
from .llm.gemini import session_key

RESOLUTION_PIXELS = {"1K": 1024, "2K": 2048, "4K": 4096, "8K": 8192}
DEFAULT_ASPECT_RATIO = "1:1"
NANO_BANANA = "nano_banana"
MAI_IMAGE = "mai_image"
GEMINI_NANO_BANANA_3 = "gemini-nano-banana-3"
GEMINI_NANO_BANANA_2_1 = "gemini-nano-banana-2.1"
GEMINI_FLASH_LITE = "gemini-3.1-flash-lite-image"

DEFAULT_NANO_BANANA_TASK = "standard"
NANO_BANANA_3_TASKS = (
    ("Standard", "standard"),
    ("Direct upscale", "upscale"),
    ("Layered SVG", "svg_layering"),
    ("Hard mask edit", "hard_mask"),
)
NANO_BANANA_3_TASK_VALUES = frozenset(value for _, value in NANO_BANANA_3_TASKS)
NANO_BANANA_UPSCALE_RESOLUTIONS = ("2K", "4K", "8K")

DEFAULT_NANO_BANANA_BACKGROUND = "auto"
NANO_BANANA_3_BACKGROUNDS = (
    ("Auto", "auto"),
    ("Transparent", "transparent"),
    ("Opaque", "opaque"),
)
NANO_BANANA_3_BACKGROUND_VALUES = frozenset(value for _, value in NANO_BANANA_3_BACKGROUNDS)

DEFAULT_NANO_BANANA_THINKING = "medium"
NANO_BANANA_3_THINKING_LEVELS = (
    ("Minimal", "minimal"),
    ("Medium", "medium"),
    ("High", "high"),
)
NANO_BANANA_3_THINKING_VALUES = frozenset(value for _, value in NANO_BANANA_3_THINKING_LEVELS)

DEFAULT_NANO_BANANA_GROUNDING = "off"
NANO_BANANA_3_GROUNDING = (
    ("Off", "off"),
    ("Web search", "web"),
    ("Web + Image", "web_image"),
)
NANO_BANANA_3_GROUNDING_VALUES = frozenset(value for _, value in NANO_BANANA_3_GROUNDING)

# Gemini 2.1 / Flash Lite named aspect ratios map to the provider's 1K dimensions.
GEMINI_DIMENSIONS = {
    "1:1": (1024, 1024),
    "16:9": (1376, 768), "9:16": (768, 1376),
    "4:3": (1200, 896), "3:4": (896, 1200),
    "3:2": (1264, 848), "2:3": (848, 1264),
    "5:4": (1152, 928), "4:5": (928, 1152),
    "21:9": (1584, 672),
    "4:1": (2048, 512), "1:4": (512, 2048),
    "8:1": (3072, 384), "1:8": (384, 3072),
}

# Gemini Nano Banana 3 official native output dimensions by aspect ratio and tier.
GEMINI_NB3_DIMENSIONS = {
    "1:1": {"1K": (1024, 1024), "2K": (2048, 2048), "4K": (4096, 4096), "8K": (8192, 8192)},
    "16:9": {"1K": (1344, 756), "2K": (2720, 1530), "4K": (5440, 3060), "8K": (10880, 6120)},
    "9:16": {"1K": (756, 1344), "2K": (1530, 2720), "4K": (3060, 5440), "8K": (6120, 10880)},
    "4:3": {"1K": (1152, 864), "2K": (2336, 1752), "4K": (4672, 3504), "8K": (9344, 7008)},
    "3:4": {"1K": (864, 1152), "2K": (1752, 2336), "4K": (3504, 4672), "8K": (7008, 9344)},
    "3:2": {"1K": (1248, 832), "2K": (2496, 1664), "4K": (4992, 3328), "8K": (9984, 6656)},
    "2:3": {"1K": (832, 1248), "2K": (1664, 2496), "4K": (3328, 4992), "8K": (6656, 9984)},
    "5:4": {"1K": (1120, 895), "2K": (2272, 1817), "4K": (4544, 3634), "8K": (9088, 7268)},
    "4:5": {"1K": (895, 1120), "2K": (1817, 2272), "4K": (3634, 4544), "8K": (7268, 9088)},
    "21:9": {"1K": (1493, 640), "2K": (3061, 1312), "4K": (6122, 2624), "8K": (12244, 5248)},
    "4:1": {"1K": (2048, 512), "2K": (4096, 1024), "4K": (8192, 2048), "8K": (16384, 4096)},
    "1:4": {"1K": (512, 2048), "2K": (1024, 4096), "4K": (2048, 8192), "8K": (4096, 16384)},
    "8:1": {"1K": (2816, 352), "2K": (5632, 704), "4K": (11264, 1408), "8K": (22528, 2816)},
    "1:8": {"1K": (352, 2816), "2K": (704, 5632), "4K": (1408, 11264), "8K": (2816, 22528)},
}

# Keep both dimensions at least 768 px and the area within the selected tier.
MAI_DIMENSIONS = {
    "1:1": ((1024, 1024), (2048, 2048)),
    "16:9": ((1360, 768), (2720, 1536)), "9:16": ((768, 1360), (1536, 2720)),
    "4:3": ((1152, 864), (2304, 1728)), "3:4": ((864, 1152), (1728, 2304)),
    "3:2": ((1248, 832), (2496, 1664)), "2:3": ((832, 1248), (1664, 2496)),
}


def is_nano_banana_3(engine: str, model: str) -> bool:
    return engine == NANO_BANANA and model == GEMINI_NANO_BANANA_3


def hosted_aspect_ratios(engine: str) -> tuple[str, ...]:
    return tuple(MAI_DIMENSIONS if engine == MAI_IMAGE else GEMINI_DIMENSIONS)


def hosted_image_dimensions(engine: str, resolution: str, aspect_ratio: str, *, model: str | None = None) -> tuple[int, int]:
    if engine == MAI_IMAGE:
        return MAI_DIMENSIONS[aspect_ratio][resolution == "2K"]
    if model == GEMINI_NANO_BANANA_3 or (model is None and resolution == "8K"):
        return GEMINI_NB3_DIMENSIONS[aspect_ratio][resolution]
    width, height = GEMINI_DIMENSIONS[aspect_ratio]
    scale = RESOLUTION_PIXELS[resolution] // RESOLUTION_PIXELS["1K"]
    return width * scale, height * scale


@dataclass(frozen=True)
class HostedImageProvider:
    label: str
    native_prices: dict[str, dict[str, str]]
    requests_per_minute: int
    max_references: int
    credentials_hint: str

    @property
    def default_model(self) -> str:
        return next(iter(self.native_prices))

    def allowed_prices(self, model: str, *, task: str = DEFAULT_NANO_BANANA_TASK) -> dict[str, str]:
        prices = self.native_prices[model]
        if model == GEMINI_NANO_BANANA_3 and task == "upscale":
            return {tier: price for tier, price in prices.items() if tier in NANO_BANANA_UPSCALE_RESOLUTIONS}
        return prices

    def clamp_resolution(self, model: str, resolution: str, *, task: str = DEFAULT_NANO_BANANA_TASK) -> str:
        prices = self.allowed_prices(model, task=task)
        if resolution in prices:
            return resolution
        if model == GEMINI_NANO_BANANA_3 and task == "upscale" and resolution == "1K":
            return next(iter(prices))
        return next(reversed(prices))

    def resolution_choices(self, model: str, *, task: str = DEFAULT_NANO_BANANA_TASK) -> tuple[tuple[str, str], ...]:
        return tuple((f"{tier} · {price}/image", tier) for tier, price in self.allowed_prices(model, task=task).items())


HOSTED_IMAGE_PROVIDERS = {
    NANO_BANANA: HostedImageProvider(
        "Nano Banana",
        {
            GEMINI_NANO_BANANA_3: {"1K": "~$0.0336", "2K": "~$0.0504", "4K": "~$0.113", "8K": "~$0.3402"},
            GEMINI_NANO_BANANA_2_1: {"1K": "~$0.0336", "2K": "~$0.0504", "4K": "~$0.113"},
            GEMINI_FLASH_LITE: {"1K": "~$0.0336"},
        },
        10, 14, "Set GEMINI_API_KEY or enter a session key in System.",
    ),
    MAI_IMAGE: HostedImageProvider(
        "MAI-Image",
        {
            "MAI-Image-2.7-Flash": {"1K": "~$0.01", "2K": "~$0.04"},
            "MAI-Image-2.7": {"1K": "~$0.035", "2K": "~$0.14"},
        },
        6, 5, "Set GPT_IMAGE_API_URL and GPT_IMAGE_API_KEY.",
    ),
}
API_IMAGE_ENGINES = ("gpt_image", *HOSTED_IMAGE_PROVIDERS)


def hosted_image_endpoint(engine: str) -> GptImageEndpoint | None:
    if engine == NANO_BANANA:
        key = session_key() or gpt_image_env("GEMINI_API_KEY")
        return GptImageEndpoint("Gemini", GEMINI_API_ROOT, key) if key else None
    endpoint = next(iter(gpt_image_credentials().endpoints()), None)
    if (endpoint and engine == MAI_IMAGE
            and endpoint.url.lower().endswith("/openai/v1")
            and ".services.ai.azure.com" in endpoint.url.lower()):
        return GptImageEndpoint(endpoint.name, endpoint.url[: -len("/openai/v1")] + "/mai/v1", endpoint.api_key)
    return endpoint


def validate_hosted_image_settings(
    engine, model, resolution, batch_count,
    *, aspect_ratio=DEFAULT_ASPECT_RATIO,
    task=DEFAULT_NANO_BANANA_TASK,
    background=DEFAULT_NANO_BANANA_BACKGROUND,
    thinking_level=DEFAULT_NANO_BANANA_THINKING,
    grounding=DEFAULT_NANO_BANANA_GROUNDING,
):
    provider = HOSTED_IMAGE_PROVIDERS[engine]
    if not isinstance(model, str) or model not in provider.native_prices:
        raise H3Error(f"Choose a {provider.label} model.")
    nb3 = is_nano_banana_3(engine, model)
    if nb3:
        if task not in NANO_BANANA_3_TASK_VALUES:
            raise H3Error("Choose a Nano Banana 3 task.")
        if background not in NANO_BANANA_3_BACKGROUND_VALUES:
            raise H3Error("Choose a Nano Banana 3 background mode.")
        if thinking_level not in NANO_BANANA_3_THINKING_VALUES:
            raise H3Error("Choose a Nano Banana 3 thinking level.")
        if grounding not in NANO_BANANA_3_GROUNDING_VALUES:
            raise H3Error("Choose a Nano Banana 3 search grounding option.")
    active_task = task if nb3 else DEFAULT_NANO_BANANA_TASK
    prices = provider.allowed_prices(model, task=active_task)
    if not isinstance(resolution, str) or resolution not in prices:
        if nb3 and active_task == "upscale":
            raise H3Error(f"Direct upscale supports these target sizes: {', '.join(prices)}.")
        raise H3Error(f"{model} supports these native output sizes: {', '.join(prices)}.")
    if aspect_ratio not in hosted_aspect_ratios(engine):
        raise H3Error(f"Choose one of the aspect ratios supported by {provider.label}.")
    if (isinstance(batch_count, bool) or not isinstance(batch_count, (int, float))
            or batch_count not in range(1, provider.requests_per_minute + 1)):
        raise H3Error(f"Choose between 1 and {provider.requests_per_minute} concurrent images.")
    endpoint = hosted_image_endpoint(engine)
    if endpoint is None:
        raise H3Error(f"{provider.label} is unavailable. {provider.credentials_hint}")
    return endpoint
