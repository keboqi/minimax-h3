"""CPU Workshop dependencies, kept outside Studio's image build inputs.

Shared version pins still come from h3_requirements. Studio must never import this
module while building its image: Workshop-only edits should reuse that cache.
"""
from h3_requirements import (
    GRADIO_VERSION,
    HUGGINGFACE_HUB_REQUIREMENT,
    PEDALBOARD_VERSION,
    PLAYWRIGHT_REQUIREMENT,
    SCIPY_VERSION,
    VIDEO_DOWNLOAD_REQUIREMENTS,
    WSPROTO_VERSION,
)


# Bare minimum needed to serve the Workshop UI on CPU for project review,
# media browsing, backup/transfer, CPU audio remixing, and hosted API writers/image
# generation without browser capture or URL downloaders.
WORKSHOP_MINIMAL_REQUIREMENTS = (
    # requests: the Drama 3 SGLang-Omni downloader module imports it.
    f"gradio=={GRADIO_VERSION}",
    HUGGINGFACE_HUB_REQUIREMENT,
    "requests>=2.32",
    "blake3>=1,<2",
    "socksio>=1.0",
    "json-repair>=0.60",
    "openai>=3.16.2,<4",  # OpenAI-compatible prompt writers and hosted GPT Image / MAI-Image APIs.
    f"scipy=={SCIPY_VERSION}",  # CPU audio mixing, room convolution, and background music ducking.
    f"pedalboard=={PEDALBOARD_VERSION}",  # Matches Studio's Drama 3 speaker vocal effects on CPU Remix.
    # websocket-client, aiohttp: shared media controller and routes;
    # wsproto: the Gradio queue's WebSocket transport, as in Studio.
    "websocket-client>=1.8",
    "aiohttp>=3.11,<4",
    f"wsproto=={WSPROTO_VERSION}",
)

WORKSHOP_REQUIREMENTS = (
    *VIDEO_DOWNLOAD_REQUIREMENTS,
    PLAYWRIGHT_REQUIREMENT,
    *WORKSHOP_MINIMAL_REQUIREMENTS,
)
