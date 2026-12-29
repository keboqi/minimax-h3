"""Explicit task/engine navigation capabilities; no model initialization."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineCapability:
    id: str
    label: str
    tasks: tuple[str, ...]
    description: str


ENGINES = (
    EngineCapability(
        "h3",
        "MiniMax H3",
        ("Video", "Image"),
        "Video/audio generation and official MiniMax H3 Image generation and editing.",
    ),
    EngineCapability(
        "ltx",
        "LTX 2.5",
        ("Video",),
        "Video generation with start, middle, end and ingredient conditioning.",
    ),
    EngineCapability(
        "qwen",
        "Qwen Image 2.1",
        ("Image",),
        "Native image generation and image editing with multiple references.",
    ),
    EngineCapability(
        "music",
        "MiniMax Music 3",
        ("Audio / Music",),
        "Song generation from a caption and structured lyrics.",
    ),
    EngineCapability(
        "yue2",
        "YuE2",
        ("Audio / Music",),
        "Music and song generation with lyrics and score-specific controls.",
    ),
    EngineCapability(
        "ace_music_flash",
        "ACE Music V1 Flash",
        ("Audio / Music",),
        "Fast local looped-transformer song generation up to 10 minutes with optional ABC score.",
    ),
)
ENGINES += (
    EngineCapability("flux3", "FLUX 3 Image Klein", ("Image",),
                     "Distilled image generation and editing with up to ten references."),
    EngineCapability("moss_image", "MOSS-Image", ("Image",),
                     "OpenMOSS 5B image generation, with layout boxes and Turbo LoRAs."),
    EngineCapability("fibo2", "Fibo 2.0", ("Image",),
                     "Dev image generation and editing, with 4-step Edit Turbo and ordered reference images."),
    EngineCapability("ming_image", "Ming-Image 0.2 Design", ("Image",),
                     "6B MIT-licensed design and text-to-image model optimized for 2K typography and layouts."),
    EngineCapability("nemotron_image", "Nemotron-Labs-Image 30B", ("Image",),
                     "NVIDIA 30B-A3B autoregressive MoE text-to-image model (non-commercial / research use)."),
    EngineCapability("ideogram46", "Ideogram 4.6 Dev", ("Image",),
                     "9.3B open-weight precision image editing and typography with local Magic Prompt and Snapback."),
    EngineCapability("gpt_image", "GPT Image", ("Image",),
                     "OpenAI GPT Image at 1920×1088 or 1088×1920. GPT Image 2.5 Sunburst and Flare support medium quality."),
    EngineCapability("nano_banana", "Nano Banana", ("Image",),
                     "Gemini image generation and editing with Nano Banana 3 (up to 8K, alpha transparency, "
                     "direct upsampling, layered SVG, hard masks, thinking, and search grounding)."),
    EngineCapability("mai_image", "MAI-Image", ("Image",),
                     "MAI-Image 2.7 and 2.7 Flash generation and editing at native 1K and 2K sizes."),
    EngineCapability("remake", "Remake", ("Remake",),
                     "Edit existing footage with Viggle Remake (MiniMax H3) or Vidu S3 Editing (Mini / Pro)."),
    EngineCapability("storyboard", "Storyboard", ("Storyboard",),
                     "Long videos as scenes: each flows on from the last or cuts to a new shot, "
                     "generated with MiniMax H3 and joined into one video."),
    EngineCapability("drama3", "Soundstage (Drama 3)", ("TTS",),
                     "Audio production with scripts, cast voices, sound effects, music, takes and mixing. "
                     "Speech powered by Drama 3, Fish Audio S2-Pro, ZONOS3-Small, Qwen3-TTS VoiceDesign, and Stable Audio 3."),
    EngineCapability("podcast", "Podcast (Haru / AmphionLive / Fish)", ("Podcast",),
                     "Scene-based 4-track podcast workstation (Host A, Host B, SFX, Background Music) supporting "
                     "Haru 122B / 4B, AmphionLive-1.0, and Fish Realtime1-Mini + S2-Pro on h3-serve, plus Gemini Live."),
    EngineCapability("dub", "Dubbing", ("Dub",),
                     "Translate and dub video speech with cloned voices: Cohere / MOSS / Nemotron / Qwen3-ASR "
                     "transcription, diarization, Drama 3 / S2-Pro / ZONOS3-Small speech, and MuseTalk / LatentSync / TBDub lip-sync."),
    EngineCapability("avatar", "Vidu S3 Avatar", ("Avatar",),
                     "Audio-driven talking and acting character video with timed prompts and reference images "
                     "(Powered by Vidu S3, Mini default / Pro option)."),
)
TASKS = ("Video", "Image", "Audio / Music", "Remake", "Avatar", "Storyboard", "TTS", "Podcast", "Dub")
# Navigation and preference restoration use the first engine as the default.
DEFAULT_ENGINES = {"Image": "h3", "Audio / Music": "music"}


def engines_for_task(task: str) -> tuple[EngineCapability, ...]:
    if task not in TASKS:
        raise ValueError("Unsupported creative task.")
    engines = tuple(engine for engine in ENGINES if task in engine.tasks)
    default_engine = DEFAULT_ENGINES.get(task)
    return tuple(sorted(engines, key=lambda engine: engine.id != default_engine))
