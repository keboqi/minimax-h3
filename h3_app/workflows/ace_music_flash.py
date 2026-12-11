"""Native ComfyUI ACE Music V1 Flash workflow construction."""

from __future__ import annotations

from typing import Any

from h3_app.graph import Graph
from h3_models import ACE_MUSIC_FLASH_MODEL_CHOICES, MODEL_SPECS


def required_ace_music_flash_nodes(*, tiled_decode: bool, generate_abc: bool) -> set[str]:
    """Return the core nodes required for the selected ACE Music V1 Flash graph path."""
    nodes = {
        "CheckpointLoaderSimple",
        "TextEncodeAceMusicFlash",
        "EmptyAceMusicFlashLatentAudio",
        "ConditioningZeroOut",
        "KSampler",
        "VAEDecodeAudioTiled" if tiled_decode else "VAEDecodeAudio",
        "SaveAudioMP3",
    }
    if generate_abc:
        nodes.update({"AceMusicFlashGenerateABC", "PreviewAny"})
    return nodes


def build_ace_music_flash_graph(
    *,
    model_choice: str,
    caption: str,
    lyrics: str,
    abc: str,
    mode: str,
    max_duration: float,
    seed: int,
    steps: int,
    cfg: float,
    loop_depth: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    penalty_window: int,
    max_abc_tokens: int,
    abc_temperature: float,
    abc_top_p: float,
    abc_top_k: int,
    abc_repetition_penalty: float,
    abc_penalty_window: int,
    tiled_decode: bool,
) -> dict[str, Any]:
    """Build a native ComfyUI ACE Music V1 Flash song-generation graph."""
    choice = str(model_choice)
    if choice not in ACE_MUSIC_FLASH_MODEL_CHOICES:
        raise ValueError(f"Unknown ACE Music V1 Flash model: {model_choice}")
    graph = Graph()
    checkpoint = MODEL_SPECS[ACE_MUSIC_FLASH_MODEL_CHOICES[choice]].local_name
    loaded = graph.add("CheckpointLoaderSimple", ckpt_name=checkpoint)

    score = "" if str(mode) == "off" else str(abc or "").strip()
    generate_abc = not score and str(mode) == "abc"
    if generate_abc:
        abc_node = graph.add(
            "AceMusicFlashGenerateABC",
            clip=Graph.out(loaded, 1),
            caption=str(caption),
            lyrics=str(lyrics),
            duration=float(max_duration),
            seed=int(seed),
            plan_mode="generate",
            max_abc_tokens=int(max_abc_tokens),
            abc_temperature=float(abc_temperature),
            abc_top_k=int(abc_top_k),
            abc_top_p=float(abc_top_p),
            abc_repetition_penalty=float(abc_repetition_penalty),
            abc_penalty_window=int(abc_penalty_window),
            loop_depth=int(loop_depth),
        )
        encode_inputs: dict[str, Any] = {
            "clip": Graph.out(loaded, 1),
            "caption": str(caption),
            "lyrics": str(lyrics),
            "duration": float(max_duration),
            "seed": int(seed),
            "use_abc": False,
            "plan_mode": "use supplied plan",
            "plan_mode.plan": Graph.out(abc_node, 1),
            "abc": Graph.out(abc_node, 0),
        }
    else:
        encode_inputs = {
            "clip": Graph.out(loaded, 1),
            "caption": str(caption),
            "lyrics": str(lyrics),
            "duration": float(max_duration),
            "seed": int(seed),
            "use_abc": bool(score),
            "plan_mode": "generate",
            "abc": score,
        }

    encode_inputs.update(
        music_temperature=float(temperature),
        music_top_k=int(top_k),
        music_top_p=float(top_p),
        music_repetition_penalty=float(repetition_penalty),
        music_penalty_window=int(penalty_window),
        abc_temperature=float(abc_temperature),
        abc_top_k=int(abc_top_k),
        abc_top_p=float(abc_top_p),
        abc_repetition_penalty=float(abc_repetition_penalty),
        abc_penalty_window=int(abc_penalty_window),
        loop_depth=int(loop_depth),
    )
    conditioning = graph.add("TextEncodeAceMusicFlash", **encode_inputs)
    negative = graph.add("ConditioningZeroOut", conditioning=Graph.out(conditioning))
    latent = graph.add(
        "EmptyAceMusicFlashLatentAudio", seconds=Graph.out(conditioning, 1), batch_size=1
    )
    sampled = graph.add(
        "KSampler",
        model=Graph.out(loaded, 0),
        positive=Graph.out(conditioning),
        negative=Graph.out(negative),
        latent_image=Graph.out(latent),
        seed=int(seed),
        steps=int(steps),
        cfg=float(cfg),
        sampler_name="ab3",
        scheduler="simple",
        denoise=1.0,
    )
    decoder = "VAEDecodeAudioTiled" if tiled_decode else "VAEDecodeAudio"
    decode_inputs: dict[str, Any] = {
        "samples": Graph.out(sampled),
        "vae": Graph.out(loaded, 2),
    }
    if tiled_decode:
        decode_inputs.update(tile_size=1920, overlap=128)
    audio = graph.add(decoder, **decode_inputs)
    graph.add(
        "SaveAudioMP3",
        audio=Graph.out(audio),
        filename_prefix="audio/ace_music_flash",
        quality="V0",
    )
    if generate_abc:
        # PreviewAny returns the planned score in the job history so it can be reused.
        graph.add("PreviewAny", source=Graph.out(abc_node, 0))
    return graph.nodes


def planned_score(graph: dict[str, Any], history: dict[str, Any]) -> str:
    """The ABC score an ACE Music V1 Flash graph planned, read from its PreviewAny output."""
    outputs = history.get("outputs", {})
    for node_id, node in graph.items():
        if node.get("class_type") == "PreviewAny":
            texts = outputs.get(node_id, {}).get("text") or []
            return "\n".join(str(text) for text in texts).strip()
    return ""
