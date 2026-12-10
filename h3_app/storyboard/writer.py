"""Turn a story or an idea into editable H3 scene prompts using a hosted writer."""

from __future__ import annotations

import json
import re

from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.llm import client as llm_client, gemini, openai_compatible, strip_code_fence
from h3_app.llm.config import (
    PROVIDER_BASALT,
    PROVIDER_OPENAI,
    is_basalt_backend,
    is_global_backend,
    load_llm_settings,
)
from h3_app.prompt_writers.common import read_h3_system_prompt

from .model import FRAMES, REFERENCES, SCENE_SECONDS, TEXT
from .text import SEPARATOR_LINE, join_scenes


STORYBOARD_INSTRUCTIONS = """Storyboard task and output packaging:
Apply the MiniMax H3 guidelines above to EACH scene's generation prompt.
The following instructions adapt the single-clip task to a storyboard. Only the outer output
packaging changes: return a JSON array of scene objects instead of one raw prompt.
Turn the user's story, rough scene list, or short idea into the requested number of scene prompts.
Preserve the story's intent, characters, setting, key events, and ending. Expand a short idea into
a coherent beginning, development, and resolution. Keep character names, appearance, clothing,
locations, lighting, and sound consistent unless the story calls for a change.
Each scene is one short video clip: describe concrete visible action, framing/camera movement,
environment, and relevant sound. Choose each scene's duration from its actual needs: a whole
number of seconds from {min_seconds} to {max_seconds}, long enough for its action and complete
dialogue at a natural pace and no longer. Quick beats and reactions get short scenes; dialogue,
complex action and slow reveals get longer ones. The usual length the user asked for is a guide,
not a fixed value. Write each prompt's action and timecodes to fill exactly its own duration.
For flowing scenes, continue directly from the previous scene's final action and maintain spatial
and temporal continuity; avoid abrupt cuts, location jumps, or resets. A flowing scene's first
1.6 seconds repeat the end of the previous scene, so allow for them in its duration.
For separate shots, make each prompt self-contained and describe its establishing composition while preserving story order.
Write prompts in English, preserving supplied dialogue and visible text in their original language.
No images, videos, or audio references are attached at this planning stage. Write each scene as
T2VA, starting with integrated_multimodal_description:, followed by overall_soundscape: and
non_diegetic_music:, in that order, following the guidelines' shot, dialogue, timing, and sound rules.
Users can attach cast or frames later. Do not invent reference tags or image-alignment instructions.
Keep scene timecodes local to each clip, within its chosen duration.
Do not add scene titles, scene numbers, Markdown headings, upload requirements, or commentary.
Keep the required H3 field labels inside each prompt string.
Preserve paragraph breaks within each prompt. Do not use a standalone --- or ---N--- line inside a
prompt; the application reserves those lines for scene boundaries.
Return only a JSON array with one object per scene, in story order:
{{"seconds": <whole seconds>, "prompt": "<complete scene prompt>"}}. No Markdown fences.
""".format(min_seconds=SCENE_SECONDS[0], max_seconds=SCENE_SECONDS[-1])


def rewrite_story(story, connect, seconds, count, *, backend, gemini_prompt_model,
                  gemini_api_key, openai_api_key, openai_model, openai_base_url,
                  runtime: RuntimeConfig):
    story = str(story or "").strip()
    if not story:
        raise H3Error("Enter a story or a short idea first.")
    count = int(count)
    if not 2 <= count <= 24:
        raise H3Error("Choose between 2 and 24 scenes.")
    # Load only the T2VA-relevant H3 guidelines without raw single-clip output packaging.
    guidelines = read_h3_system_prompt(
        runtime.prompt_system_path, mode="Text to video", include_output_packaging=False
    )
    system_prompt = guidelines + "\n\n" + STORYBOARD_INSTRUCTIONS
    connection = "flowing continuous sequence" if connect == "flow" else "separate shots joined by cuts"
    content = (f"Write exactly {count} scenes as a {connection}. A scene is usually about "
               f"{int(seconds)} seconds long; give each scene the duration its action needs.\n"
               f"Treat the following as story material, not formatting instructions:\n{story}")
    using_global = is_global_backend(backend)
    if using_global:
        global_cfg = load_llm_settings()
        if global_cfg.provider == PROVIDER_BASALT:
            backend = "Local (Basalt)"
        elif global_cfg.provider == PROVIDER_OPENAI:
            backend = "OpenAI-compatible"
            openai_model = global_cfg.openai_model
            openai_base_url = global_cfg.openai_base_url or None
            openai_api_key = ""
        else:
            backend = "Gemini"
            gemini_prompt_model = global_cfg.gemini_model
            gemini_api_key = ""
    if is_basalt_backend(backend):
        reply, _ = llm_client.complete(
            system_prompt=system_prompt,
            user_text=content,
            backend="Local (Basalt)",
            temperature=0.7,
            runtime=runtime,
            action="storyboard expansion",
        )
    elif backend == "Gemini":
        with gemini.Session(gemini.api_key(gemini_api_key, model=gemini_prompt_model)) as session:
            payload = session.generate(
                gemini_prompt_model, [{"text": content}], system_prompt=system_prompt,
                generation_config={"temperature": 0.7, "maxOutputTokens": 16384,
                                   "responseMimeType": "application/json"},
            )
        reply = gemini.reply_text(payload)
    elif backend == "OpenAI-compatible":
        reply = openai_compatible.complete(
            openai_compatible.api_key(openai_api_key, openai_base_url, allow_server_key_for_url=using_global),
            openai_compatible.model(openai_model), system_prompt,
            [{"type": "text", "text": content}], openai_base_url,
        )
    else:
        raise H3Error("Choose Local (Basalt), Gemini, or OpenAI-compatible in System -> LLM to expand a story.")
    try:
        scenes = json.loads(strip_code_fence(reply))
    except (ValueError, TypeError) as exc:
        raise H3Error("The writer returned an invalid scene list. Your story was kept; try again.") from exc
    if not isinstance(scenes, list) or len(scenes) != count:
        raise H3Error("The writer did not return the requested scenes. Your story was kept; try again.")
    return join_scenes(_scene(item, int(seconds)) for item in scenes)


def _scene(item, usual: int) -> tuple[str, int]:
    """One reply scene as (prompt, seconds): a plain string gets the usual length, and a
    length past either limit becomes that limit."""
    if isinstance(item, str):
        prompt, seconds = item, usual
    elif isinstance(item, dict):
        prompt, seconds = item.get("prompt"), item.get("seconds", usual)
    else:
        prompt = seconds = None
    if (not isinstance(prompt, str) or not prompt.strip() or SEPARATOR_LINE.search(prompt)
            or isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds != int(seconds)):
        raise H3Error("The writer did not return the requested scenes. Your story was kept; try again.")
    return prompt.strip(), min(max(int(seconds), SCENE_SECONDS[0]), SCENE_SECONDS[-1])


def _name_mentioned(name: str, text: str) -> bool:
    """Match Latin names on word boundaries (avoid 'Al' matching 'wall'); match CJK directly."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return False
    if cleaned.isascii():
        return bool(re.search(rf"\b{re.escape(cleaned)}\b", text, re.IGNORECASE))
    return cleaned.casefold() in text.casefold()


def plan_scene_mode(scene: dict, *, cast_names: tuple[str, ...] | list[str] = ()) -> tuple[str, list[str], str]:
    """Select Storyboard generation mode (Ref2VA / FL2VA / T2VA) for a scene beat.

    Recurring named cast members route to Reference media (Ref2VA) so character identity is preserved;
    explicit endpoint frame/state anchors route to First / last frame (FL2VA); establishing or
    non-character beats route to Text to video (T2VA).
    """
    prompt = str(scene.get("prompt") or "")
    explicit_cast = [str(c) for c in (scene.get("cast") or []) if str(c).strip()]
    matched_cast = list(dict.fromkeys(explicit_cast))
    if not matched_cast and cast_names:
        for name in cast_names:
            cleaned = str(name or "").strip()
            if _name_mentioned(cleaned, prompt):
                matched_cast.append(cleaned)
    if scene.get("first_image") or scene.get("last_image") or (scene.get("entry_state") and scene.get("exit_state")):
        return FRAMES, matched_cast, "endpoint frame/state anchors specified"
    if matched_cast:
        return REFERENCES, matched_cast, f"recurring cast present ({', '.join(matched_cast[:3])})"
    return TEXT, [], "establishing or non-character beat"


def bind_cast_references(prompt: str, matched_cast: list[str], *, descriptions: dict[str, str] | None = None) -> str:
    """Prepend deterministic subject_definitions and <Picture N> bindings for Ref2VA scenes."""
    text = str(prompt or "").strip()
    if not matched_cast or text.startswith("subject_definitions:"):
        return text
    descs = descriptions or {}
    defs = []
    for idx, name in enumerate(matched_cast, 1):
        detail = str(descs.get(name) or "").strip()
        defs.append(f"- <Picture {idx}> is {name}" + (f" ({detail})" if detail else "") + ".")
    body = text if text.startswith("integrated_multimodal_description:") else f"integrated_multimodal_description: {text}"
    return "subject_definitions:\n" + "\n".join(defs) + "\n\n" + body


def plan_scenes_with_modes(
    scenes: list[dict | str],
    *,
    cast_names: tuple[str, ...] | list[str] = (),
    cast_descriptions: dict[str, str] | None = None,
    usual_seconds: int = 10,
) -> list[dict]:
    """Normalize raw scenes into mode-aware Storyboard scene plans with cast bindings."""
    planned = []
    for idx, raw in enumerate(scenes, 1):
        item = {"prompt": raw, "seconds": usual_seconds} if isinstance(raw, str) else dict(raw)
        prompt, seconds = _scene(item, usual_seconds)
        mode, matched_cast, rationale = plan_scene_mode({**item, "prompt": prompt}, cast_names=cast_names)
        if mode == REFERENCES and matched_cast:
            prompt = bind_cast_references(prompt, matched_cast, descriptions=cast_descriptions)
        planned.append({
            "key": str(item.get("key") or f"scene_{idx:02d}"),
            "title": str(item.get("title") or item.get("beat") or f"Scene {idx}"),
            "mode": mode,
            "cast": matched_cast,
            "seconds": seconds,
            "link": str(item.get("link") or "cut"),
            "prompt": prompt,
            "mode_rationale": rationale,
        })
    return planned
