"""Podcast Script Planner & Scene-Relative SFX Planner with Built-in LLM and Copy-Prompt / Paste-Parse."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL
from h3_app.errors import H3Error
from h3_app.llm import strip_code_fence
from h3_app.prompt_writers import common as writer_common

from .schema import SFX_GAIN_RANGE_DB, normalize_scene

SCRIPT_SYSTEM_PROMPT = """You are a senior conversational podcast showrunner and Haru-122B-A10B-Preview director.

Your job is to turn either a rough topic prompt or a full draft manuscript into an ordered list of modular 10-to-15-second podcast scenes (`scenes[]`), capped at 2 to 3 exchanges per scene so single-scene retries stay fast and each scene stays H3-video-ready.

CRITICAL DUAL-LAYER RULE FOR HARU-122B:
Haru is NOT a literal instruction-following TTS reader; its spoken behavior is driven by character beat cards (`situation_a` and `situation_b`) rather than raw verbatim script lines.
Therefore, for EVERY scene you MUST emit BOTH:
1. `display_script`: Human-readable `host_a` / `host_b` dialogue lines (2–3 turns max) for UI review and manual editing.
2. `haru_cues`: Compiled `situation_a` and `situation_b` beat cards that explicitly specify:
   - Who speaks first (`first_speaker`: `"host_a"` or `"host_b"`) and who listens first so both sessions NEVER collide at frame zero.
   - The core claim, question, or punchline each host must land.
   - The co-host's reactive stance (e.g., quick agreement backchannel, playful laugh, skeptical pushback).

Respond with ONLY valid JSON (no markdown commentary outside the JSON) matching this exact schema:
{
  "title": "Short Episode Title",
  "scenes": [
    {
      "scene_id": "sc_01",
      "title": "Short Beat Title",
      "first_speaker": "host_a",
      "display_script": [
        {"speaker": "host_a", "text": "..."},
        {"speaker": "host_b", "text": "..."}
      ],
      "haru_cues": {
        "situation_a": "Open the beat warmly. ...",
        "situation_b": "Listen to Host A's opener, react with a quick backchannel, then ..."
      }
    }
  ]
}"""

SFX_SYSTEM_PROMPT = """You are a minimalist podcast sound designer.
You receive an episode's merged word-level transcript (aligned independently per stem so overlapping words have exact `[start_ms, end_ms]`).
Propose SPARSE, tasteful, context-matched SFX cues (e.g. subtle intro/outro stinger, soft desk tap, paper rustle, subtle airy transition whoosh). Do NOT clutter dialogue — usually 0 to 2 cues per scene.

CRITICAL ANCHOR RULE:
Anchor EVERY cue to `(scene_id, anchor_word_id, offset_ms)` rather than global timeline seconds so upstream scene regenerations never drift downstream SFX.
Keep `gain_db` between -14.0 and -8.0 (dB relative to dialogue LUFS) and `duration_s` between 0.5 and 4.0 seconds.

Respond with ONLY valid JSON matching this schema:
{
  "sfx_cues": [
    {
      "scene_id": "sc_01",
      "cue_id": "sfx_01",
      "anchor_word_id": "w_0",
      "offset_ms": -250,
      "prompt": "Warm subtle podcast intro synth chime",
      "duration_s": 2.0,
      "gain_db": -10.0
    }
  ]
}"""


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = strip_code_fence(str(raw_text or "").strip())
    if not text:
        raise H3Error("Paste or generate a non-empty JSON reply first.")
    candidates = [text]
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    try:
        import json_repair  # type: ignore

        repaired = json_repair.loads(candidates[-1])
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass
    raise H3Error("Could not parse valid JSON from the model reply. Check that the reply contains a JSON object.")


def build_script_prompt(
    topic_or_draft: str,
    *,
    input_mode: str = "topic",
    host_a: dict[str, Any] | None = None,
    host_b: dict[str, Any] | None = None,
    scene_count: int = 5,
    target_seconds: str = "10-15",
) -> str:
    """Build the full copy-pasteable prompt for external chat models or the built-in LLM."""
    source = str(topic_or_draft or "").strip()
    if not source:
        raise H3Error("Enter a topic prompt or draft manuscript before building the planner prompt.")
    a = host_a or {}
    b = host_b or {}
    name_a = a.get("name") or "Alex"
    name_b = b.get("name") or "Maya"
    style_a = a.get("speaking_style") or "Warm, curious podcast host."
    style_b = b.get("speaking_style") or "Sharp, witty co-host."
    count = max(1, min(30, int(scene_count or 5)))
    mode_label = "FULL DRAFT MANUSCRIPT (segment and adapt into scenes)" if input_mode == "draft" else "TOPIC PROMPT (write original conversational scenes)"
    user_block = (
        f"Mode: {mode_label}\n"
        f"Target pacing: {count} scenes, {target_seconds} seconds each (strictly 2-3 dialogue exchanges per scene).\n"
        f"Host A (`host_a`): {name_a} — {style_a}\n"
        f"Host B (`host_b`): {name_b} — {style_b}\n"
        "Language: Match the language of the source material below.\n\n"
        "SOURCE MATERIAL:\n"
        f"{source}"
    )
    return f"{SCRIPT_SYSTEM_PROMPT}\n\n---\n\n{user_block}"


def _speaker_key(raw: Any, name_a: str, name_b: str) -> str:
    token = str(raw or "").strip().lower()
    if token in {"host_a", "a", "speaker_a", "speaker a", "host a", name_a.lower()}:
        return "host_a"
    if token in {"host_b", "b", "speaker_b", "speaker b", "host b", name_b.lower()}:
        return "host_b"
    if "b" == token or "host_b" in token or (name_b and name_b.lower() in token):
        return "host_b"
    return "host_a"


def parse_script_reply(
    raw_text: str,
    *,
    host_a_name: str = "Alex",
    host_b_name: str = "Maya",
) -> dict[str, Any]:
    """Parse an LLM reply (built-in or pasted) into validated dual-layer `scenes[]`."""
    data = _extract_json_object(raw_text)
    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise H3Error('The reply JSON must include a non-empty "scenes" list.')

    scenes: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    warnings: list[str] = []
    for idx, item in enumerate(raw_scenes):
        if not isinstance(item, dict):
            continue
        lines_in = item.get("display_script") or item.get("lines") or []
        lines: list[dict[str, str]] = []
        if isinstance(lines_in, list):
            for ln in lines_in:
                if isinstance(ln, dict):
                    spk = _speaker_key(ln.get("speaker"), host_a_name, host_b_name)
                    txt = " ".join(str(ln.get("text") or "").split()).strip()
                    if txt:
                        lines.append({"speaker": spk, "text": txt})
                elif isinstance(ln, str) and ":" in ln:
                    who, txt = ln.split(":", 1)
                    txt = " ".join(txt.split()).strip()
                    if txt:
                        lines.append({"speaker": _speaker_key(who, host_a_name, host_b_name), "text": txt})

        if len(lines) > 4:
            warnings.append(f"Scene {idx + 1} had {len(lines)} turns; consider splitting to stay within 10–15 s.")

        cues = item.get("haru_cues") if isinstance(item.get("haru_cues"), dict) else {}
        sit_a = str(cues.get("situation_a") or item.get("situation_a") or "").strip()
        sit_b = str(cues.get("situation_b") or item.get("situation_b") or "").strip()

        first = _speaker_key(
            item.get("first_speaker") or (lines[0]["speaker"] if lines else "host_a"),
            host_a_name,
            host_b_name,
        )

        # Synthesize sensible fallback Haru cues if an external LLM only provided display_script.
        if not sit_a or not sit_b:
            a_summary = " ".join(turn["text"] for turn in lines if turn["speaker"] == "host_a")
            b_summary = " ".join(turn["text"] for turn in lines if turn["speaker"] == "host_b")
            if not sit_a:
                if first == "host_a":
                    sit_a = f"Open this scene warmly as {host_a_name}. Land this point: {a_summary or 'kick off the beat.'}"
                else:
                    sit_a = f"Listen to {host_b_name}'s opener first, react naturally, then deliver: {a_summary or 'your response.'}"
            if not sit_b:
                if first == "host_b":
                    sit_b = f"Open this scene directly as {host_b_name}. Land this point: {b_summary or 'kick off the beat.'}"
                else:
                    sit_b = f"Listen to {host_a_name}'s opener first, offer a brief backchannel, then deliver: {b_summary or 'your response.'}"

        if not lines and not (sit_a or sit_b):
            continue

        candidate_id = str(item.get("scene_id") or f"sc_{len(scenes) + 1:02d}").strip()
        if candidate_id in seen_ids:
            suffix = len(scenes) + 1
            while f"sc_{suffix:02d}" in seen_ids:
                suffix += 1
            candidate_id = f"sc_{suffix:02d}"
        norm = normalize_scene(
            {
                "scene_id": candidate_id,
                "order": len(scenes),
                "title": item.get("title") or f"Scene {len(scenes) + 1}",
                "first_speaker": first,
                "display_script": lines,
                "haru_cues": {
                    "situation_a": sit_a,
                    "situation_b": sit_b,
                },
            },
            len(scenes),
        )
        seen_ids.add(norm["scene_id"])
        scenes.append(norm)

    if not scenes:
        raise H3Error("No valid scenes were found in the reply.")

    title = " ".join(str(data.get("title") or "").split())[:160]
    return {"title": title, "scenes": scenes, "warnings": warnings}


def generate_script_scenes(
    topic_or_draft: str,
    *,
    input_mode: str = "topic",
    host_a: dict[str, Any] | None = None,
    host_b: dict[str, Any] | None = None,
    scene_count: int = 5,
    target_seconds: str = "10-15",
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> dict[str, Any]:
    """Run the built-in LLM planner and return parsed dual-layer `scenes[]`."""
    full_prompt = build_script_prompt(
        topic_or_draft,
        input_mode=input_mode,
        host_a=host_a,
        host_b=host_b,
        scene_count=scene_count,
        target_seconds=target_seconds,
    )
    user_part = full_prompt.split("\n\n---\n\n", 1)[-1]
    raw_reply, status = writer_common.write_prompt(
        prompt=user_part,
        request_text=user_part,
        backend=writer_backend,
        model=gemini_model,
        temporary_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        target="Podcast Script Planner",
        system_path=Path(__file__),
        media_values=(),
        context="",
        temperature=0.65,
        json_output=True,
        system_prompt_override=SCRIPT_SYSTEM_PROMPT,
    )
    if status.startswith("Prompt enhancement failed"):
        raise H3Error(status)
    parsed = parse_script_reply(
        raw_reply,
        host_a_name=(host_a or {}).get("name") or "Alex",
        host_b_name=(host_b or {}).get("name") or "Maya",
    )
    return {**parsed, "status": status}


def build_sfx_prompt(project: dict[str, Any]) -> str:
    """Build the copy-pasteable SFX planner prompt from aligned scene word transcripts."""
    scenes = project.get("scenes") or []
    if not scenes:
        raise H3Error("Create or plan scenes before proposing Track 3 SFX cues.")
    lines: list[str] = [f"Episode: {project.get('title') or 'Untitled Podcast'}", ""]
    for sc in scenes:
        sid = sc["scene_id"]
        lines.append(f"## {sid} — {sc.get('title') or sid}")
        words = sc.get("words") or []
        if words:
            tokens = [
                f"{w['id']}[{w['speaker']}@{w['start_ms']}-{w['end_ms']}ms]:{w['word']}"
                for w in words
            ]
            lines.append("Words: " + " ".join(tokens))
        else:
            for turn in sc.get("display_script") or []:
                lines.append(f"- {turn['speaker']}: {turn['text']}")
        lines.append("")
    user_block = "\n".join(lines).strip()
    return f"{SFX_SYSTEM_PROMPT}\n\n---\n\n{user_block}"


def parse_sfx_reply(raw_text: str, project: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Parse an LLM SFX reply into scene-keyed sparse SFX cues anchored to `(scene_id, anchor_word_id, offset_ms)`."""
    data = _extract_json_object(raw_text)
    raw_cues = data.get("sfx_cues")
    if not isinstance(raw_cues, list):
        raise H3Error('The SFX reply JSON must include an "sfx_cues" list.')

    scene_map = {sc["scene_id"]: sc for sc in (project.get("scenes") or [])}
    by_scene: dict[str, list[dict[str, Any]]] = {sid: [] for sid in scene_map}
    seen_per_scene: dict[str, set[str]] = {sid: set() for sid in scene_map}
    counter = 1
    for item in raw_cues:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("scene_id") or "").strip()
        if sid not in scene_map:
            continue
        prompt = " ".join(str(item.get("prompt") or "").split()).strip()
        if not prompt:
            continue
        sc = scene_map[sid]
        word_ids = {w["id"] for w in (sc.get("words") or [])}
        anchor_id = str(item.get("anchor_word_id") or "").strip()
        if word_ids and anchor_id not in word_ids:
            anchor_id = sc["words"][0]["id"]
        cue_id = str(item.get("cue_id") or f"sfx_{counter:02d}").strip()
        cue_id = re.sub(r"[^A-Za-z0-9_-]+", "_", cue_id).strip("_-") or f"sfx_{counter:02d}"
        while cue_id in seen_per_scene[sid]:
            counter += 1
            cue_id = f"sfx_{counter:02d}"
        seen_per_scene[sid].add(cue_id)
        counter += 1
        gain = float(item.get("gain_db") if item.get("gain_db") is not None else -10.0)
        gain = max(SFX_GAIN_RANGE_DB[0], min(SFX_GAIN_RANGE_DB[1], gain))
        dur = max(0.4, min(6.0, float(item.get("duration_s") or 1.8)))
        offset = int(round(float(item.get("offset_ms") or 0)))
        by_scene[sid].append({
            "cue_id": cue_id,
            "anchor_word_id": anchor_id,
            "offset_ms": offset,
            "prompt": prompt,
            "duration_s": round(dur, 2),
            "gain_db": round(gain, 1),
            "muted": False,
            "file": f"scenes/{sid}/{cue_id}.wav",
        })
    return by_scene


def propose_sfx_cues(
    project: dict[str, Any],
    *,
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> dict[str, Any]:
    """Use the built-in LLM to propose sparse scene-relative SFX cues."""
    full_prompt = build_sfx_prompt(project)
    user_part = full_prompt.split("\n\n---\n\n", 1)[-1]
    raw_reply, status = writer_common.write_prompt(
        prompt=user_part,
        request_text=user_part,
        backend=writer_backend,
        model=gemini_model,
        temporary_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        target="Podcast SFX Planner",
        system_path=Path(__file__),
        media_values=(),
        context="",
        temperature=0.5,
        json_output=True,
        system_prompt_override=SFX_SYSTEM_PROMPT,
    )
    if status.startswith("Prompt enhancement failed"):
        raise H3Error(status)
    by_scene = parse_sfx_reply(raw_reply, project)
    total = sum(len(v) for v in by_scene.values())
    return {"by_scene": by_scene, "count": total, "status": status}
