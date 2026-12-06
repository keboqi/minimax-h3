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

from .schema import (
    DEFAULT_SCENE_DURATION_S,
    PODCAST_LANGUAGES,
    SCENE_DURATION_RANGE_S,
    SFX_GAIN_RANGE_DB,
    normalize_language_code,
    normalize_scene,
)

_VOICE_SEX_RE = re.compile(
    r"\b(?:fe)?male\b|\bwom[ae]n\b|\bm[ae]n\b|\bgirl|\bboy|\bfeminine\b|\bmasculine\b"
    r"|\bandrogynous\b|\bgender-neutral\b|[男女]",
    re.IGNORECASE,
)
_PREVIEW_CONTROL_RE = re.compile(r"[<>\[\]{}]")

SCRIPT_SYSTEM_PROMPT = """You are a senior conversational podcast showrunner and Haru full-duplex audio director.

Your job is to turn either a rough topic prompt or a full draft manuscript into a full-length, natural two-host conversational podcast episode:
1. Rich host personas + Soundstage voice design briefs (`speakers.host_a` and `speakers.host_b`) so the user can synthesize distinct studio voices directly in Step 2 AND condition Haru with deep, lifelike character cards.
2. An ordered list of full conversational podcast chapters (`scenes[]`), each running for a configured time window (typically 45–120 seconds per chapter) where the two hosts talk organically instead of reading clipped 2-line snippets.

CRITICAL PERSONA & VOICE DESIGN GUIDELINES:
For BOTH `host_a` and `host_b` inside `speakers`, emit:
- `name`: Canonical short host name (1–40 chars, matching the episode's language and topic).
- `gender`: Short vocal register tag (e.g., "Warm baritone", "Bright mezzo-soprano").
- `speaking_style`: A RICH 3-to-5-sentence Haru character persona written in the episode's language (describing their background/role, vocal rhythm, curiosity, humor, how they interrupt or react to ideas, and how they contrast with their co-host).
- `backchannels`: 2–5 short natural listener interjections in the episode's language (e.g., ["right", "mm-hmm", "interesting"] or ["对", "真的吗", "确实"]).
- `voice_description`: ALWAYS written in English, self-contained, and ALWAYS starting with one of: "A male voice:", "A female voice:", "A girl's voice:", "A boy's voice:", or "An androgynous voice:" (voice design models cannot infer sex from a role alone). Follow with perceived age range, pitch/register, distinctive timbre/resonance, articulation, natural pacing, accent if justified, and baseline temperament. Contrast Host A and Host B through timbre, pitch, and rhythm so they stay unmistakably distinct in overlap. Describe audible traits only (never clothing or appearance) and end with "Clean dry studio speech, no music or noise."
- `preview_text`: Two to four complete, calm spoken sentences in the episode's language, roughly 10–20 seconds aloud (~30–50 English words or ~50–90 Chinese characters), in that host's everyday baseline voice at a steady volume and pace. This clip becomes both the Voice Design preview and Haru's acoustic reference anchor, so NEVER include shouting, whispering, crying, laughing, exclamation runs, speaker labels, brackets, XML tags, or stage directions (`<>[]{}`).

CRITICAL HARU CONVERSATIONAL BRIEF RULE:
Haru is a spontaneous full-duplex conversational model, NOT a literal word-for-word TTS reader. Its spoken dialogue is driven by rich character personas and per-chapter background briefs (`situation_a` and `situation_b`) over the chapter's time window (`target_duration_s`).
Therefore, for EVERY chapter in `scenes[]` you MUST emit:
1. `target_duration_s`: Integer target window in seconds (matching the requested chapter length, e.g. 60).
2. `display_script`: 3–6 concise outline beats / sample exchanges (`host_a` / `host_b`) showing the chapter's key talking points for UI review.
3. `haru_cues`: Rich paragraph-length `situation_a` and `situation_b` background & direction briefs written in the **EXACT SAME LANGUAGE as `display_script`** (never mix English cues with a Chinese episode or vice versa), with NO technical jargon like "frame 0":
   - Shared chapter background facts, concrete examples, numbers, or stories so both hosts stay deeply informed and never run out of things to say during the time window.
   - Each host's specific viewpoint, curiosity, follow-up angles, and emotional arc (who kicks off the chapter via `first_speaker`, how the co-host reacts, and how they build momentum together).

Respond with ONLY valid JSON (no markdown commentary outside the JSON) matching this exact schema:
{
  "title": "Short Episode Title",
  "speakers": {
    "host_a": {
      "name": "Alex",
      "gender": "Warm baritone",
      "speaking_style": "Alex is in his early thirties and hosts a weekly deep-dive tech podcast. He speaks in a warm, grounded voice with an easygoing studio rhythm. Curious and friendly—he loves asking how engineering ideas actually work in practice, uses vivid everyday analogies, and laughs easily when teased.",
      "backchannels": ["right", "mm-hmm", "interesting"],
      "voice_description": "A male voice: early thirties, warm baritone with close-mic studio presence, clear articulation, steady conversational pacing, and an inquisitive, approachable tone. Clean dry studio speech, no music or noise.",
      "preview_text": "Welcome back to the studio. Today we are unpacking how sparse audio models keep latency low on a single workstation. Most people assume big parameter counts slow everything down, so let us look closely at what happens under the hood."
    },
    "host_b": {
      "name": "Maya",
      "gender": "Bright mezzo-soprano",
      "speaking_style": "Maya is in her late twenties and builds real-time speech systems. She speaks at a lively, crisp pace and gets visibly animated when breaking down clever architecture details. Quick-witted and candid—she jumps in with spontaneous reactions, pushes back playfully on hype, and grounds claims in real hardware numbers.",
      "backchannels": ["haha", "wait, really?", "totally"],
      "voice_description": "A female voice: late twenties, bright clear mezzo-soprano with crisp consonants, lively conversational rhythm, and sharp, warm analytical energy. Clean dry studio speech, no music or noise.",
      "preview_text": "It comes down to how many weights actually fire on each frame. When only ten billion parameters activate per step, live full-duplex conversation runs smoothly without dropping beats. Keeping both hosts on isolated stems makes every reaction crystal clear."
    }
  },
  "scenes": [
    {
      "scene_id": "sc_01",
      "title": "Cold Open & Core Hook",
      "target_duration_s": 60,
      "first_speaker": "host_a",
      "display_script": [
        {"speaker": "host_a", "text": "..."},
        {"speaker": "host_b", "text": "..."}
      ],
      "haru_cues": {
        "situation_a": "Shared background facts and concrete examples for this chapter, plus Alex's opening question, viewpoint, and follow-up curiosities...",
        "situation_b": "Shared background facts and concrete examples for this chapter, plus Maya's reactive stance, concrete stories, and banter with Alex..."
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


def _parse_target_duration_s(raw: Any, default: int = DEFAULT_SCENE_DURATION_S) -> int:
    text = str(raw or "").strip()
    if not text:
        return default
    nums = re.findall(r"\d+", text)
    if not nums:
        return default
    val = int(round(sum(int(n) for n in nums[:2]) / min(2, len(nums))))
    return max(SCENE_DURATION_RANGE_S[0], min(SCENE_DURATION_RANGE_S[1], val))


def build_script_prompt(
    topic_or_draft: str,
    *,
    input_mode: str = "topic",
    host_a: dict[str, Any] | None = None,
    host_b: dict[str, Any] | None = None,
    scene_count: int = 4,
    target_seconds: str | int = DEFAULT_SCENE_DURATION_S,
    language: str = "auto",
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
    bound_a = bool(str(a.get("preset_id") or "").strip())
    bound_b = bool(str(b.get("preset_id") or "").strip())
    note_a = " (saved voice preset already bound — keep this host name)" if bound_a else " (needs Voice Design — tailor name, persona, voice_description, and preview_text to fit the topic)"
    note_b = " (saved voice preset already bound — keep this host name)" if bound_b else " (needs Voice Design — tailor name, persona, voice_description, and preview_text to fit the topic)"
    count = max(1, min(30, int(scene_count or 4)))
    dur_s = _parse_target_duration_s(target_seconds, DEFAULT_SCENE_DURATION_S)
    lang_code = normalize_language_code(language, allow_auto=True)
    lang_labels = dict(PODCAST_LANGUAGES)
    if lang_code in lang_labels:
        lang_line = (
            f"Target spoken language: {lang_labels[lang_code]} (`{lang_code}`). "
            f"Write ALL host names, `speaking_style` personas, `backchannels`, `preview_text`, chapter titles, "
            f"`display_script`, and `haru_cues` (`situation_a`, `situation_b`) STRICTLY in {lang_labels[lang_code]} — "
            "do NOT mix in other languages. Keep ONLY `voice_description` in English for Voice Design.\n\n"
        )
    else:
        lang_line = (
            "Language: Match the language of the source material below for title, persona (`speaking_style`), "
            "chapters (`display_script`, `situation_a`, `situation_b`), backchannels, and `preview_text`; "
            "keep `voice_description` in English.\n\n"
        )
    mode_label = "FULL DRAFT MANUSCRIPT (organize into full conversational podcast chapters)" if input_mode == "draft" else "TOPIC PROMPT (write an original full-length conversational podcast)"
    user_block = (
        f"Mode: {mode_label}\n"
        f"Target structure: {count} conversational chapters, ~{dur_s} seconds each (`target_duration_s`: {dur_s}). Give each chapter rich background facts and talking angles so both hosts can talk organically for the full {dur_s}-second window.\n"
        f"Host A (`host_a`): {name_a} — {style_a}{note_a}\n"
        f"Host B (`host_b`): {name_b} — {style_b}{note_b}\n"
        f"{lang_line}"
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


def _parse_speaker_guidelines(
    raw_speakers: Any,
    *,
    warnings: list[str],
) -> dict[str, dict[str, Any]]:
    """Extract optional Soundstage-style voice design briefs for `host_a` and `host_b`."""
    entries: dict[str, dict[str, Any]] = {}
    if isinstance(raw_speakers, dict):
        for role in ("host_a", "host_b"):
            candidate = raw_speakers.get(role)
            if isinstance(candidate, dict):
                entries[role] = candidate
        if not entries:
            # Accept aliases like speaker_a / speaker_b or a / b.
            for key, val in raw_speakers.items():
                if not isinstance(val, dict):
                    continue
                low = str(key).strip().lower()
                if low in {"a", "speaker_a", "speaker a", "host a"} and "host_a" not in entries:
                    entries["host_a"] = val
                elif low in {"b", "speaker_b", "speaker b", "host b"} and "host_b" not in entries:
                    entries["host_b"] = val
    elif isinstance(raw_speakers, list):
        dict_items = [item for item in raw_speakers if isinstance(item, dict)]
        for idx, item in enumerate(dict_items[:2]):
            raw_role = str(item.get("role") or item.get("id") or "").strip().lower()
            if raw_role in {"host_a", "host_b"}:
                role = raw_role
            elif raw_role in {"a", "speaker_a", "0"}:
                role = "host_a"
            elif raw_role in {"b", "speaker_b", "1"}:
                role = "host_b"
            else:
                role = "host_a" if idx == 0 else "host_b"
            if role not in entries:
                entries[role] = item

    parsed: dict[str, dict[str, Any]] = {}
    for role, item in entries.items():
        clean: dict[str, Any] = {}
        name = " ".join(str(item.get("name") or "").split()).strip()[:60]
        if name:
            clean["name"] = name
        gender = " ".join(str(item.get("gender") or "").split()).strip()[:80]
        if gender:
            clean["gender"] = gender
        style = " ".join(str(item.get("speaking_style") or item.get("persona") or item.get("style") or "").split()).strip()[:1500]
        if style:
            clean["speaking_style"] = style
        raw_desc = str(item.get("voice_description") or item.get("description") or "").strip()
        desc = " ".join(raw_desc.split())[:2000]
        if desc:
            clean["voice_description"] = desc
            if not _VOICE_SEX_RE.search(desc):
                label = name or ("Host A" if role == "host_a" else "Host B")
                warnings.append(
                    f"Voice description for {label} does not explicitly say male or female; "
                    "add it in Step 2 before generating voices."
                )
        raw_preview = str(item.get("preview_text") or item.get("sample_text") or item.get("preview") or "").strip()
        if raw_preview:
            preview = " ".join(_PREVIEW_CONTROL_RE.sub("", raw_preview).split())[:1000]
            if preview:
                clean["preview_text"] = preview
        bc = item.get("backchannels")
        if isinstance(bc, str):
            bc_list = [part.strip() for part in bc.split(",") if part.strip()][:12]
            if bc_list:
                clean["backchannels"] = bc_list
        elif isinstance(bc, list):
            bc_list = [str(part).strip() for part in bc if str(part).strip()][:12]
            if bc_list:
                clean["backchannels"] = bc_list
        lang = str(item.get("voice_language") or item.get("language") or "").strip()[:40]
        if lang:
            clean["voice_language"] = lang
        if clean:
            parsed[role] = clean
    return parsed


def parse_script_reply(
    raw_text: str,
    *,
    host_a_name: str = "Alex",
    host_b_name: str = "Maya",
    default_duration_s: int = DEFAULT_SCENE_DURATION_S,
) -> dict[str, Any]:
    """Parse an LLM reply (built-in or pasted) into validated dual-layer `scenes[]` and speaker voice guidelines."""
    data = _extract_json_object(raw_text)
    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise H3Error('The reply JSON must include a non-empty "scenes" list.')

    scenes: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    warnings: list[str] = []
    parsed_speakers = _parse_speaker_guidelines(data.get("speakers"), warnings=warnings)
    effective_a = str(parsed_speakers.get("host_a", {}).get("name") or host_a_name)
    effective_b = str(parsed_speakers.get("host_b", {}).get("name") or host_b_name)

    for idx, item in enumerate(raw_scenes):
        if not isinstance(item, dict):
            continue
        lines_in = item.get("display_script") or item.get("lines") or []
        lines: list[dict[str, str]] = []
        if isinstance(lines_in, list):
            for ln in lines_in:
                if isinstance(ln, dict):
                    spk = _speaker_key(ln.get("speaker"), effective_a, effective_b)
                    txt = " ".join(str(ln.get("text") or "").split()).strip()
                    if txt:
                        lines.append({"speaker": spk, "text": txt})
                elif isinstance(ln, str) and ":" in ln:
                    who, txt = ln.split(":", 1)
                    txt = " ".join(txt.split()).strip()
                    if txt:
                        lines.append({"speaker": _speaker_key(who, effective_a, effective_b), "text": txt})

        cues = item.get("haru_cues") if isinstance(item.get("haru_cues"), dict) else {}
        sit_a = str(cues.get("situation_a") or item.get("situation_a") or "").strip()
        sit_b = str(cues.get("situation_b") or item.get("situation_b") or "").strip()
        dur_s = _parse_target_duration_s(item.get("target_duration_s"), default_duration_s)

        first = _speaker_key(
            item.get("first_speaker") or (lines[0]["speaker"] if lines else "host_a"),
            effective_a,
            effective_b,
        )

        # Synthesize sensible fallback Haru cues if an external LLM only provided display_script.
        if not sit_a or not sit_b:
            a_summary = " ".join(turn["text"] for turn in lines if turn["speaker"] == "host_a")
            b_summary = " ".join(turn["text"] for turn in lines if turn["speaker"] == "host_b")
            if not sit_a:
                if first == "host_a":
                    sit_a = f"Open this scene warmly as {effective_a}. Land this point: {a_summary or 'kick off the beat.'}"
                else:
                    sit_a = f"Listen to {effective_b}'s opener first, react naturally, then deliver: {a_summary or 'your response.'}"
            if not sit_b:
                if first == "host_b":
                    sit_b = f"Open this scene directly as {effective_b}. Land this point: {b_summary or 'kick off the beat.'}"
                else:
                    sit_b = f"Listen to {effective_a}'s opener first, offer a brief backchannel, then deliver: {b_summary or 'your response.'}"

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
                "language": item.get("language") or "",
                "target_duration_s": dur_s,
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
    return {"title": title, "speakers": parsed_speakers, "scenes": scenes, "warnings": warnings}


def _request_plan(
    full_prompt: str,
    *,
    target: str,
    system_prompt: str,
    temperature: float,
    writer_backend: str,
    gemini_model: str,
    gemini_api_key: str,
    openai_model: str,
    openai_api_key: str,
    openai_base_url: str,
) -> tuple[str, str]:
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
        target=target,
        system_path=Path(__file__),
        media_values=(),
        context="",
        temperature=temperature,
        json_output=True,
        system_prompt_override=system_prompt,
    )
    if status.startswith("Prompt enhancement failed"):
        raise H3Error(status)
    return raw_reply, status


def generate_script_scenes(
    topic_or_draft: str,
    *,
    input_mode: str = "topic",
    host_a: dict[str, Any] | None = None,
    host_b: dict[str, Any] | None = None,
    scene_count: int = 4,
    target_seconds: str | int = DEFAULT_SCENE_DURATION_S,
    language: str = "auto",
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> dict[str, Any]:
    """Run the built-in LLM planner and return parsed podcast chapters + speaker personas."""
    dur_s = _parse_target_duration_s(target_seconds, DEFAULT_SCENE_DURATION_S)
    full_prompt = build_script_prompt(
        topic_or_draft,
        input_mode=input_mode,
        host_a=host_a,
        host_b=host_b,
        scene_count=scene_count,
        target_seconds=dur_s,
        language=language,
    )
    raw_reply, status = _request_plan(
        full_prompt,
        target="Podcast Script Planner",
        system_prompt=SCRIPT_SYSTEM_PROMPT,
        temperature=0.65,
        writer_backend=writer_backend,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
    )
    parsed = parse_script_reply(
        raw_reply,
        host_a_name=(host_a or {}).get("name") or "Alex",
        host_b_name=(host_b or {}).get("name") or "Maya",
        default_duration_s=dur_s,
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
    raw_reply, status = _request_plan(
        full_prompt,
        target="Podcast SFX Planner",
        system_prompt=SFX_SYSTEM_PROMPT,
        temperature=0.5,
        writer_backend=writer_backend,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
    )
    by_scene = parse_sfx_reply(raw_reply, project)
    total = sum(len(v) for v in by_scene.values())
    return {"by_scene": by_scene, "count": total, "status": status}


# ---------------------------------------------------------------------------
# Live Studio Scenario Generator (Built-in LLM + Copy Prompt / Paste Parse)
# ---------------------------------------------------------------------------

LIVE_SCENARIO_SYSTEM_PROMPT = """You are a creative showrunner designing a real-time improvised two-host audio conversation scenario for Haru, a full-duplex conversational speech model.

Given a user's topic idea, optional persona notes, and optional background info, craft a rich, vivid, fun-to-listen scenario preset that makes two speakers riff naturally for minutes without running out of material.

RULES:
- Write `name`, `topic`, `background`, `persona_a`, `persona_b`, and `twist` STRICTLY in the target language (never mix languages).
- `background` should include concrete shared facts, setting, stakes, or witty details both speakers know so they can improvise deeply.
- `persona_a` and `persona_b` should each be 3–4 vivid sentences describing personality, viewpoint, speaking rhythm, humor, and how they contrast or banter with the other host.
- `twist` should be one optional mid-conversation producer curveball the user can trigger later while listening live.
- `first_speaker` must be `"host_a"` or `"host_b"`.
- `language` must be one of: `"en"`, `"zh"`, `"ja"`, `"ko"`, `"es"`, `"fr"`, `"de"`, `"pt"`, `"ru"`.

Respond with ONLY valid JSON (no markdown commentary outside JSON) matching this schema:
{
  "name": "Short Scenario Preset Title",
  "language": "en",
  "topic": "Clear, engaging discussion topic",
  "background": "Rich shared setting, concrete facts, stakes, and context both hosts know...",
  "persona_a": "3–4 sentences describing Host A's persona, speaking rhythm, angle, and banter style...",
  "persona_b": "3–4 sentences describing Host B's contrasting persona, speaking rhythm, humor, and style...",
  "twist": "An optional surprising mid-conversation plot twist or producer cue...",
  "first_speaker": "host_a"
}"""


def build_live_scenario_prompt(
    topic_idea: str,
    *,
    persona_hint: str = "",
    background_hint: str = "",
    language: str = "auto",
    host_a_name: str = "Alex",
    host_b_name: str = "Maya",
) -> str:
    """Build a copy-pasteable or built-in LLM prompt that generates a complete Live Studio scenario preset."""
    idea = str(topic_idea or "").strip()
    if not idea:
        raise H3Error("Describe a topic or premise before generating a Live Studio scenario.")
    lang_code = normalize_language_code(language, allow_auto=True)
    lang_labels = dict(PODCAST_LANGUAGES)
    if lang_code in lang_labels:
        lang_line = f"Target language: {lang_labels[lang_code]} (`{lang_code}`). Write EVERY field strictly in {lang_labels[lang_code]}."
    else:
        lang_line = "Target language: Match the language of the user's topic/persona notes below and set `language` to its 2-letter code (`en`, `zh`, `ja`, `ko`, `es`, `fr`, `de`, `pt`, `ru`)."

    parts = [
        f"Host names: Host A is {host_a_name or 'Alex'}, Host B is {host_b_name or 'Maya'}.",
        lang_line,
        f"Topic / premise:\n{idea}",
    ]
    if str(persona_hint or "").strip():
        parts.append(f"Persona direction from user:\n{str(persona_hint).strip()}")
    if str(background_hint or "").strip():
        parts.append(f"Optional background information / facts from user:\n{str(background_hint).strip()}")
    user_block = "\n\n".join(parts)
    return f"{LIVE_SCENARIO_SYSTEM_PROMPT}\n\n---\n\n{user_block}"


def parse_live_scenario_reply(
    raw_text: str,
    *,
    fallback_language: str = "auto",
    host_a_name: str = "Alex",
    host_b_name: str = "Maya",
) -> dict[str, Any]:
    """Parse an LLM JSON reply into a normalized Live Studio scenario payload (ready for `LiveScenarioStore.create`)."""
    data = _extract_json_object(raw_text)
    topic = str(data.get("topic") or "").strip()
    background = str(data.get("background") or "").strip()
    persona_a = str(data.get("persona_a") or "").strip()
    persona_b = str(data.get("persona_b") or "").strip()
    if not topic and not background:
        raise H3Error('The scenario JSON must include at least a "topic" or "background" field.')

    first = _speaker_key(data.get("first_speaker") or "host_a", host_a_name, host_b_name)
    raw_lang = str(data.get("language") or "").strip()
    lang = normalize_language_code(raw_lang, allow_auto=False, allow_inherit=True)
    if not lang:
        fb = normalize_language_code(fallback_language, allow_auto=True)
        if fb != "auto":
            lang = fb
        else:
            from .speakers import detect_language_code

            lang = detect_language_code(f"{topic}\n{background}\n{persona_a}\n{persona_b}")
    name = " ".join(str(data.get("name") or topic or "AI Live Scenario").split())[:120]
    return {
        "name": name,
        "language": lang,
        "topic": topic[:400],
        "background": background[:3000],
        "persona_a": persona_a[:1500],
        "persona_b": persona_b[:1500],
        "twist": str(data.get("twist") or "").strip()[:500],
        "first_speaker": first,
    }


def generate_live_scenario(
    topic_idea: str,
    *,
    persona_hint: str = "",
    background_hint: str = "",
    language: str = "auto",
    host_a_name: str = "Alex",
    host_b_name: str = "Maya",
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> dict[str, Any]:
    """Generate a rich Live Studio scenario preset via the built-in LLM (Gemini / OpenAI-compatible)."""
    full_prompt = build_live_scenario_prompt(
        topic_idea,
        persona_hint=persona_hint,
        background_hint=background_hint,
        language=language,
        host_a_name=host_a_name,
        host_b_name=host_b_name,
    )
    raw_reply, status = _request_plan(
        full_prompt,
        target="Live Studio Scenario Generator",
        system_prompt=LIVE_SCENARIO_SYSTEM_PROMPT,
        temperature=0.75,
        writer_backend=writer_backend,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
    )
    parsed = parse_live_scenario_reply(
        raw_reply,
        fallback_language=language,
        host_a_name=host_a_name,
        host_b_name=host_b_name,
    )
    parsed["status"] = status
    return parsed
