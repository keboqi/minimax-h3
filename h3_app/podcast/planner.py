"""Podcast Script Planner & Scene-Relative SFX Planner with Built-in LLM and Copy-Prompt / Paste-Parse."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL
from h3_app.errors import H3Error
from h3_app.llm import repair_json, strip_code_fence
from h3_app.prompt_writers import common as writer_common

from .schema import (
    DEFAULT_SCENE_DURATION_S,
    PODCAST_LANGUAGE_LABELS,
    SCENE_DURATION_RANGE_S,
    SFX_GAIN_RANGE_DB,
    SFX_ROLES,
    next_scene_id,
    normalize_language_code,
    normalize_scene,
)
from . import sfx_policy

_VOICE_SEX_RE = re.compile(
    r"\b(?:fe)?male\b|\bwom[ae]n\b|\bm[ae]n\b|\bgirl|\bboy|\bfeminine\b|\bmasculine\b"
    r"|\bandrogynous\b|\bgender-neutral\b|[男女]",
    re.IGNORECASE,
)
_PREVIEW_CONTROL_RE = re.compile(r"[<>\[\]{}]")

SCRIPT_SYSTEM_PROMPT = """You are a senior conversational podcast showrunner and Haru full-duplex audio director.

Haru is an improvisational full-duplex speech model—NOT a teleprompter TTS reader. It performs best when steered by three clean, non-redundant pillars:
1. **Persona & Relationship** (`speakers.host_a`, `speakers.host_b`, `relationship`): vivid contrast in viewpoint, rhythm, and humor so the hosts create real chemistry instead of polite agreement.
2. **Background Info** (`haru_cues.background` + brief per-host `situation_a` / `situation_b` angles): concrete shared facts, numbers, and examples written ONCE in `background`, plus each host's short distinct angle/stance (1–2 sentences) in `situation_a` / `situation_b`—NEVER duplicate the same facts twice or retell the beat list as prose.
3. **Ordered Beats** (`display_script`): a sparse, punchy sequence of high-signal talking points (questions, stats, analogies, counterpoints, or payoffs) sized strictly to `target_duration_s`.

CRITICAL PERSONA & VOICE DESIGN GUIDELINES:
Emit top-level `relationship` (1 vivid sentence in the episode's language capturing how Host A and Host B play off each other).
For BOTH `host_a` and `host_b` inside `speakers`, emit:
- `name`: Canonical short host name (1–40 chars, matching the episode's language and topic).
- `gender`: Short vocal register tag (e.g., "Warm baritone", "Bright mezzo-soprano").
- `speaking_style`: A crisp 2-to-4-sentence Haru character persona in the episode's language (background/role, vocal rhythm, curiosity or skepticism, humor, and how they challenge or tease their co-host). NEVER include quoted spoken dialogue, sample lines, or verbatim catchphrases—describe traits and demeanor only, because Haru will repeatedly parrot quoted lines across chapters.
- `backchannels`: 2–3 short natural listener interjections in the episode's language for balanced backchannel frequency (use 4 only for a deliberately very reactive host).
- `voice_description`: ALWAYS written in English, self-contained, and ALWAYS starting with one of: "A male voice:", "A female voice:", "A girl's voice:", "A boy's voice:", or "An androgynous voice:". Contrast Host A and Host B clearly in pitch, timbre, and rhythm so they stay unmistakably distinct in overlap. End with "Clean dry studio speech, no music or noise."
- `preview_text`: Two to four complete, calm spoken sentences in the episode's language (~10–20 s aloud; ~30–50 English words or ~50–90 Chinese characters). NEVER include shouting, whispering, laughing, speaker labels, brackets, XML tags, or stage directions (`<>[]{}`).

CRITICAL BEAT-DRIVEN HARU DIRECTION RULE:
Our compiler merges `haru_cues` + ordered `display_script` beats + chapter continuity automatically into Haru's `[Situation]` card—so keep each field crisp and non-repetitive!
For EVERY chapter in `scenes[]` emit:
1. `target_duration_s`: Integer target window in seconds (matching the requested chapter length).
2. `first_speaker`: `"host_a"` or `"host_b"` — MUST match the speaker of beat 1 in `display_script`.
3. `display_script`: An ORDERED, SPARSE beat sheet sized strictly to `target_duration_s` (in live full-duplex audio each beat needs ~30 seconds of natural back-and-forth — i.e., **2 beats per 60 s**, **4 beats = 120 s**, **6 beats = 180 s**):
   - STRICT BEAT BUDGET BY SCENE DURATION (~30 s per beat; never exceed the max):
     * 20–75 s (e.g., 45–60 s): 2 beats (max 2)
     * 76–105 s (e.g., 90 s): 2–3 beats (max 3)
     * 106–135 s (e.g., 120 s): 3–4 beats (max 4)
     * 136–165 s (e.g., 150 s): 4–5 beats (max 5)
     * 166–195 s (e.g., 180 s): 5–6 beats (max 6)
     * 196–225 s (e.g., 210 s): 6–7 beats (max 7)
     * 226–255 s (e.g., 240 s): 7–8 beats (max 8)
     * 256–300 s (e.g., 270–300 s): 8–10 beats (max 10)
   - Write each beat as a concise talking-point note (8–20 words: concrete claim, question, stat, story hook, or punchline—NOT a stiff verbatim teleprompter line) with `speaker`, REQUIRED crisp `cue` (3–8 word high-level intent used to align the partner without spoiling your reveal), and `text`—never filler agreement or micro-dialogue.
   - Single-source-of-truth rule: put shared context facts in `haru_cues.background` OR inside the beat that reveals them—never duplicate the same numbers/facts across `background`, `situation_a`/`situation_b`, and `display_script`.
   - CRITICAL CLOSING BEAT RULE: The FINAL beat of EVERY chapter MUST be a resolved declarative takeaway or bridge/segue (final chapter: warm complete sign-off)—never an open-ended question.
4. `haru_cues` (written in the **EXACT SAME LANGUAGE as `display_script`**, NO technical jargon like "frame 0", NO boilerplate like "do not re-introduce the show"):
   - `background`: 2–3 sentences of concrete shared facts, numbers, examples, or stakes both hosts know (single source of truth).
   - `situation_a`: 1–2 concise sentences describing Host A's specific angle, skepticism, or focus in this chapter.
   - `situation_b`: 1–2 concise sentences describing Host B's contrasting angle, evidence, or playful counter-stance in this chapter.

Respond with ONLY valid JSON (no markdown commentary outside the JSON) matching this exact schema:
{
  "title": "Short Episode Title",
  "relationship": "Alex and Maya are longtime tech-podcast co-hosts and friendly rivals—Alex tests claims with everyday analogies while Maya backs her enthusiasm with real systems numbers.",
  "speakers": {
    "host_a": {
      "name": "Alex",
      "gender": "Warm baritone",
      "speaking_style": "Alex is in his early thirties and hosts a weekly deep-dive tech podcast. He speaks in a warm, grounded voice with an easygoing studio rhythm, pushes back when jargon gets hand-wavy, uses vivid everyday analogies, and laughs easily when teased.",
      "backchannels": ["right", "mm-hmm", "interesting"],
      "voice_description": "A male voice: early thirties, warm baritone with close-mic studio presence, clear articulation, steady conversational pacing, and an inquisitive, approachable tone. Clean dry studio speech, no music or noise.",
      "preview_text": "Welcome back to the studio. Today we are unpacking how sparse audio models keep latency low on a single workstation. Most people assume big parameter counts slow everything down, so let us look closely at what happens under the hood."
    },
    "host_b": {
      "name": "Maya",
      "gender": "Bright mezzo-soprano",
      "speaking_style": "Maya is in her late twenties and builds real-time speech systems. She speaks at a lively, crisp pace, jumps in with spontaneous reactions, challenges hype with real hardware numbers, and teases Alex playfully.",
      "backchannels": ["haha", "wait, really?", "totally"],
      "voice_description": "A female voice: late twenties, bright clear mezzo-soprano with crisp consonants, lively conversational rhythm, and sharp, warm analytical energy. Clean dry studio speech, no music or noise.",
      "preview_text": "It comes down to how many weights actually fire on each frame. When only ten billion parameters activate per step, live full-duplex conversation runs smoothly without dropping beats. Keeping both hosts on isolated stems makes every reaction crystal clear."
    }
  },
  "scenes": [
    {
      "scene_id": "sc_01",
      "title": "Cold Open & Core Hook",
      "target_duration_s": 120,
      "first_speaker": "host_a",
      "display_script": [
        {"speaker": "host_a", "cue": "Warm intro + skeptical hook", "text": "..."},
        {"speaker": "host_b", "cue": "Chuckle + 10B active MoE reveal", "text": "..."},
        {"speaker": "host_a", "cue": "Practical single-GPU challenge", "text": "..."},
        {"speaker": "host_b", "cue": "NVFP4 proof + bridge to Chapter 2", "text": "..."}
      ],
      "haru_cues": {
        "background": "Shared concrete facts, numbers, and examples both hosts know for this chapter...",
        "situation_a": "Alex's distinct angle, skepticism, and curiosity in this chapter...",
        "situation_b": "Maya's contrasting angle, concrete proof, and playful counter-stance..."
      }
    }
  ]
}"""


def estimate_prompt_tokens(text: str) -> int:
    """Fast heuristic token estimate (handles both Latin prose and CJK characters)."""
    s = str(text or "")
    if not s:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", s))
    non_cjk = max(0, len(s) - cjk)
    return max(1, int(round(cjk * 1.2 + non_cjk / 3.8)))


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
    repaired = repair_json(candidates[-1])
    if isinstance(repaired, dict):
        return repaired
    raise H3Error("Could not parse valid JSON from the model reply. Check that the reply contains a JSON object.")


def beat_budget_for_duration(duration_s: int) -> tuple[int, int]:
    """Return the recommended ``(min_beats, max_beats)`` budget (~30 s per beat; 2 beats per 60 s)."""
    dur = max(SCENE_DURATION_RANGE_S[0], min(SCENE_DURATION_RANGE_S[1], int(duration_s or DEFAULT_SCENE_DURATION_S)))
    if dur <= 75:
        return (2, 2)
    if dur <= 105:
        return (2, 3)
    if dur <= 135:
        return (3, 4)
    if dur <= 165:
        return (4, 5)
    if dur <= 195:
        return (5, 6)
    if dur <= 225:
        return (6, 7)
    if dur <= 255:
        return (7, 8)
    return (8, 10)


def _format_beat_budget(duration_s: int) -> str:
    lo, hi = beat_budget_for_duration(duration_s)
    span = f"{lo}" if lo == hi else f"{lo}–{hi}"
    return f"{span} beats (STRICT MAX {hi} beats for a {duration_s}s window)"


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
    if lang_code in PODCAST_LANGUAGE_LABELS:
        lang_label = PODCAST_LANGUAGE_LABELS[lang_code]
        lang_line = (
            f"Target spoken language: {lang_label} (`{lang_code}`). "
            f"Write ALL host names, `speaking_style` personas, `backchannels`, `preview_text`, chapter titles, "
            f"`display_script`, and `haru_cues` (`situation_a`, `situation_b`) STRICTLY in {lang_label} — "
            "do NOT mix in other languages. Keep ONLY `voice_description` in English for Voice Design.\n\n"
        )
    else:
        lang_line = (
            "Language: Match the language of the source material below for title, persona (`speaking_style`), "
            "chapters (`display_script`, `situation_a`, `situation_b`), backchannels, and `preview_text`; "
            "keep `voice_description` in English.\n\n"
        )
    beat_budget_desc = _format_beat_budget(dur_s)
    mode_label = "FULL DRAFT MANUSCRIPT (organize into full conversational podcast chapters)" if input_mode == "draft" else "TOPIC PROMPT (write an original full-length conversational podcast)"
    user_block = (
        f"Mode: {mode_label}\n"
        f"Target structure: {count} conversational chapters, ~{dur_s} seconds each (`target_duration_s`: {dur_s}). "
        f"Beat budget per chapter: {beat_budget_desc} — leave ~30s per beat (2 beats per 60s) for natural full-duplex banter and a clean closing landing; "
        f"do NOT pack extra micro-beats into `display_script` (put supporting facts in `haru_cues`).\n"
        f"Host A (`host_a`): {name_a} — {style_a}{note_a}\n"
        f"Host B (`host_b`): {name_b} — {style_b}{note_b}\n"
        f"{lang_line}"
        "SOURCE MATERIAL:\n"
        f"{source}"
    )
    return f"{SCRIPT_SYSTEM_PROMPT}\n\n---\n\n{user_block}"


def _speaker_key(raw: Any, name_a: str, name_b: str) -> str:
    token = str(raw or "").strip().lower()
    na = str(name_a or "").strip().lower()
    nb = str(name_b or "").strip().lower()
    if token in {"host_a", "a", "speaker_a", "speaker a", "host a"} or (na and token == na):
        return "host_a"
    if token in {"host_b", "b", "speaker_b", "speaker b", "host b"} or (nb and token == nb):
        return "host_b"
    if "host_a" in token or "speaker_a" in token or "host a" in token:
        return "host_a"
    if "host_b" in token or "speaker_b" in token or "host b" in token:
        return "host_b"
    if na and re.search(rf"(?<!\w){re.escape(na)}(?!\w)", token):
        return "host_a"
    if nb and re.search(rf"(?<!\w){re.escape(nb)}(?!\w)", token):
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
                cjk_chars = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", preview))
                latin_words = len(re.findall(r"[A-Za-z0-9]+", preview))
                if (cjk_chars > 0 and cjk_chars < 22) or (cjk_chars == 0 and latin_words < 14):
                    label = name or ("Host A" if role == "host_a" else "Host B")
                    warnings.append(
                        f"Preview speech for {label} may be shorter than Haru's 3 s reference minimum; "
                        "add a full 2–3 sentence sample in Step 2 before Voice Design."
                    )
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
                    cue_txt = " ".join(str(ln.get("cue") or ln.get("intent") or "").split()).strip()[:160]
                    if txt:
                        entry = {"speaker": spk, "text": txt}
                        if cue_txt:
                            entry["cue"] = cue_txt
                        lines.append(entry)
                elif isinstance(ln, str) and ":" in ln:
                    who, txt = ln.split(":", 1)
                    txt = " ".join(txt.split()).strip()
                    if txt:
                        lines.append({"speaker": _speaker_key(who, effective_a, effective_b), "text": txt})

        cues = item.get("haru_cues") if isinstance(item.get("haru_cues"), dict) else {}
        shared_bg = str(cues.get("background") or item.get("background") or "").strip()
        sit_a = str(cues.get("situation_a") or item.get("situation_a") or "").strip()
        sit_b = str(cues.get("situation_b") or item.get("situation_b") or "").strip()
        dur_s = _parse_target_duration_s(item.get("target_duration_s"), default_duration_s)

        raw_first = item.get("first_speaker")
        if raw_first:
            first = _speaker_key(raw_first, effective_a, effective_b)
            if lines and lines[0]["speaker"] != first:
                # Auto-align first_speaker to beat 1 so Haru's opening cue matches the ordered beat sheet.
                first = lines[0]["speaker"]
        else:
            first = lines[0]["speaker"] if lines else "host_a"

        speakers_in_beats = {ln["speaker"] for ln in lines}
        if len(lines) >= 2 and len(speakers_in_beats) == 1:
            warnings.append(
                f"Chapter {idx + 1} ({item.get('title') or f'sc_{idx + 1:02d}'}) only lists beats for one host; "
                "add contrasting beats for both hosts to avoid a one-sided monologue."
            )
        min_beats, max_beats = beat_budget_for_duration(dur_s)
        if len(lines) > max_beats:
            rec_range = f"{min_beats}" if min_beats == max_beats else f"{min_beats}–{max_beats}"
            rec_window_s = min(SCENE_DURATION_RANGE_S[1], len(lines) * 30)
            warnings.append(
                f"Chapter {idx + 1} ({item.get('title') or f'sc_{idx + 1:02d}'}) has {len(lines)} beats for a {dur_s}s window "
                f"(recommended {rec_range}, max {max_beats} at 2 beats/60s); merge tightly related beats or raise the chapter window to ~{rec_window_s}s so Haru can land the closing beat."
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

        if not lines and not (shared_bg or sit_a or sit_b):
            continue

        candidate_id = str(item.get("scene_id") or f"sc_{len(scenes) + 1:02d}").strip()
        if candidate_id in seen_ids:
            candidate_id = next_scene_id(seen_ids, start=len(scenes) + 1)
        haru_cues_out: dict[str, str] = {
            "situation_a": sit_a,
            "situation_b": sit_b,
        }
        if shared_bg:
            haru_cues_out["background"] = shared_bg
        norm = normalize_scene(
            {
                "scene_id": candidate_id,
                "order": len(scenes),
                "title": item.get("title") or f"Scene {len(scenes) + 1}",
                "language": item.get("language") or "",
                "target_duration_s": dur_s,
                "first_speaker": first,
                "display_script": lines,
                "haru_cues": haru_cues_out,
            },
            len(scenes),
        )
        seen_ids.add(norm["scene_id"])
        scenes.append(norm)

    if not scenes:
        raise H3Error("No valid scenes were found in the reply.")

    title = " ".join(str(data.get("title") or "").split())[:160]
    relationship = " ".join(str(data.get("relationship") or "").split())[:400]
    return {"title": title, "relationship": relationship, "speakers": parsed_speakers, "scenes": scenes, "warnings": warnings}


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


def _compact_scene_words_for_sfx(words: list[dict[str, Any]], *, gap_threshold_ms: int = 350, max_words_per_turn: int = 20) -> list[str]:
    """Compress word-level transcripts into speaker turns + real silence gaps + overlap bursts (~80% fewer LLM tokens).

    Each turn begins with `w_<id>[<speaker>@<start_ms>ms]: <text>` so the LLM has exact valid
    `anchor_word_id` targets at every turn onset, real silence gap, overlap burst, and scene end without
    paying per-word token overhead.
    """
    ordered = sorted(words, key=lambda w: (int(w.get("start_ms") or 0), 0 if w.get("speaker") == "host_a" else 1))
    if not ordered:
        return []

    # Pre-mark words that overlap with the opposite host (> 40 ms) to surface natural laughs/banter bursts.
    words_a = [w for w in ordered if w.get("speaker") == "host_a"]
    words_b = [w for w in ordered if w.get("speaker") == "host_b"]
    overlap_ids: set[str] = set()
    ia = ib = 0
    while ia < len(words_a) and ib < len(words_b):
        wa, wb = words_a[ia], words_b[ib]
        s_a, e_a = int(wa.get("start_ms") or 0), int(wa.get("end_ms") or 0)
        s_b, e_b = int(wb.get("start_ms") or 0), int(wb.get("end_ms") or 0)
        if min(e_a, e_b) > max(s_a, s_b) + 40:
            overlap_ids.add(str(wa.get("id") or ""))
            overlap_ids.add(str(wb.get("id") or ""))
        if e_a <= e_b:
            ia += 1
        else:
            ib += 1

    lines: list[str] = []
    bucket: list[dict[str, Any]] = []
    max_end_ms = 0

    def _flush() -> None:
        if not bucket:
            return
        first = bucket[0]
        body = " ".join(str(w.get("word") or "").strip() for w in bucket if str(w.get("word") or "").strip())
        has_ovl = any(str(w.get("id") or "") in overlap_ids for w in bucket)
        ovl_tag = " [OVERLAP]" if has_ovl else ""
        lines.append(f"{first['id']}[{first['speaker']}@{int(first['start_ms'])}ms]{ovl_tag}: {body}")

    for w in ordered:
        s_ms = int(w.get("start_ms") or 0)
        e_ms = int(w.get("end_ms") or (s_ms + 150))
        if bucket:
            gap_ms = s_ms - max_end_ms
            speaker_changed = w.get("speaker") != bucket[-1].get("speaker")
            too_long = len(bucket) >= max_words_per_turn
            if gap_ms >= gap_threshold_ms:
                _flush()
                bucket = []
                lines.append(f"[GAP {gap_ms}ms]")
            elif speaker_changed or too_long:
                _flush()
                bucket = []
        bucket.append(w)
        if e_ms > max_end_ms:
            max_end_ms = e_ms

    _flush()
    last = ordered[-1]
    lines.append(f"[END_ANCHOR: {last['id']}[{last['speaker']}@{int(last.get('end_ms') or last.get('start_ms') or 0)}ms]]")
    return lines


def _compact_vibe_summary(project: dict[str, Any]) -> str:
    """Build a short ~1-line episode vibe summary (topic + host contrast) without bloating SFX prompt tokens."""
    parts: list[str] = []
    topic = " ".join(str(project.get("topic_or_draft") or "").split()).strip()
    if topic:
        parts.append(topic[:150] + ("…" if len(topic) > 150 else ""))
    speakers = project.get("speakers") if isinstance(project.get("speakers"), dict) else {}
    host_notes: list[str] = []
    for role in ("host_a", "host_b"):
        spk = speakers.get(role) if isinstance(speakers.get(role), dict) else {}
        name = str(spk.get("name") or role).strip()
        style = " ".join(str(spk.get("speaking_style") or "").split()).strip()
        if style:
            first_sent = re.split(r"[.!?。！？]", style, maxsplit=1)[0].strip()
            host_notes.append(f"{name}: {first_sent[:65]}")
    if host_notes:
        parts.append(" | ".join(host_notes))
    return " — ".join(parts)[:280]


def build_sfx_prompt(
    project: dict[str, Any],
    *,
    scene_id: str | None = None,
    profile: str | None = None,
    level: str | None = None,
) -> str:
    """Build a content-adaptive, token-efficient SFX planner prompt grouped into turns, overlaps, and real gaps."""
    all_scenes = project.get("scenes") or []
    if not all_scenes:
        raise H3Error("Create or plan scenes before proposing Track 3 SFX cues.")
    target_scenes = [sc for sc in all_scenes if not scene_id or sc["scene_id"] == scene_id]
    if not target_scenes:
        raise H3Error(f'Scene "{scene_id}" was not found.')

    resolved = sfx_policy.resolve_sfx_settings(
        project,
        profile_override=profile,
        level_override=level,
        scene_count=len(target_scenes),
    )
    sys_prompt = sfx_policy.build_sfx_system_prompt(resolved)

    total_scenes = len(all_scenes)
    pos_map = {sc["scene_id"]: idx for idx, sc in enumerate(all_scenes)}
    budget = resolved["cue_budget"]
    lines: list[str] = [
        f"Episode: {project.get('title') or 'Untitled Podcast'} ({total_scenes} chapters) | "
        f"Style: {resolved['profile_short_label']} | SFX Level: {resolved['level_short_label']} "
        f"(target ~{budget['min']}–{budget['max']} cues)",
    ]
    vibe = _compact_vibe_summary(project)
    if vibe:
        lines.append(f"Context: {vibe}")
    lines.append("")

    for sc in target_scenes:
        sid = sc["scene_id"]
        idx = pos_map.get(sid, 0)
        if total_scenes == 1:
            pos_tag = "OPENING+CLOSING"
        elif idx == 0:
            pos_tag = "OPENING"
        elif idx == total_scenes - 1:
            pos_tag = "CLOSING"
        else:
            pos_tag = "MIDDLE"
        dur_s = round(int(sc.get("duration_samples") or 0) / 24000.0, 1) if sc.get("duration_samples") else sc.get("target_duration_s", 60)
        lines.append(f"## {sid} [{pos_tag} · {dur_s}s] — {sc.get('title') or sid}")
        words = sc.get("words") or []
        if words:
            beat_cues = [
                str(t.get("cue") or "").strip()
                for t in (sc.get("display_script") or [])
                if isinstance(t, dict) and str(t.get("cue") or "").strip()
            ]
            if beat_cues:
                lines.append(f"Beats: {' | '.join(beat_cues[:5])[:140]}")
            lines.extend(_compact_scene_words_for_sfx(words))
        else:
            for b_idx, turn in enumerate(sc.get("display_script") or []):
                cue_note = f" ({turn['cue']})" if turn.get("cue") else ""
                lines.append(f"b_{b_idx}[{turn['speaker']}]{cue_note}: {turn['text']}")
        lines.append("")
    user_block = "\n".join(lines).strip()
    return f"{sys_prompt}\n\n---\n\n{user_block}"


def parse_sfx_reply_with_meta(raw_text: str, project: dict[str, Any]) -> dict[str, Any]:
    """Parse an LLM SFX reply into scene-keyed cues plus optional `sound_identity` metadata."""
    data = _extract_json_object(raw_text)
    raw_cues = data.get("sfx_cues")
    if not isinstance(raw_cues, list):
        raise H3Error('The SFX reply JSON must include an "sfx_cues" list.')

    raw_ident = data.get("sound_identity") if isinstance(data.get("sound_identity"), dict) else None
    sound_identity: dict[str, Any] | None = None
    if raw_ident:
        ident_out: dict[str, Any] = {}
        if raw_ident.get("profile"):
            ident_out["profile"] = sfx_policy.normalize_sfx_profile(raw_ident.get("profile"), allow_auto=False)
        if raw_ident.get("level"):
            ident_out["level"] = sfx_policy.normalize_sfx_level(raw_ident.get("level"), allow_auto=False)
        if raw_ident.get("mood"):
            ident_out["mood"] = " ".join(str(raw_ident.get("mood") or "").split())[:120]
        if raw_ident.get("palette"):
            ident_out["palette"] = " ".join(str(raw_ident.get("palette") or "").split())[:300]
        if ident_out:
            sound_identity = ident_out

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
        raw_role = str(item.get("role") or "").strip().lower()
        role = raw_role if raw_role in SFX_ROLES else ""
        r_spec = sfx_policy.role_spec(role)
        raw_gain = item.get("gain_db")
        if raw_gain is None:
            gain = float(r_spec["default_gain_db"]) if role else -10.5
        else:
            gain = sfx_policy.clamp_cue_gain_for_role(float(raw_gain), role) if role else max(SFX_GAIN_RANGE_DB[0], min(SFX_GAIN_RANGE_DB[1], float(raw_gain)))
        raw_dur = item.get("duration_s")
        if raw_dur is None:
            dur = float(r_spec["default_duration_s"]) if role else 2.0
        else:
            dur = sfx_policy.clamp_cue_duration_for_role(float(raw_dur), role) if role else max(0.5, min(6.0, float(raw_dur)))
        offset = int(round(float(item.get("offset_ms") or 0)))
        pan = round(max(-1.0, min(1.0, float(item.get("pan") or 0.0))), 2)
        loop = bool(item["loop"]) if "loop" in item else bool(r_spec["default_loop"] if role else False)
        raw_motif = re.sub(r"[^A-Za-z0-9_-]+", "_", str(item.get("motif_id") or "").strip()).strip("_-")[:40]
        motif_id = raw_motif if raw_motif and re.match(r"^[A-Za-z0-9]", raw_motif) else ""
        cue_file = f"scenes/_motifs/{motif_id}.wav" if motif_id else f"scenes/{sid}/{cue_id}.wav"
        reason = " ".join(str(item.get("reason") or "").split()).strip()[:200]
        cue_entry: dict[str, Any] = {
            "cue_id": cue_id,
            "anchor_word_id": anchor_id,
            "offset_ms": offset,
            "prompt": prompt,
            "duration_s": round(dur, 2),
            "gain_db": round(gain, 1),
            "pan": pan,
            "loop": loop,
            "muted": False,
            "file": cue_file,
        }
        if role:
            cue_entry["role"] = role
        if motif_id:
            cue_entry["motif_id"] = motif_id
        if reason:
            cue_entry["reason"] = reason
        by_scene[sid].append(cue_entry)
    return {"by_scene": by_scene, "sound_identity": sound_identity}


def parse_sfx_reply(raw_text: str, project: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Parse an LLM SFX reply into scene-keyed SFX cues anchored to `(scene_id, anchor_word_id, offset_ms)`."""
    return parse_sfx_reply_with_meta(raw_text, project)["by_scene"]


def propose_sfx_cues(
    project: dict[str, Any],
    *,
    scene_id: str | None = None,
    profile: str | None = None,
    level: str | None = None,
    writer_backend: str = "Gemini",
    gemini_model: str = DEFAULT_GEMINI_PROMPT_MODEL,
    gemini_api_key: str = "",
    openai_model: str = DEFAULT_OPENAI_PROMPT_MODEL,
    openai_api_key: str = "",
    openai_base_url: str = "",
    filter_with_decision: bool = True,
) -> dict[str, Any]:
    """Use the built-in LLM to propose content-adaptive SFX cues scaled by SFX level, vetted by Gemini Decision."""
    from . import decision as podcast_decision

    all_scenes = project.get("scenes") or []
    target_scenes = [sc for sc in all_scenes if not scene_id or sc["scene_id"] == scene_id]
    resolved = sfx_policy.resolve_sfx_settings(
        project,
        profile_override=profile,
        level_override=level,
        scene_count=max(1, len(target_scenes)),
    )
    sys_prompt = sfx_policy.build_sfx_system_prompt(resolved)
    full_prompt = build_sfx_prompt(project, scene_id=scene_id, profile=profile, level=level)
    est_tokens = estimate_prompt_tokens(full_prompt)
    raw_reply, status = _request_plan(
        full_prompt,
        target="Podcast SFX Planner",
        system_prompt=sys_prompt,
        temperature=0.55 if resolved["level"] == "rich" else 0.45,
        writer_backend=writer_backend,
        gemini_model=gemini_model,
        gemini_api_key=gemini_api_key,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
    )
    parsed_meta = parse_sfx_reply_with_meta(raw_reply, project)
    by_scene = parsed_meta["by_scene"]
    sound_identity = parsed_meta.get("sound_identity") or {
        "profile": resolved["profile"],
        "level": resolved["level"],
        "palette": resolved["palette"],
    }
    if scene_id:
        by_scene = {scene_id: by_scene.get(scene_id, [])}
    decision_meta: dict[str, Any] | None = None
    if filter_with_decision and podcast_decision.available(gemini_api_key):
        compact_tx = full_prompt.split("\n\n---\n\n", 1)[-1]
        by_scene, decision_meta = podcast_decision.filter_sfx_cues(
            project,
            by_scene,
            compact_transcript=compact_tx,
            profile=resolved["profile"],
            level=resolved["level"],
            api_key=gemini_api_key,
        )
    total = sum(len(v) for v in by_scene.values())
    return {
        "by_scene": by_scene,
        "count": total,
        "estimated_tokens": est_tokens,
        "resolved": resolved,
        "sound_identity": sound_identity,
        "decision": decision_meta,
        "status": status,
    }


# ---------------------------------------------------------------------------
# Live Studio Scenario Generator (Built-in LLM + Copy Prompt / Paste Parse)
# ---------------------------------------------------------------------------

LIVE_SCENARIO_SYSTEM_PROMPT = """You are a creative showrunner designing a real-time improvised two-host audio conversation scenario for Haru, a full-duplex conversational speech model.

Given a user's topic idea, optional persona notes, and optional background info, craft a rich, vivid, fun-to-listen scenario preset that makes two speakers riff naturally for minutes without running out of material.

RULES:
- Write `name`, `relationship`, `topic`, `background`, `persona_a`, `persona_b`, and `twist` STRICTLY in the target language (never mix languages).
- `relationship` should be 1 vivid sentence capturing the real dynamic between the two speakers (e.g., co-hosts who tease each other, founder pitching a skeptical VC, longtime rivals).
- `background` should include concrete shared facts, setting, stakes, or witty details both speakers know so they can improvise deeply.
- `persona_a` and `persona_b` should each be 2–4 vivid sentences describing personality, viewpoint, speaking rhythm, humor, and how they contrast or banter with the other host. NEVER include quoted spoken dialogue, sample lines, or catchphrases (describe traits and attitude only, otherwise Haru will keep repeating those exact words).
- `twist` should be one optional mid-conversation producer curveball the user can trigger later while listening live.
- `beats` should be 3–4 optional ordered starter talking-point beats (`speaker`: `"host_a"` or `"host_b"`, crisp 3–8 word `cue`, concise talking-point `text`) that kick off the debate naturally without reading like a teleprompter.
- `first_speaker` must be `"host_a"` or `"host_b"` (matching beat 1's speaker when `beats` is present).
- `language` must be one of: `"en"`, `"zh"`, `"ja"`, `"ko"`, `"es"`, `"fr"`, `"de"`, `"pt"`, `"ru"`.

Respond with ONLY valid JSON (no markdown commentary outside JSON) matching this schema:
{
  "name": "Short Scenario Preset Title",
  "language": "en",
  "relationship": "1 vivid sentence capturing how Host A and Host B relate and play off each other...",
  "topic": "Clear, engaging discussion topic",
  "background": "Rich shared setting, concrete facts, stakes, and context both hosts know...",
  "persona_a": "2–4 sentences describing Host A's persona, speaking rhythm, angle, and banter style...",
  "persona_b": "2–4 sentences describing Host B's contrasting persona, speaking rhythm, humor, and style...",
  "twist": "An optional surprising mid-conversation plot twist or producer cue...",
  "beats": [
    {"speaker": "host_a", "cue": "Opening hook + bold claim", "text": "..."},
    {"speaker": "host_b", "cue": "Playful skepticism + counterexample", "text": "..."},
    {"speaker": "host_a", "cue": "Double down with concrete story", "text": "..."}
  ],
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
    if lang_code in PODCAST_LANGUAGE_LABELS:
        lang_label = PODCAST_LANGUAGE_LABELS[lang_code]
        lang_line = f"Target language: {lang_label} (`{lang_code}`). Write EVERY field strictly in {lang_label}."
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

    raw_beats = data.get("beats")
    beats: list[dict[str, str]] = []
    if isinstance(raw_beats, list):
        for item in raw_beats:
            if not isinstance(item, dict):
                continue
            spk = _speaker_key(item.get("speaker") or "host_a", host_a_name, host_b_name)
            cue = " ".join(str(item.get("cue") or item.get("intent") or "").split()).strip()[:160]
            txt = " ".join(str(item.get("text") or "").split()).strip()[:500]
            if not txt and not cue:
                continue
            beats.append({"speaker": spk, "cue": cue, "text": txt or cue})
            if len(beats) >= 16:
                break

    first = _speaker_key(data.get("first_speaker") or (beats[0]["speaker"] if beats else "host_a"), host_a_name, host_b_name)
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
        "relationship": " ".join(str(data.get("relationship") or "").split())[:400],
        "topic": topic[:400],
        "background": background[:3000],
        "persona_a": persona_a[:1500],
        "persona_b": persona_b[:1500],
        "twist": str(data.get("twist") or "").strip()[:500],
        "beats": beats,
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
