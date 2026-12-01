"""LLM + deterministic adapter converting Soundstage (Drama 3) script lines into Breeze-TTS-2 inputs.

Translates Drama 3 ``[delivery cue]``, ``<whisper>...</whisper>`` scoped prosody tags,
``[laughs]`` audible events, and ``{pinyin}`` notes into Breeze-TTS-2:
- ``instructions``: same-language (`en` or `zh` Simplified Chinese) Voice Direction prompt
- ``text``: spoken text with ONLY official 34 EN ``(...)`` or zh-CN ``[...]`` vocal/non-speech tags
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL, DEFAULT_PROMPT_WRITER_BACKEND
from h3_app.drama3.phonemes import strip_notes
from h3_app.drama3.serving.speaker_effects import extract_speaker_effects
from h3_app.llm import gemma, repair_json, strip_code_fence
from h3_app.prompt_writers import common

from .breeze_tags import (
    BREEZE_TAGS_EN,
    BREEZE_TAGS_ZH,
    detect_speech_language,
    normalize_breeze_tags,
    resolve_canonical_event,
)

PROMPT_TARGET = "Breeze script adapt"
_BRACKET_RE = re.compile(r"\[([^\[\]\r\n]+)\]")
_SCOPED_OPEN_RE = re.compile(r"<(whisper|soft|emphasis|stress|forceful|fast|slow)>", re.IGNORECASE)
_SCOPED_CLOSE_RE = re.compile(r"</(whisper|soft|emphasis|stress|forceful|fast|slow)>", re.IGNORECASE)
_PAUSE_RE = re.compile(r"<#\s*(-?\d+(?:\.\d+)?)\s*#>")
_GENERIC_XML_RE = re.compile(r"<[^>\r\n]+>")

_SCOPED_DIRECTION_EN = {
    "whisper": "dropping into a quiet, conspiratorial whisper",
    "soft": "speaking softly with gentle restraint",
    "emphasis": "placing clear, deliberate emphasis on key words",
    "stress": "pressing key words with pointed urgency",
    "forceful": "projecting with firm, forceful conviction",
    "fast": "speaking at a brisk, urgent pace",
    "slow": "speaking slowly with measured, deliberate weight",
}

_SCOPED_DIRECTION_ZH = {
    "whisper": "压低声音以耳语般轻声诉说",
    "soft": "语气轻柔克制",
    "emphasis": "在关键处加重语气强调",
    "stress": "带着紧迫感重读重点词句",
    "forceful": "语气坚定有力",
    "fast": "语速加快、节奏紧促",
    "slow": "放慢语速、字句沉稳凝重",
}

_COMMON_CUE_EN_TO_ZH = {
    "softly": "轻柔地",
    "quietly": "压低声音",
    "hushed": "压低而谨慎地",
    "uneasy": "带着不安",
    "warmly": "温和地",
    "calmly": "平静沉着地",
    "urgently": "紧迫地",
    "angrily": "带着怒意",
    "sadly": "带着低落与伤感",
    "excitedly": "兴奋而充满活力地",
    "sarcastically": "带着冷淡的讽刺",
    "hesitantly": "犹豫迟疑地",
    "whispering": "以紧张的耳语",
    "slowly": "缓慢沉稳地",
}


@dataclass(frozen=True)
class BreezeAdaptedLine:
    id: str
    speaker: str
    language: str  # "en" | "zh"
    instructions: str
    text: str
    source_mode: str = "rule"  # "llm" | "gemma" | "rule" | "cache"


def _cache_dir(runtime) -> Path | None:
    if runtime is None:
        return None
    outputs = getattr(runtime, "outputs_dir", None) or getattr(runtime, "output_dir", None)
    if outputs is None:
        return None
    folder = Path(outputs) / ".h3-workspace" / "breeze_script_cache"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cache_key(speaker: str, cast_hint: str, raw_text: str, language_hint: str = "") -> str:
    payload = json.dumps([speaker, cast_hint, raw_text, language_hint], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _translate_cue_to_zh(cues: list[str]) -> str:
    parts: list[str] = []
    for cue in cues:
        if re.search(r"[\u4e00-\u9fff]", cue):
            parts.append(cue.strip())
            continue
        tokens = [t.strip(" ,.;:!?") for t in cue.lower().split()]
        mapped = [_COMMON_CUE_EN_TO_ZH[t] for t in tokens if t in _COMMON_CUE_EN_TO_ZH]
        if mapped:
            parts.append("、".join(dict.fromkeys(mapped)))
    return "，".join(parts)


def adapt_line_deterministic(
    raw_text: str,
    *,
    line_id: str = "0",
    speaker: str = "",
    cast_hint: str = "",
    language_hint: str = "",
) -> BreezeAdaptedLine:
    """Rule-based conversion of one Soundstage/Drama 3 chunk into Breeze-TTS-2 format."""
    cleaned, _effects = extract_speaker_effects(str(raw_text or ""))
    cleaned = strip_notes(cleaned)
    lang = detect_speech_language(cleaned, language_hint)
    tag_table = BREEZE_TAGS_ZH if lang == "zh" else BREEZE_TAGS_EN

    delivery_cues: list[str] = []
    scoped_seen: list[str] = []

    def _replace_pause(match: re.Match[str]) -> str:
        try:
            sec = float(match.group(1))
        except ValueError:
            sec = 0.0
        return f" {tag_table['pause']} " if sec >= 0.25 else " "

    cleaned = _PAUSE_RE.sub(_replace_pause, cleaned)

    def _replace_scoped_open(match: re.Match[str]) -> str:
        tag_name = match.group(1).lower()
        if tag_name not in scoped_seen:
            scoped_seen.append(tag_name)
        if tag_name == "whisper":
            return f" {tag_table['whisper']} "
        return " "

    cleaned = _SCOPED_OPEN_RE.sub(_replace_scoped_open, cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(" ", cleaned)
    cleaned = _GENERIC_XML_RE.sub(" ", cleaned)

    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        canonical = resolve_canonical_event(inner)
        if canonical is not None:
            return f" {tag_table[canonical]} "
        delivery_cues.append(inner)
        return " "

    spoken = _BRACKET_RE.sub(_replace_bracket, cleaned)
    spoken = normalize_breeze_tags(spoken, lang, drop_unknown_brackets=True)
    spoken = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", spoken)
    spoken = re.sub(r"[ \t]{2,}", " ", spoken).strip()

    # Build same-language performance `instructions`
    if lang == "zh":
        zh_pieces: list[str] = []
        cue_zh = _translate_cue_to_zh(delivery_cues)
        if cue_zh:
            zh_pieces.append(f"以{cue_zh}的语气表达")
        for sc in scoped_seen:
            if sc in _SCOPED_DIRECTION_ZH:
                zh_pieces.append(_SCOPED_DIRECTION_ZH[sc])
        if cast_hint and re.search(r"[\u4e00-\u9fff]", cast_hint) and not zh_pieces:
            zh_pieces.append(f"贴合角色状态（{cast_hint[:40]}），自然清晰地演绎")
        instructions = "，".join(zh_pieces) + ("。" if zh_pieces else "")
        if not instructions:
            instructions = "以自然、贴合情境的对话语气清晰演绎。"
    else:
        en_pieces: list[str] = []
        if delivery_cues:
            joined_cues = ", ".join(delivery_cues)
            en_pieces.append(f"Speak with a {joined_cues} delivery")
        for sc in scoped_seen:
            if sc in _SCOPED_DIRECTION_EN:
                en_pieces.append(_SCOPED_DIRECTION_EN[sc])
        if cast_hint and not en_pieces and not re.search(r"[\u4e00-\u9fff]", cast_hint):
            en_pieces.append(f"Deliver naturally in character ({cast_hint[:60]})")
        instructions = ", ".join(en_pieces) + ("." if en_pieces else "")
        if not instructions:
            instructions = "Speak naturally with clear, grounded conversational delivery."

    return BreezeAdaptedLine(
        id=str(line_id),
        speaker=str(speaker or ""),
        language=lang,
        instructions=instructions,
        text=spoken or strip_notes(str(raw_text or "")).strip(),
        source_mode="rule",
    )


def _sanitize_llm_item(
    raw_item: Mapping[str, Any],
    fallback: BreezeAdaptedLine,
) -> BreezeAdaptedLine:
    lang = detect_speech_language(str(raw_item.get("text") or fallback.text), str(raw_item.get("language") or fallback.language))
    text = normalize_breeze_tags(
        strip_notes(str(raw_item.get("text") or fallback.text)),
        lang,
        drop_unknown_brackets=True,
    )
    if not text:
        text = fallback.text
    instructions = " ".join(str(raw_item.get("instructions") or "").split()).strip()
    # Enforce same-language instruction rule from docs.breezeblue.ai/guides/voice-instruction-prompting
    if not instructions:
        instructions = fallback.instructions
    elif lang == "zh" and not re.search(r"[\u4e00-\u9fff]", instructions):
        instructions = fallback.instructions
    elif lang == "en" and len(re.findall(r"[\u4e00-\u9fff]", instructions)) > 2:
        instructions = fallback.instructions
    return BreezeAdaptedLine(
        id=fallback.id,
        speaker=fallback.speaker,
        language=lang,
        instructions=instructions,
        text=text,
        source_mode="llm",
    )


def adapt_drama3_lines_for_breeze(
    items: Sequence[Mapping[str, Any]],
    *,
    runtime=None,
    writer_config: Mapping[str, Any] | None = None,
    language_hint: str = "",
    use_llm: bool = True,
) -> list[BreezeAdaptedLine]:
    """Batch-translate Soundstage Drama 3 items ``[{id, speaker, text, cast_hint}]`` for Breeze-TTS-2.

    1. Checks content-addressed cache in ``.h3-workspace/breeze_script_cache``.
    2. Calls configured Prompt Writer (`Gemini` / `OpenAI-compatible` JSON mode) when available,
       falling back to `gemma.ask_json` and finally `adapt_line_deterministic`.
    3. Sanitizes every returned tag against the 34 official EN/ZH tags so invalid or mixed
       tag syntax never reaches Breeze-TTS-2.
    """
    if not items:
        return []

    cache_folder = _cache_dir(runtime)
    fallbacks: dict[str, BreezeAdaptedLine] = {}
    results: dict[str, BreezeAdaptedLine] = {}
    pending_payload: list[dict[str, str]] = []
    cache_paths: dict[str, Path] = {}

    for idx, entry in enumerate(items):
        item_id = str(entry.get("id", idx))
        speaker = str(entry.get("speaker") or "")
        raw_text = str(entry.get("text") or "")
        cast_hint = str(entry.get("cast_hint") or "")
        fb = adapt_line_deterministic(
            raw_text,
            line_id=item_id,
            speaker=speaker,
            cast_hint=cast_hint,
            language_hint=language_hint,
        )
        fallbacks[item_id] = fb

        if cache_folder is not None:
            ckey = _cache_key(speaker, cast_hint, raw_text, language_hint)
            cpath = cache_folder / f"{ckey}.json"
            cache_paths[item_id] = cpath
            if cpath.is_file():
                try:
                    cached = json.loads(cpath.read_text(encoding="utf-8"))
                    adapted = _sanitize_llm_item(cached, fb)
                    results[item_id] = BreezeAdaptedLine(
                        id=adapted.id,
                        speaker=adapted.speaker,
                        language=adapted.language,
                        instructions=adapted.instructions,
                        text=adapted.text,
                        source_mode="cache",
                    )
                    continue
                except (OSError, ValueError, TypeError):
                    pass

        # Only spend an LLM call when the line actually has Drama 3 markup/cues or cast context
        has_markup = bool(_BRACKET_RE.search(raw_text) or _SCOPED_OPEN_RE.search(raw_text) or cast_hint.strip())
        if use_llm and has_markup:
            pending_payload.append(
                {
                    "id": item_id,
                    "speaker": speaker,
                    "language": fb.language,
                    "cast_hint": cast_hint,
                    "drama3_line": strip_notes(extract_speaker_effects(raw_text)[0]),
                }
            )
        else:
            results[item_id] = fb

    if pending_payload and use_llm:
        parsed_map: dict[str, Mapping[str, Any]] = {}
        system_path = None
        if runtime is not None and hasattr(runtime, "prompt_systems"):
            system_path = runtime.prompt_systems.get(PROMPT_TARGET)
        if system_path is None:
            candidate = Path(__file__).resolve().parents[2] / "prompts" / "prompt_breeze_script_adapt.txt"
            if candidate.is_file():
                system_path = candidate

        cfg = dict(writer_config or {})
        backend = str(cfg.get("backend") or DEFAULT_PROMPT_WRITER_BACKEND)
        gemini_model = str(cfg.get("model") or DEFAULT_GEMINI_PROMPT_MODEL)
        gemini_key = str(cfg.get("gemini_api_key") or "")
        openai_key = str(cfg.get("openai_api_key") or "")
        openai_model = str(cfg.get("openai_model") or DEFAULT_OPENAI_PROMPT_MODEL)
        openai_url = cfg.get("openai_base_url") or None
        request_json = json.dumps({"items": pending_payload}, ensure_ascii=False)

        if system_path is not None and system_path.is_file():
            reply, status = common.write_prompt(
                prompt=request_json,
                request_text=request_json,
                context="",
                model=gemini_model,
                temporary_api_key=gemini_key,
                backend=backend,
                openai_api_key=openai_key,
                openai_model=openai_model,
                openai_base_url=openai_url,
                target=PROMPT_TARGET,
                system_path=system_path,
                media_values=(),
                temperature=0.3,
                json_output=True,
            )
            if reply and not str(status).startswith("Prompt enhancement failed"):
                try:
                    repaired = json.loads(strip_code_fence(reply))
                except ValueError:
                    repaired = repair_json(reply)
                raw_list = repaired.get("items") if isinstance(repaired, dict) else repaired
                if isinstance(raw_list, list):
                    for row in raw_list:
                        if isinstance(row, Mapping) and "id" in row:
                            parsed_map[str(row["id"])] = row

        # Try lightweight Gemma JSON helper if primary writer had no key configured
        if not parsed_map and system_path is not None and system_path.is_file():
            try:
                sys_rules = system_path.read_text(encoding="utf-8")
                gemma_reply = gemma.ask_json(f"{sys_rules}\n\nInput JSON:\n{request_json}", max_output_tokens=2048)
                raw_list = gemma_reply.get("items") if isinstance(gemma_reply, dict) else None
                if isinstance(raw_list, list):
                    for row in raw_list:
                        if isinstance(row, Mapping) and "id" in row:
                            parsed_map[str(row["id"])] = row
            except Exception:
                pass

        for req in pending_payload:
            item_id = req["id"]
            fb = fallbacks[item_id]
            if item_id in parsed_map:
                adapted = _sanitize_llm_item(parsed_map[item_id], fb)
                results[item_id] = adapted
                cpath = cache_paths.get(item_id)
                if cpath is not None:
                    try:
                        cpath.write_text(
                            json.dumps(
                                {
                                    "id": adapted.id,
                                    "language": adapted.language,
                                    "instructions": adapted.instructions,
                                    "text": adapted.text,
                                },
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                    except OSError:
                        pass
            else:
                results[item_id] = fb

    return [results[str(entry.get("id", idx))] for idx, entry in enumerate(items)]


__all__ = [
    "BreezeAdaptedLine",
    "PROMPT_TARGET",
    "adapt_drama3_lines_for_breeze",
    "adapt_line_deterministic",
]
