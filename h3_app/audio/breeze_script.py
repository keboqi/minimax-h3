"""LLM + deterministic adapter converting Sound Stage (Drama 3 markup) script lines into Breeze-TTS-2 inputs.

Translates Drama 3 ``[delivery cue]``, ``<whisper>...</whisper>`` scoped prosody tags,
``[laughs]`` audible events, and ``{pinyin}`` notes into Breeze-TTS-2:
- ``instructions``: same-language (`en` or `zh` Simplified Chinese) Voice Direction prompt
- ``text``: spoken text with ONLY official 34 EN ``(...)`` or zh-CN ``[...]`` vocal/non-speech tags
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from h3_app.catalog import (
    DEFAULT_GEMINI_PROMPT_MODEL,
    DEFAULT_OPENAI_PROMPT_MODEL,
    DEFAULT_PROMPT_WRITER_BACKEND,
    GEMINI_PROMPT_MODELS,
)
from h3_app.audio.phonemes import strip_notes
from h3_app.drama3.serving.speaker_effects import extract_speaker_effects
from h3_app.jobs import CURRENT_JOB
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
TRANSLATE_MODE_SINGLE = "single"
TRANSLATE_MODE_LINE_BY_LINE = "line_by_line"
TRANSLATE_MODE_SKIP = "skip"
BREEZE_TRANSLATE_MODES: tuple[str, ...] = (
    TRANSLATE_MODE_SINGLE,
    TRANSLATE_MODE_LINE_BY_LINE,
    TRANSLATE_MODE_SKIP,
)
DEFAULT_BREEZE_TRANSLATE_MODE = TRANSLATE_MODE_SINGLE

GEMMA_SINGLE_DEFAULT_MODEL = "gemma-4-26b-a4b-it"
GEMMA_LINE_BY_LINE_DEFAULT_MODEL = "gemma-4-31b-it"
BREEZE_TRANSLATE_GLOBAL_MODEL = "global"
BREEZE_TRANSLATE_OPENAI_MODEL = "openai"
DEFAULT_BREEZE_TRANSLATE_MODEL = GEMMA_SINGLE_DEFAULT_MODEL
DEFAULT_BREEZE_MODEL_BY_MODE: dict[str, str] = {
    TRANSLATE_MODE_SINGLE: GEMMA_SINGLE_DEFAULT_MODEL,
    TRANSLATE_MODE_LINE_BY_LINE: GEMMA_LINE_BY_LINE_DEFAULT_MODEL,
}
BREEZE_TRANSLATE_MODELS: tuple[str, ...] = (
    BREEZE_TRANSLATE_GLOBAL_MODEL,
    GEMMA_SINGLE_DEFAULT_MODEL,
    GEMMA_LINE_BY_LINE_DEFAULT_MODEL,
    *GEMINI_PROMPT_MODELS,
    BREEZE_TRANSLATE_OPENAI_MODEL,
)


def normalize_translate_mode(raw: str | None) -> str:
    value = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if value in {TRANSLATE_MODE_SKIP, "off", "none", "raw", "disabled", "no_translate"}:
        return TRANSLATE_MODE_SKIP
    if value in {TRANSLATE_MODE_LINE_BY_LINE, "line", "lines", "per_line"}:
        return TRANSLATE_MODE_LINE_BY_LINE
    return TRANSLATE_MODE_SINGLE


def resolve_translate_model(raw: str | None, mode: str = DEFAULT_BREEZE_TRANSLATE_MODE) -> str:
    cleaned = str(raw or "").strip()
    if cleaned in BREEZE_TRANSLATE_MODELS:
        return cleaned
    return DEFAULT_BREEZE_MODEL_BY_MODE.get(normalize_translate_mode(mode), DEFAULT_BREEZE_TRANSLATE_MODEL)
_BRACKET_RE = re.compile(r"\[([^\[\]\r\n]+)\]")
_SCOPED_OPEN_RE = re.compile(r"<(whisper|soft|emphasis|stress|forceful|fast|slow)>", re.IGNORECASE)
_SCOPED_CLOSE_RE = re.compile(r"</(whisper|soft|emphasis|stress|forceful|fast|slow)>", re.IGNORECASE)
_PAUSE_RE = re.compile(r"<#\s*(-?\d+(?:\.\d+)?)\s*#>")
_GENERIC_XML_RE = re.compile(r"<[^>\r\n]+>")
_OFFICIAL_ZH_TAGS = frozenset(BREEZE_TAGS_ZH.values())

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


def _legacy_cache_dir(runtime) -> Path | None:
    if runtime is None:
        return None
    outputs = getattr(runtime, "outputs_dir", None) or getattr(runtime, "output_dir", None)
    if outputs is None:
        return None
    return Path(outputs).resolve() / ".h3-workspace" / "breeze_script_cache"


def _cache_dir(runtime) -> Path | None:
    workspace = os.getenv("H3_WORKSPACE_DIR")
    if workspace:
        folder = Path(workspace).resolve() / "breeze_script_cache"
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    folder = _legacy_cache_dir(runtime)
    if folder is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cache_key(
    speaker: str,
    cast_hint: str,
    raw_text: str,
    language_hint: str = "",
    *,
    mode: str = DEFAULT_BREEZE_TRANSLATE_MODE,
    model: str = "",
) -> str:
    payload = json.dumps([speaker, cast_hint, raw_text, language_hint, mode, model], ensure_ascii=False)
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


def strip_drama3_tags_for_breeze(raw_text: str, *, language_hint: str = "") -> str:
    """Strip Drama 3-specific audio/markup tags while keeping raw spoken text (and native Breeze tags)."""
    cleaned, _effects = extract_speaker_effects(str(raw_text or ""))
    cleaned = strip_notes(cleaned)
    lang = detect_speech_language(cleaned, language_hint)

    cleaned = _PAUSE_RE.sub(" ", cleaned)
    cleaned = _SCOPED_OPEN_RE.sub(" ", cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(" ", cleaned)
    cleaned = _GENERIC_XML_RE.sub(" ", cleaned)

    def _strip_bracket(match: re.Match[str]) -> str:
        if lang == "zh" and match.group(0) in _OFFICIAL_ZH_TAGS:
            return match.group(0)
        return " "

    spoken = _BRACKET_RE.sub(_strip_bracket, cleaned)
    spoken = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", spoken)
    spoken = re.sub(r"[ \t]{2,}", " ", spoken).strip()
    return spoken or strip_notes(str(raw_text or "")).strip()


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
    *,
    source_mode: str = "llm",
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
        source_mode=source_mode,
    )


def _extract_items_map(repaired: Any) -> dict[str, Mapping[str, Any]]:
    parsed: dict[str, Mapping[str, Any]] = {}
    if isinstance(repaired, dict):
        raw_list = repaired.get("items")
        if raw_list is None and "id" in repaired and ("text" in repaired or "instructions" in repaired):
            raw_list = [repaired]
    else:
        raw_list = repaired
    if isinstance(raw_list, list):
        for row in raw_list:
            if isinstance(row, Mapping) and "id" in row:
                parsed[str(row["id"])] = row
    return parsed


def _write_cache_entry(cpath: Path | None, adapted: BreezeAdaptedLine) -> None:
    if cpath is None:
        return
    import uuid
    tmp = cpath.with_name(f".{cpath.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(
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
        tmp.replace(cpath)
    except OSError:
        tmp.unlink(missing_ok=True)


def _request_llm_batch(
    payload_items: list[dict[str, Any]],
    *,
    system_path: Path | None,
    writer_config: Mapping[str, Any] | None,
    selected_model: str | None,
    is_single_line: bool = False,
) -> tuple[dict[str, Mapping[str, Any]], str]:
    """Run one LLM translation request for ``payload_items``.

    Returns ``(parsed_map_by_id, source_mode)`` where ``source_mode`` is ``"gemma"`` or ``"llm"``.
    """
    if not payload_items or system_path is None or not system_path.is_file():
        return {}, "rule"

    cfg = dict(writer_config or {})
    backend = str(cfg.get("backend") or cfg.get("prompt_writer_backend") or DEFAULT_PROMPT_WRITER_BACKEND)
    gemini_model = str(cfg.get("model") or cfg.get("gemini_prompt_model") or DEFAULT_GEMINI_PROMPT_MODEL)
    gemini_key = str(cfg.get("gemini_api_key") or "")
    openai_key = str(cfg.get("openai_api_key") or "")
    openai_model = str(cfg.get("openai_model") or DEFAULT_OPENAI_PROMPT_MODEL)
    openai_url = cfg.get("openai_base_url") or None
    request_json = json.dumps({"items": payload_items}, ensure_ascii=False)

    def _call_gemma(gemma_model: str | None) -> dict[str, Mapping[str, Any]]:
        try:
            sys_rules = system_path.read_text(encoding="utf-8")
            max_tokens = 1024 if is_single_line else max(2048, min(16384, len(payload_items) * 260 + 512))
            timeout = 45.0 if is_single_line else 120.0
            with gemma.credentials(gemini_key):
                gemma_reply = gemma.ask_json(
                    f"{sys_rules}\n\nInput JSON:\n{request_json}",
                    model=gemma_model,
                    max_output_tokens=max_tokens,
                    timeout=timeout,
                    temperature=0.3,
                    bypass_budget=bool(gemma_model),
                )
            return _extract_items_map(gemma_reply)
        except Exception:
            return {}

    def _call_writer(target_backend: str, target_gemini_model: str) -> dict[str, Mapping[str, Any]]:
        reply, status = common.write_prompt(
            prompt=request_json,
            request_text=request_json,
            context="",
            model=target_gemini_model,
            temporary_api_key=gemini_key,
            backend=target_backend,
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
            return _extract_items_map(repaired)
        return {}

    if selected_model is not None:
        if selected_model == BREEZE_TRANSLATE_GLOBAL_MODEL:
            parsed = _call_writer("global", gemini_model)
            return parsed, "llm"
        if selected_model in gemma.MODELS:
            parsed = _call_gemma(selected_model)
            return parsed, "gemma"
        if selected_model == BREEZE_TRANSLATE_OPENAI_MODEL:
            parsed = _call_writer("OpenAI-compatible", gemini_model)
            return parsed, "llm"
        if selected_model in GEMINI_PROMPT_MODELS:
            parsed = _call_writer("Gemini", selected_model)
            if parsed:
                return parsed, "llm"
            fallback_gemma = _call_gemma(None)
            return fallback_gemma, ("gemma" if fallback_gemma else "rule")

    # Default legacy path when no explicit translate model is specified (e.g., /audio/ or direct calls).
    parsed = _call_writer(backend, gemini_model)
    if parsed:
        return parsed, "llm"
    fallback_gemma = _call_gemma(None)
    return fallback_gemma, ("gemma" if fallback_gemma else "rule")


def adapt_drama3_lines_for_breeze(
    items: Sequence[Mapping[str, Any]],
    *,
    runtime=None,
    writer_config: Mapping[str, Any] | None = None,
    language_hint: str = "",
    use_llm: bool = True,
    mode: str = DEFAULT_BREEZE_TRANSLATE_MODE,
    model: str | None = None,
    progress: Callable[[str], None] | None = None,
    translate_all_lines: bool = False,
) -> list[BreezeAdaptedLine]:
    """Translate Soundstage Drama 3 items ``[{id, speaker, text, cast_hint}]`` for Breeze-TTS-2.

    Supports two translation strategies:
    - ``mode="single"`` (default): translates all uncached lines in a single LLM request
      (defaults to ``gemma-4-26b-a4b-it`` when an explicit model is resolved).
    - ``mode="line_by_line"``: translates each uncached line in its own LLM request with
      brief surrounding context (defaults to ``gemma-4-31b-it``).

    1. Checks content-addressed cache in ``.h3-workspace/breeze_script_cache``.
    2. Calls the selected LLM (Gemma 4, Gemini, or OpenAI-compatible JSON mode), falling back
       to ``adapt_line_deterministic`` if unavailable or if an item is omitted.
    3. Sanitizes every returned tag against the 34 official EN/ZH tags so invalid or mixed
       tag syntax never reaches Breeze-TTS-2.
    """
    if not items:
        return []

    resolved_mode = normalize_translate_mode(mode)
    if resolved_mode == TRANSLATE_MODE_SKIP:
        out: list[BreezeAdaptedLine] = []
        for idx, entry in enumerate(items):
            item_id = str(entry.get("id", idx))
            speaker = str(entry.get("speaker") or "")
            raw_text = str(entry.get("text") or "")
            stripped = strip_drama3_tags_for_breeze(raw_text, language_hint=language_hint)
            lang = detect_speech_language(stripped, language_hint)
            out.append(
                BreezeAdaptedLine(
                    id=item_id,
                    speaker=speaker,
                    language=lang,
                    instructions="",
                    text=stripped,
                    source_mode="skip",
                )
            )
        return out

    explicit_model = str(model or "").strip() or None
    cache_model_tag = explicit_model or ""
    translate_every_line = bool(translate_all_lines or explicit_model is not None or resolved_mode == TRANSLATE_MODE_LINE_BY_LINE)

    cache_folder = _cache_dir(runtime)
    legacy_cache_folder = _legacy_cache_dir(runtime)
    if legacy_cache_folder == cache_folder:
        legacy_cache_folder = None
    fallbacks: dict[str, BreezeAdaptedLine] = {}
    results: dict[str, BreezeAdaptedLine] = {}
    pending_entries: list[tuple[int, dict[str, Any]]] = []
    cache_paths: dict[str, Path] = {}

    cleaned_lines: list[tuple[str, str, str]] = []
    for idx, entry in enumerate(items):
        item_id = str(entry.get("id", idx))
        speaker = str(entry.get("speaker") or "")
        raw_text = str(entry.get("text") or "")
        cleaned_lines.append((item_id, speaker, strip_notes(extract_speaker_effects(raw_text)[0]).strip()))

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
            ckey = _cache_key(
                speaker,
                cast_hint,
                raw_text,
                language_hint,
                mode=resolved_mode,
                model=cache_model_tag,
            )
            cpath = cache_folder / f"{ckey}.json"
            cache_paths[item_id] = cpath
            read_path = cpath if cpath.is_file() else (
                legacy_cache_folder / f"{ckey}.json"
                if legacy_cache_folder is not None and (legacy_cache_folder / f"{ckey}.json").is_file()
                else None
            )
            if read_path is not None:
                try:
                    cached = json.loads(read_path.read_text(encoding="utf-8"))
                    adapted = _sanitize_llm_item(cached, fb, source_mode="cache")
                    results[item_id] = adapted
                    if read_path != cpath:
                        _write_cache_entry(cpath, adapted)
                    continue
                except (OSError, ValueError, TypeError):
                    pass

        has_markup = bool(_BRACKET_RE.search(raw_text) or _SCOPED_OPEN_RE.search(raw_text) or cast_hint.strip())
        if use_llm and (translate_every_line or has_markup):
            pending_entries.append(
                (
                    idx,
                    {
                        "id": item_id,
                        "speaker": speaker,
                        "language": fb.language,
                        "cast_hint": cast_hint,
                        "drama3_line": cleaned_lines[idx][2],
                    },
                )
            )
        else:
            results[item_id] = fb

    if pending_entries and use_llm:
        system_path = None
        if runtime is not None and hasattr(runtime, "prompt_systems"):
            system_path = runtime.prompt_systems.get(PROMPT_TARGET)
        if system_path is None:
            candidate = Path(__file__).resolve().parents[2] / "prompts" / "prompt_breeze_script_adapt.txt"
            if candidate.is_file():
                system_path = candidate

        model_label = explicit_model or resolve_translate_model(None, resolved_mode)

        if resolved_mode == TRANSLATE_MODE_LINE_BY_LINE:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            import contextvars

            total = len(pending_entries)
            if total == 1:
                orig_idx, req = pending_entries[0]
                job = CURRENT_JOB.get()
                if job is not None:
                    job.check()
                if progress is not None:
                    progress(f"Translating line 1/1 for Breeze-TTS-2 ({model_label})…")
                item_payload = dict(req)
                if orig_idx > 0:
                    prev_spk, prev_txt = cleaned_lines[orig_idx - 1][1], cleaned_lines[orig_idx - 1][2]
                    if prev_txt:
                        item_payload["prev_line"] = f"{prev_spk}: {prev_txt}" if prev_spk else prev_txt
                if orig_idx + 1 < len(cleaned_lines):
                    next_spk, next_txt = cleaned_lines[orig_idx + 1][1], cleaned_lines[orig_idx + 1][2]
                    if next_txt:
                        item_payload["next_line"] = f"{next_spk}: {next_txt}" if next_spk else next_txt
                parsed_map, src_mode = _request_llm_batch(
                    [item_payload],
                    system_path=system_path,
                    writer_config=writer_config,
                    selected_model=explicit_model,
                    is_single_line=True,
                )
                item_id = req["id"]
                fb = fallbacks[item_id]
                if item_id in parsed_map:
                    adapted = _sanitize_llm_item(parsed_map[item_id], fb, source_mode=src_mode)
                    results[item_id] = adapted
                    _write_cache_entry(cache_paths.get(item_id), adapted)
                else:
                    results[item_id] = fb
            else:
                def _translate_one(orig_idx: int, req: dict[str, Any]):
                    job = CURRENT_JOB.get()
                    if job is not None:
                        job.check()
                    item_payload = dict(req)
                    if orig_idx > 0:
                        prev_spk, prev_txt = cleaned_lines[orig_idx - 1][1], cleaned_lines[orig_idx - 1][2]
                        if prev_txt:
                            item_payload["prev_line"] = f"{prev_spk}: {prev_txt}" if prev_spk else prev_txt
                    if orig_idx + 1 < len(cleaned_lines):
                        next_spk, next_txt = cleaned_lines[orig_idx + 1][1], cleaned_lines[orig_idx + 1][2]
                        if next_txt:
                            item_payload["next_line"] = f"{next_spk}: {next_txt}" if next_spk else next_txt
                    parsed_map, src_mode = _request_llm_batch(
                        [item_payload],
                        system_path=system_path,
                        writer_config=writer_config,
                        selected_model=explicit_model,
                        is_single_line=True,
                    )
                    return req["id"], parsed_map, src_mode

                done_count = 0
                with ThreadPoolExecutor(max_workers=min(6, total)) as pool:
                    futures = [
                        pool.submit(contextvars.copy_context().run, _translate_one, orig_idx, req)
                        for orig_idx, req in pending_entries
                    ]
                    for fut in as_completed(futures):
                        job = CURRENT_JOB.get()
                        if job is not None:
                            job.check()
                        item_id, parsed_map, src_mode = fut.result()
                        done_count += 1
                        if progress is not None:
                            progress(f"Translated {done_count}/{total} lines for Breeze-TTS-2 ({model_label})…")
                        fb = fallbacks[item_id]
                        if item_id in parsed_map:
                            adapted = _sanitize_llm_item(parsed_map[item_id], fb, source_mode=src_mode)
                            results[item_id] = adapted
                            _write_cache_entry(cache_paths.get(item_id), adapted)
                        else:
                            results[item_id] = fb
        else:
            chunk_size = 40
            chunks = [
                pending_entries[i:i + chunk_size]
                for i in range(0, len(pending_entries), chunk_size)
            ]
            for chunk_idx, chunk_entries in enumerate(chunks, 1):
                job = CURRENT_JOB.get()
                if job is not None:
                    job.check()
                if progress is not None:
                    if len(chunks) > 1:
                        progress(
                            f"Translating batch {chunk_idx}/{len(chunks)} ({len(chunk_entries)} lines) for Breeze-TTS-2 ({model_label})…"
                        )
                    else:
                        progress(f"Translating {len(chunk_entries)} line(s) for Breeze-TTS-2 ({model_label})…")
                batch_payload = [req for _orig_idx, req in chunk_entries]
                parsed_map, src_mode = _request_llm_batch(
                    batch_payload,
                    system_path=system_path,
                    writer_config=writer_config,
                    selected_model=explicit_model,
                    is_single_line=False,
                )
                for _orig_idx, req in chunk_entries:
                    item_id = req["id"]
                    fb = fallbacks[item_id]
                    if item_id in parsed_map:
                        adapted = _sanitize_llm_item(parsed_map[item_id], fb, source_mode=src_mode)
                        results[item_id] = adapted
                        _write_cache_entry(cache_paths.get(item_id), adapted)
                    else:
                        results[item_id] = fb

    return [results[str(entry.get("id", idx))] for idx, entry in enumerate(items)]


__all__ = [
    "BREEZE_TRANSLATE_MODES",
    "BREEZE_TRANSLATE_MODELS",
    "BREEZE_TRANSLATE_OPENAI_MODEL",
    "BreezeAdaptedLine",
    "DEFAULT_BREEZE_MODEL_BY_MODE",
    "DEFAULT_BREEZE_TRANSLATE_MODE",
    "DEFAULT_BREEZE_TRANSLATE_MODEL",
    "GEMMA_LINE_BY_LINE_DEFAULT_MODEL",
    "GEMMA_SINGLE_DEFAULT_MODEL",
    "PROMPT_TARGET",
    "TRANSLATE_MODE_LINE_BY_LINE",
    "TRANSLATE_MODE_SINGLE",
    "TRANSLATE_MODE_SKIP",
    "adapt_drama3_lines_for_breeze",
    "adapt_line_deterministic",
    "normalize_translate_mode",
    "resolve_translate_model",
    "strip_drama3_tags_for_breeze",
]
