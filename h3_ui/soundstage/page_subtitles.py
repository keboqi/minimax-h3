"""Soundstage subtitle translation, optional LLM refinement, and unified bilingual line helpers."""

from __future__ import annotations

from typing import Any, Callable

from fastapi import Body, FastAPI, Request

from h3_app.audio.translate import (
    DEFAULT_TRANSLATION_MODEL,
    TARGET_LANGUAGES,
    TRANSLATION_MODELS,
    TRANSLATOR_LLM,
    TRANSLATORS,
    translate_transcript,
)
from h3_app.errors import H3Error
from h3_app.llm.config import load_llm_settings
from h3_app.rich_subtitles import (
    DEFAULT_BILINGUAL_ORDER,
    DEFAULT_SECONDARY_SIZE,
    DEFAULT_TRANSLATION_DISPLAY,
    auto_split_long_lines,
    normalize_bilingual_order,
    normalize_translation_display,
)
from h3_app.soundstage.results import result_settings
from h3_app.storyboard.subtitles import source_digest
from h3_app.subtitle_refiner import REFINER_PRESETS, refine_subtitles

from ..page_runs import guarded
from .page_common import timeline_payload
from .page_store import editing


def _base_digest(lines: list[dict[str, Any]]) -> str:
    return source_digest([{"text": str(ln.get("text") or "")} for ln in lines])


def active_translation_record(
    data: dict[str, Any],
    lines: list[dict[str, Any]],
    *,
    language: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Return `(language, record)` when a valid cached translation exists for `lines`."""
    lang = str(language if language is not None else data.get("video_subtitle_translation_language") or "").strip()
    if not lang:
        return "", None
    cache = data.get("subtitle_translations")
    if not isinstance(cache, dict):
        return lang, None
    rec = cache.get(lang)
    if not isinstance(rec, dict):
        return lang, None
    texts = rec.get("texts")
    if not isinstance(texts, list) or len(texts) != len(lines):
        return lang, None
    if rec.get("source") and rec["source"] != _base_digest(lines):
        return lang, None
    return lang, rec


def attach_translations(
    lines: list[dict[str, Any]],
    data: dict[str, Any],
    *,
    language: str | None = None,
) -> list[dict[str, Any]]:
    """Return copies of `lines` with any valid refined/split lines, `subtitle_overrides`, and active `translation`."""
    if not lines:
        return []
    digest = _base_digest(lines)
    lang = str(language if language is not None else data.get("video_subtitle_translation_language") or "").strip()

    # If the user ran LLM refinement with word-aligned splitting (or bilingual refinement), use those refined lines directly
    # when they still match the current mix's source digest and active language.
    refined_rec = data.get("subtitle_refined_lines")
    if (
        isinstance(refined_rec, dict)
        and refined_rec.get("source") == digest
        and isinstance(refined_rec.get("lines"), list)
        and refined_rec["lines"]
        and (not lang or not refined_rec.get("language") or refined_rec.get("language") == lang)
    ):
        return [dict(item) for item in refined_rec["lines"]]

    overrides = data.get("subtitle_overrides")
    override_texts: list[str] | None = None
    if (
        isinstance(overrides, dict)
        and overrides.get("source") == digest
        and isinstance(overrides.get("texts"), list)
        and len(overrides["texts"]) == len(lines)
    ):
        override_texts = [str(t or "") for t in overrides["texts"]]

    _lang, rec = active_translation_record(data, lines, language=language)
    trans_texts = [str(t or "") for t in rec["texts"]] if rec is not None else None

    out: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        item = dict(line)
        if override_texts is not None and override_texts[idx].strip():
            if override_texts[idx] != item.get("text"):
                item["text"] = override_texts[idx]
        if trans_texts is not None and trans_texts[idx].strip():
            item["translation"] = trans_texts[idx]
        out.append(item)
    return out


def build_soundstage_rich_lines(
    lines: list[dict[str, Any]],
    data: dict[str, Any],
    settings: dict[str, Any],
    *,
    portrait: bool = False,
) -> list[dict[str, Any]]:
    """Build unified rich-subtitle lines (primary + optional secondary + auto-split) for Soundstage."""
    enriched = attach_translations(lines, data)
    display = normalize_translation_display(
        settings.get("subtitle_translation_display", data.get("video_subtitle_translation_display")),
        default=DEFAULT_TRANSLATION_DISPLAY,
    )
    order = normalize_bilingual_order(
        settings.get("subtitle_bilingual_order", data.get("video_subtitle_bilingual_order")),
        default=DEFAULT_BILINGUAL_ORDER,
    )
    auto_split = settings.get("subtitle_auto_split", data.get("video_subtitle_auto_split")) is not False
    style = str(settings.get("subtitle_style") or "cinema").strip().lower()
    has_trans = any(str(ln.get("translation") or "").strip() for ln in enriched)

    out: list[dict[str, Any]] = []
    for ln in enriched:
        orig = str(ln.get("text") or "").strip()
        trans = str(ln.get("translation") or "").strip()
        start = float(ln.get("start") or 0.0)
        end = float(ln.get("end") or 0.0)
        if end <= start:
            continue
        base = {k: v for k, v in ln.items() if k not in ("translation", "secondary")}
        if display == "translated" and has_trans and trans:
            out.append({**base, "text": trans, "words": None})
        elif display == "bilingual" and has_trans and trans and orig:
            if order == "translation_first":
                out.append({
                    **base,
                    "text": trans,
                    "words": None,
                    "secondary": {"text": orig, "start": start, "end": end, "words": ln.get("words")},
                })
            else:
                out.append({
                    **base,
                    "text": orig,
                    "secondary": {"text": trans, "start": start, "end": end, "words": None},
                })
        else:
            if not orig:
                continue
            out.append({**base, "text": orig})
    return auto_split_long_lines(out, enabled=auto_split, portrait=portrait, style=style)


def subtitle_translations_summary(data: dict[str, Any], lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact summary of cached subtitle translations for the Soundstage project payload."""
    digest = _base_digest(lines) if lines else ""
    cache = data.get("subtitle_translations") if isinstance(data.get("subtitle_translations"), dict) else {}
    available: list[dict[str, Any]] = []
    for lang, rec in cache.items():
        if not isinstance(rec, dict) or not isinstance(rec.get("texts"), list):
            continue
        valid = bool(lines and len(rec["texts"]) == len(lines) and (not rec.get("source") or rec["source"] == digest))
        available.append({
            "language": lang,
            "translator": str(rec.get("translator") or ""),
            "model": str(rec.get("model") or ""),
            "valid": valid,
            "refined": bool(rec.get("refined")),
            "can_revert": bool(rec.get("previous_texts")),
        })
    active_lang, active_rec = active_translation_record(data, lines)
    overrides = data.get("subtitle_overrides") if isinstance(data.get("subtitle_overrides"), dict) else {}
    refined_rec = data.get("subtitle_refined_lines") if isinstance(data.get("subtitle_refined_lines"), dict) else {}
    can_revert = bool(
        (active_rec and active_rec.get("previous_texts"))
        or (overrides.get("previous_texts") and overrides.get("source") == digest)
        or (refined_rec.get("source") == digest and refined_rec.get("lines"))
    )
    return {
        "active_language": active_lang,
        "has_active": active_rec is not None,
        "can_revert": can_revert,
        "languages": available,
    }


def subtitle_boot_payload() -> dict[str, Any]:
    cfg = load_llm_settings()
    return {
        "subtitle_languages": list(TARGET_LANGUAGES),
        "subtitle_translators": list(TRANSLATORS),
        "subtitle_translation_models": list(TRANSLATION_MODELS),
        "default_translation_model": DEFAULT_TRANSLATION_MODEL,
        "global_llm_summary": cfg.summary_label if hasattr(cfg, "summary_label") else cfg.active_model_id,
        "subtitle_refiner_presets": list(REFINER_PRESETS),
    }


def install_subtitle_routes(
    app: FastAPI,
    *,
    api: str,
    store,
    owner_of: Callable[[Request], str],
    project: Callable[[str], tuple[dict, str | None]],
    payload: Callable[..., dict],
    runtime: Callable[[], Any],
    gpu: bool,
) -> None:
    """Install Soundstage subtitle translation, manual edit, and optional LLM refiner routes."""

    @app.post(f"{api}/project/subtitles/translate", include_in_schema=False)
    @guarded
    def translate_project_subtitles(name: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        _, result = project(name)
        if not result:
            raise H3Error("Speak the project first before translating subtitles.")
        tl = timeline_payload(result_settings(result))
        lines = tl.get("lines") or []
        if not lines:
            raise H3Error("This mix has no spoken subtitle lines to translate.")
        language = str(body.get("language") or "").strip()
        if language not in TARGET_LANGUAGES:
            raise H3Error("Choose a subtitle translation language.")
        res = translate_transcript(
            lines=lines,
            target_language=language,
            translator=str(body.get("translator") or TRANSLATOR_LLM),
            model=str(body.get("model") or ""),
            include_context=bool(body.get("include_context", False)),
            gemini_api_key=str(body.get("gemini_api_key") or ""),
            gpu_available=gpu,
            runtime=runtime() if gpu else None,
        )
        digest = _base_digest(lines)
        texts = [str(ln.get("translation") or "") for ln in res.lines]
        do_refine = bool(body.get("refine", False))
        refined_lines = None
        refine_summary = None
        if do_refine:
            enriched = [{**ln, "translation": t} for ln, t in zip(lines, texts, strict=True)]
            ref = refine_subtitles(
                enriched,
                target="bilingual",
                preset=str(body.get("preset") or "natural"),
                instruction=str(body.get("instruction") or ""),
                target_language=language,
                allow_split=bool(body.get("allow_split", True)),
                backend="gemini" if res.translator == "gemini" else "llm",
                model=res.model if res.translator == "gemini" else "",
                gemini_api_key=str(body.get("gemini_api_key") or ""),
            )
            refined_lines = ref.lines
            refine_summary = {
                "model": ref.model,
                "changed_count": ref.changed_count,
                "split_count": ref.split_count,
            }
        with editing(store, name, bump="render") as data:
            cache = dict(data.get("subtitle_translations") or {})
            cache[language] = {
                "source": digest,
                "translator": res.translator,
                "model": res.model,
                "texts": texts,
                "refined": bool(do_refine),
            }
            data["subtitle_translations"] = cache
            data["video_subtitle_translation_language"] = language
            if not data.get("video_subtitle_translation_display"):
                data["video_subtitle_translation_display"] = DEFAULT_TRANSLATION_DISPLAY
            if refined_lines is not None:
                data["subtitle_refined_lines"] = {
                    "source": digest,
                    "language": language,
                    "lines": refined_lines,
                }
            else:
                # Clear stale refined lines when re-translating without refine.
                if isinstance(data.get("subtitle_refined_lines"), dict) and data["subtitle_refined_lines"].get("language") == language:
                    data.pop("subtitle_refined_lines", None)
        out = payload(owner, name)
        if refine_summary is not None:
            out = {**out, "refine_result": refine_summary}
        return out

    @app.put(f"{api}/project/subtitles/translations", include_in_schema=False)
    @guarded
    def save_project_translations(name: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        _, result = project(name)
        if not result:
            raise H3Error("Speak the project first before editing translations.")
        tl = timeline_payload(result_settings(result))
        lines = tl.get("lines") or []
        language = str(body.get("language") or "").strip()
        if body.get("delete"):
            with editing(store, name, bump="render") as data:
                cache = dict(data.get("subtitle_translations") or {})
                cache.pop(language, None)
                data["subtitle_translations"] = cache
                if data.get("video_subtitle_translation_language") == language:
                    data["video_subtitle_translation_language"] = next(iter(cache.keys()), "")
            return payload(owner, name)
        if language not in TARGET_LANGUAGES:
            raise H3Error("Choose a valid subtitle translation language.")
        raw_texts = body.get("texts")
        if not isinstance(raw_texts, list) or len(raw_texts) != len(lines):
            raise H3Error("Provide one translation entry for each spoken line.")
        digest = _base_digest(lines)
        with editing(store, name, bump="render") as data:
            cache = dict(data.get("subtitle_translations") or {})
            prev = cache.get(language) if isinstance(cache.get(language), dict) else {}
            cache[language] = {
                **prev,
                "source": digest,
                "texts": [str(t or "").strip() for t in raw_texts],
            }
            data["subtitle_translations"] = cache
            data["video_subtitle_translation_language"] = language
        return payload(owner, name)

    @app.post(f"{api}/project/subtitles/refine", include_in_schema=False)
    @guarded
    def refine_project_subtitles(name: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        data_snap, result = project(name)
        if not result:
            raise H3Error("Speak the project first before refining subtitles.")
        tl = timeline_payload(result_settings(result))
        lines = tl.get("lines") or []
        if not lines:
            raise H3Error("This mix has no spoken subtitle lines to refine.")
        digest = _base_digest(lines)
        language = str(body.get("language") or data_snap.get("video_subtitle_translation_language") or "").strip()

        if body.get("revert"):
            with editing(store, name, bump="render") as data:
                reverted = False
                if language and isinstance(data.get("subtitle_translations"), dict):
                    rec = data["subtitle_translations"].get(language)
                    if isinstance(rec, dict) and isinstance(rec.get("previous_texts"), list):
                        rec["texts"] = list(rec.pop("previous_texts"))
                        rec["refined"] = False
                        reverted = True
                overrides = data.get("subtitle_overrides")
                if isinstance(overrides, dict) and overrides.get("source") == digest:
                    prev = overrides.pop("previous_texts", None)
                    if isinstance(prev, list):
                        overrides["texts"] = prev
                    else:
                        data.pop("subtitle_overrides", None)
                    reverted = True
                refined_rec = data.get("subtitle_refined_lines")
                if isinstance(refined_rec, dict) and refined_rec.get("source") == digest:
                    prev_lines = refined_rec.get("previous_lines")
                    if isinstance(prev_lines, list) and prev_lines:
                        data["subtitle_refined_lines"] = {
                            "source": digest,
                            "language": refined_rec.get("language", ""),
                            "lines": prev_lines,
                        }
                    else:
                        data.pop("subtitle_refined_lines", None)
                    reverted = True
                if not reverted:
                    raise H3Error("No pre-refinement subtitle backup is available.")
            return {**payload(owner, name), "reverted": True}

        enriched = attach_translations(lines, data_snap, language=language or None)
        has_trans = any(str(ln.get("translation") or "").strip() for ln in enriched)
        target = str(body.get("target") or ("translation" if has_trans else "original")).strip().lower()
        res = refine_subtitles(
            enriched,
            target=target,
            preset=str(body.get("preset") or "natural"),
            instruction=str(body.get("instruction") or ""),
            target_language=language,
            allow_split=body.get("allow_split") if "allow_split" in body else None,
            backend=str(body.get("backend") or "llm"),
            model=str(body.get("model") or ""),
            gemini_api_key=str(body.get("gemini_api_key") or ""),
        )
        with editing(store, name, bump="render") as data:
            if res.split_count > 0 or len(res.lines) != len(lines):
                prev_refined = data.get("subtitle_refined_lines") if isinstance(data.get("subtitle_refined_lines"), dict) else None
                data["subtitle_refined_lines"] = {
                    "source": digest,
                    "language": language,
                    "lines": res.lines,
                    **({"previous_lines": prev_refined["lines"]} if prev_refined and prev_refined.get("source") == digest and prev_refined.get("lines") else {}),
                }
            else:
                if target in ("translation", "bilingual") and language:
                    cache = dict(data.get("subtitle_translations") or {})
                    prev = dict(cache.get(language) or {})
                    prev_texts = prev.get("texts") if isinstance(prev.get("texts"), list) else None
                    cache[language] = {
                        **prev,
                        "source": digest,
                        "texts": [str(ln.get("translation") or "").strip() for ln in res.lines],
                        "refined": True,
                        **({"previous_texts": prev_texts} if prev_texts else {}),
                    }
                    data["subtitle_translations"] = cache
                if target in ("original", "bilingual"):
                    prev_ov = data.get("subtitle_overrides") if isinstance(data.get("subtitle_overrides"), dict) else {}
                    prev_texts = prev_ov.get("texts") if prev_ov.get("source") == digest else [str(ln.get("text") or "") for ln in lines]
                    data["subtitle_overrides"] = {
                        "source": digest,
                        "texts": [str(ln.get("text") or "").strip() for ln in res.lines],
                        "previous_texts": prev_texts,
                    }
                # Keep refined lines with projected word timings in sync when original text changed.
                if target in ("original", "bilingual") and any(ln.get("words") for ln in res.lines):
                    data["subtitle_refined_lines"] = {
                        "source": digest,
                        "language": language,
                        "lines": res.lines,
                    }
        return {
            **payload(owner, name),
            "refine_result": {
                "model": res.model,
                "target": res.target,
                "preset": res.preset,
                "changed_count": res.changed_count,
                "split_count": res.split_count,
            },
        }
