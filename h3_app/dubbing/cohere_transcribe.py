"""Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`) client, weight layout, and text helpers backed by unified `h3-serve`."""

from __future__ import annotations

import base64
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable

import numpy as np

from h3_app.errors import H3Error
from h3_app.serve.audio_io import decode_audio_to_mono_16k, encode_pcm16_wav
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

from . import segments as segment_tools, tools

LABEL = "Cohere Transcribe 2.0"
FAMILY = "cohere_transcribe"
MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
MODEL_REPO = MODEL_ID
MODEL_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"
SAMPLE_RATE = 16000
BATCH_SIZE = 8
VAD_MERGE_GAP = 0.35
MIN_SPAN_SECONDS = 0.2
TRANSCRIPT_MODES = ("verbatim", "clean")
DEFAULT_TRANSCRIPT_MODE = "verbatim"
LOAD_HEADROOM_MIB = 6.0 * 1024.0

REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
)

# All 14 languages supported by CohereLabs/cohere-transcribe-2.0.
LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "vi": "Vietnamese",
    "zh": "Chinese",
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "ara": "ar",
    "deu": "de",
    "ger": "de",
    "ell": "el",
    "gre": "el",
    "eng": "en",
    "spa": "es",
    "fra": "fr",
    "fre": "fr",
    "ita": "it",
    "jp": "ja",
    "jpn": "ja",
    "kor": "ko",
    "nld": "nl",
    "dut": "nl",
    "pol": "pl",
    "por": "pt",
    "vie": "vi",
    "mandarin": "zh",
    "zho": "zh",
    "zh-cn": "zh",
    "zh-tw": "zh",
    "zh-hans": "zh",
    "zh-hant": "zh",
    "chinese (mandarin)": "zh",
}
_LANGUAGE_NAMES: dict[str, str] = {name.casefold(): code for code, name in LANGUAGES.items()}
_AUTO_LANGUAGES = frozenset({"", "auto", "auto-detect", "unknown"})
_NO_SPACE_LANGS = frozenset({"ja", "zh"})

LINE_PAUSE_SECONDS = 0.8
MAX_LINE_SECONDS = 12.0
MAX_LINE_CHARS = 90
SENTENCE_END = re.compile(r"[.!?。！？…;；]$")
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
KANA = re.compile(r"[぀-ヿ]")
HANGUL = re.compile(r"[가-힯]")
HAN = re.compile(r"[㐀-鿿]")
CJK_OR_PUNCTUATION = re.compile(r"[　-ヿ㐀-鿿가-힯＀-￯]")
_STANDALONE_PUNCT = re.compile(r"^[,.;:!?%)\]}，。？！；：、…—–]+$")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")

_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "English": frozenset({
        "the", "and", "that", "this", "with", "for", "are", "was", "have", "you", "they",
        "from", "not", "but", "what", "when", "there", "been", "would", "could", "your",
    }),
    "French": frozenset({
        "les", "des", "une", "est", "dans", "pour", "pas", "vous", "nous", "mais", "avec",
        "sur", "tout", "comme", "c'est", "sont", "qui", "elle", "aussi", "très",
    }),
    "German": frozenset({
        "der", "die", "das", "und", "ist", "nicht", "ich", "sie", "wir", "ein", "eine",
        "mit", "auf", "für", "auch", "aber", "noch", "wie", "sind", "oder",
    }),
    "Spanish": frozenset({
        "los", "las", "una", "por", "para", "pero", "está", "muy", "más", "todo", "esto",
        "ella", "ellos", "donde", "porque", "también", "nosotros", "ustedes",
    }),
    "Portuguese": frozenset({
        "não", "mais", "isso", "está", "são", "você", "eles", "elas", "muito", "também",
        "quando", "pelo", "pela", "então", "aqui", "ainda", "sempre",
    }),
    "Italian": frozenset({
        "che", "non", "per", "sono", "anche", "questo", "quello", "molto", "tutto", "dalla",
        "della", "degli", "delle", "perché", "quando", "abbiamo", "siamo",
    }),
}

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def merge_spans(spans, gap: float) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted((float(s), float(e)) for s, e in spans if float(e) > float(s)):
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def infer_language_from_text(text: str) -> str:
    """Infer a supported Desert Ant Align language from transcript script/stopwords when Auto-detect is used."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    if KANA.search(raw):
        return "Japanese"
    if HANGUL.search(raw):
        return "Korean"
    if HAN.search(raw):
        return "Chinese"
    tokens = [w.lower() for w in _LATIN_WORD_RE.findall(raw)]
    if not tokens:
        return ""
    scores: dict[str, int] = {lang: 0 for lang in _LATIN_STOPWORDS}
    for tok in tokens:
        for lang, words in _LATIN_STOPWORDS.items():
            if tok in words:
                scores[lang] += 1
    if any(ch in raw for ch in ("¿", "¡", "ñ", "Ñ")):
        scores["Spanish"] += 2
    if any(ch in raw for ch in ("ß", "ä", "ö", "ü", "Ä", "Ö", "Ü")):
        scores["German"] += 2
    if any(ch in raw for ch in ("ã", "õ", "Ã", "Õ")):
        scores["Portuguese"] += 2
    if any(ch in raw for ch in ("œ", "Œ", "ê", "î", "ô", "û")):
        scores["French"] += 1
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_lang, best_score = ranked[0]
    second_score = ranked[1][1]
    if best_score >= 1 and best_score > second_score:
        return best_lang
    return ""


def bundle_dir(models_dir: str | Path) -> Path:
    return Path(models_dir) / "dubbing" / "cohere-transcribe-2.0"


def weights_ready(models_dir: str | Path) -> bool:
    root = bundle_dir(models_dir)
    return all((root / name).is_file() for name in REQUIRED_FILES)


def download(models_dir: str) -> None:
    """Fetch the pinned Cohere Transcribe 2.0 checkpoint once."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    target = bundle_dir(models)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["*.json", "*.jinja", "model.safetensors", "alignment_tokenizer/*"],
        local_dir=str(target),
    )
    if not weights_ready(models):
        raise RuntimeError("Cohere Transcribe 2.0 download finished without its model files.")


def parse_language(requested: str | None) -> tuple[str | None, bool]:
    """Resolve a language name/code to ``(iso_code_or_None, supported)``.

    Auto-detect inputs return ``(None, True)``; unsupported explicit languages return ``(None, False)``.
    """
    key = str(requested or "").strip().casefold().replace("_", "-")
    if key in _AUTO_LANGUAGES:
        return None, True
    code = (
        key if key in LANGUAGES
        else _LANGUAGE_ALIASES.get(key) or _LANGUAGE_NAMES.get(key)
    )
    if code is None and "-" in key:
        base = key.split("-", 1)[0]
        code = base if base in LANGUAGES else _LANGUAGE_ALIASES.get(base)
    return (code, True) if code is not None else (None, False)


def validate_transcript_mode(mode: str | None) -> str:
    cleaned = str(mode or DEFAULT_TRANSCRIPT_MODE).strip().lower()
    if cleaned not in TRANSCRIPT_MODES:
        raise ValueError(f"Unsupported Cohere transcript mode: {mode!r} (expected 'verbatim' or 'clean').")
    return cleaned


def _is_cjk_or_kana(text: str) -> bool:
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return False
    cjk_count = sum(1 for ch in chars if CJK.match(ch))
    return cjk_count * 2 >= len(chars)


def join_words(words) -> str:
    """Join word tokens: CJK characters and closing punctuation attach without spaces."""
    text = ""
    for word in (str(w).strip() for w in words):
        if not word:
            continue
        attach = (
            not text
            or bool(CJK_OR_PUNCTUATION.match(text[-1]))
            or bool(CJK.match(word))
            or bool(re.match(r"^[,.;:!?%)\]}、-〿！-／：-？]", word))
        )
        text += word if attach else " " + word
    return text.strip()


def join_chunk_texts(texts: list[str], language_code: str | None) -> str:
    non_empty = [str(t or "").strip() for t in texts if str(t or "").strip()]
    if not non_empty:
        return ""
    no_space = language_code in _NO_SPACE_LANGS or (
        language_code is None and _is_cjk_or_kana("".join(non_empty))
    )
    return ("" if no_space else " ").join(non_empty)


def normalize_word_chunks(
    chunks,
    *,
    offset: float = 0.0,
    duration_limit: float | None = None,
) -> list[dict]:
    """Normalize Cohere ``align_word_timestamps`` chunks into ``{"text", "start", "end"}`` dicts."""
    words: list[dict] = []
    for raw in chunks or ():
        if not isinstance(raw, dict):
            continue
        token = str(raw.get("text") or "").strip()
        ts = raw.get("timestamp")
        if not token or not isinstance(ts, (list, tuple)) or len(ts) < 2:
            continue
        try:
            start = float(ts[0])
            end = float(ts[1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        start = max(0.0, offset + start)
        end = max(start, offset + end)
        if duration_limit is not None:
            start = min(start, duration_limit)
            end = min(max(start, end), duration_limit)
        start = round(start, 3)
        end = round(end, 3)
        if words and _STANDALONE_PUNCT.fullmatch(token):
            words[-1]["text"] += token
            words[-1]["end"] = max(words[-1]["end"], end)
            continue
        words.append({"text": token, "start": start, "end": end})
    return words


def proportional_lines(start: float, end: float, text: str) -> list[dict]:
    """Subtitle-sized lines for a span without word timing, timed by their share of text."""
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?;。！？；…])\s*", str(text or ""))
        if part.strip()
    ]
    if not sentences:
        return []
    groups: list[str] = []
    for sentence in sentences:
        if groups and len(groups[-1]) + len(sentence) < MAX_LINE_CHARS:
            groups[-1] = join_words([groups[-1], sentence])
        else:
            groups.append(sentence)
    total = sum(len(group) for group in groups) or 1
    lines: list[dict] = []
    cursor = float(start)
    end_f = max(float(end), cursor)
    for group in groups:
        stop = min(end_f, cursor + (end_f - cursor) * len(group) / total)
        lines.append({"start": round(cursor, 3), "end": round(stop, 3), "text": group})
        cursor = stop
    return lines


def words_to_segments(
    words: list[dict],
    *,
    pause_gap: float = LINE_PAUSE_SECONDS,
    max_seconds: float = MAX_LINE_SECONDS,
    max_chars: int = MAX_LINE_CHARS,
) -> list[dict]:
    """Group word timestamps into readable subtitle/dubbing lines."""
    lines: list[dict] = []
    current: list[dict] = []

    def close() -> None:
        if not current:
            return
        text = join_words([w["text"] for w in current])
        if text:
            lines.append({
                "start": round(float(current[0]["start"]), 3),
                "end": round(float(current[-1]["end"]), 3),
                "text": text,
            })
        current.clear()

    for word in words:
        if current:
            prev = current[-1]
            span = float(word["end"]) - float(current[0]["start"])
            gap = float(word["start"]) - float(prev["end"])
            prospective = join_words([*(w["text"] for w in current), word["text"]])
            if gap > pause_gap or span > max_seconds or len(prospective) > max_chars:
                close()
        current.append(word)
        if SENTENCE_END.search(str(word["text"])):
            close()
    close()
    return lines


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_COHERE_TRANSCRIBE_LOG_DIR") or runtime.output_dir / "cohere_transcribe")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def stop() -> bool:
    """Sleep the Cohere Transcribe 2.0 runner in `h3-serve` so its VRAM is reclaimed."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        active = list(_LOADED_MODELS)
        rt = _LAST_RUNTIME
        _LOADED_MODELS.clear()
    if not active or rt is None:
        return False
    mgr = shared_h3_serve(rt)
    slept = False
    for mid in active:
        slept = mgr.sleep_model(mid) or slept
    return slept


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by sleeping the Cohere Transcribe 2.0 runner."""
    if family not in {FAMILY, tools.FAMILY_ANALYZE, "podcast_align"}:
        stop()


def ensure_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    models = models_dir(runtime)
    root = bundle_dir(models)
    if weights_ready(models):
        return root
    if report is not None:
        report(f"Downloading {LABEL} weights…")
    token = hf_token
    if not token:
        from h3_models import resolve_hf_token

        token = resolve_hf_token()
    prev_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        if token:
            os.environ["HF_TOKEN"] = token
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        download(str(models))
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    from h3_app.gpu_runtime import persist_caches

    persist_caches()
    return root


def resolve_language(language: str | None) -> str | None:
    """Resolve ``language`` to a Cohere ISO code or ``None`` (auto-detect); raise H3Error if unsupported."""
    code, supported = parse_language(language)
    if not supported:
        names = ", ".join(sorted(LANGUAGES.values()))
        raise H3Error(
            f"Cohere Transcribe 2.0 does not support language {str(language).strip()!r}. "
            f"Choose Auto-detect or one of its 14 languages: {names}."
        )
    return code


def normalize_transcript_mode(mode: str | None) -> str:
    try:
        return validate_transcript_mode(mode)
    except ValueError as exc:
        raise H3Error(str(exc)) from exc


def _detect_speech_spans(
    runtime,
    samples: np.ndarray,
    audio_path: Path,
    *,
    duration: float,
    merge_gap: float,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> list[tuple[float, float]]:
    try:
        from omnivad import OmniVAD
    except ImportError:
        reply = tools.run(
            "detect_speech",
            {
                "audio": str(audio_path.resolve()),
                "merge_gap": float(merge_gap),
                "min_span_seconds": float(MIN_SPAN_SECONDS),
            },
            runtime,
            free_gpu=None,
            hf_token=hf_token,
            report=report,
        )
        return [(float(s), float(e)) for s, e in (reply.get("spans") or ()) if float(e) > float(s)]

    if report is not None:
        report("Detecting speech turns with OmniVAD")
    vad = OmniVAD()
    try:
        result = vad.detect(
            samples,
            sample_rate=SAMPLE_RATE,
            chunk_seconds=600 if duration > 600 else 0,
            overlap_seconds=2.0,
        )
    finally:
        close = getattr(vad, "close", None)
        if close is not None:
            close()
    raw_spans = [
        (max(0.0, float(s)), min(duration, float(e)))
        for s, e in (result.get("timestamps") or ())
        if float(e) > float(s)
    ]
    merged = merge_spans(raw_spans, max(0.0, float(merge_gap)))
    return [(s, e) for s, e in merged if e - s >= MIN_SPAN_SECONDS]


def _shift_words(words: list[dict[str, Any]], offset: float, limit: float) -> list[dict[str, Any]]:
    shifted: list[dict[str, Any]] = []
    for w in words or ():
        if not isinstance(w, dict):
            continue
        txt = str(w.get("text") or "").strip()
        if not txt:
            continue
        st = round(min(limit, max(0.0, float(w["start"]) + offset)), 3)
        en = round(min(limit, max(st, float(w["end"]) + offset)), 3)
        shifted.append({"text": txt, "start": st, "end": en})
    return shifted


def _assemble_transcript_from_clip_results(
    spans: list[tuple[float, float]],
    clip_results: list[dict[str, Any]],
    *,
    lang_code: str | None,
    use_vad: bool,
    duration: float,
) -> dict[str, Any]:
    lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""
    all_texts: list[str] = []
    segments: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []

    for (span_start, span_end), entry in zip(spans, clip_results):
        span_text = str(entry.get("text") or "").strip()
        if not span_text:
            continue
        all_texts.append(span_text)
        raw_chunks = list(entry.get("chunks") or ())

        if not use_vad and len(raw_chunks) > 1:
            for ch in raw_chunks:
                c_text = str(ch.get("text") or "").strip()
                if not c_text:
                    continue
                c_start = round(float(span_start) + float(ch.get("start") or 0.0), 3)
                c_end = round(min(float(span_end), float(span_start) + float(ch.get("end") or 0.0)), 3)
                c_words = _shift_words(list(ch.get("words") or ()), float(span_start), c_end)
                c_lines = (
                    words_to_segments(c_words)
                    if c_words
                    else proportional_lines(c_start, c_end, c_text)
                )
                segments.extend(c_lines)
                all_words.extend(c_words)
                groups.append({
                    "start": c_start,
                    "end": c_end,
                    "text": c_text,
                    "language": lang_name,
                    "lines": c_lines,
                    "words": c_words,
                })
            continue

        span_words: list[dict[str, Any]] = []
        pending_words: list[dict[str, Any]] = []
        span_lines: list[dict[str, Any]] = []
        if raw_chunks:
            for ch in raw_chunks:
                c_text = str(ch.get("text") or "").strip()
                c_start = float(span_start) + float(ch.get("start") or 0.0)
                c_end = min(float(span_end), float(span_start) + float(ch.get("end") or 0.0))
                c_words = _shift_words(list(ch.get("words") or ()), float(span_start), c_end)
                if c_words:
                    span_words.extend(c_words)
                    pending_words.extend(c_words)
                elif c_text:
                    if pending_words:
                        span_lines.extend(words_to_segments(pending_words))
                        pending_words = []
                    span_lines.extend(proportional_lines(c_start, c_end, c_text))
            if pending_words:
                span_lines.extend(words_to_segments(pending_words))
        else:
            span_words = _shift_words(list(entry.get("words") or ()), float(span_start), float(span_end))
            if span_words:
                span_lines.extend(words_to_segments(span_words))

        if not span_lines:
            span_lines = proportional_lines(span_start, span_end, span_text)
        segments.extend(span_lines)
        all_words.extend(span_words)
        groups.append({
            "start": round(float(span_start), 3),
            "end": round(float(span_end), 3),
            "text": span_text,
            "language": lang_name,
            "lines": span_lines,
            "words": span_words,
        })

    full_text = join_chunk_texts(all_texts, lang_code)
    detected_language = lang_name or infer_language_from_text(full_text)
    if detected_language:
        for group in groups:
            if not group.get("language"):
                group["language"] = detected_language
    if not segments and full_text:
        segments = proportional_lines(0.0, duration, full_text)

    return {
        "text": full_text,
        "language": detected_language,
        "segments": segments,
        "words": all_words,
        "groups": groups,
        "spans": len(spans),
    }


def transcribe(
    runtime,
    audio: str | Path,
    *,
    language: str | None = "",
    align_words: bool = True,
    transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
    use_vad: bool = True,
    merge_gap: float = VAD_MERGE_GAP,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Transcribe ``audio`` with Cohere Transcribe 2.0 (+ OmniVAD and 10 ms native word timestamps via `h3-serve`)."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches, register_local_gpu_worker
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    src = Path(audio)
    if not src.is_file():
        raise H3Error(f"Audio file not found: {src}")
    lang_code = resolve_language(language)
    mode = normalize_transcript_mode(transcript_mode)
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("cohere_transcribe"):
        raise H3Error(CPU_ONLY_MESSAGE)

    progress = report or (lambda _m: None)
    progress("Loading audio for Cohere Transcribe 2.0")
    samples, _sha = decode_audio_to_mono_16k(src.read_bytes())
    duration = float(len(samples)) / float(SAMPLE_RATE)
    lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""
    if len(samples) == 0:
        return {"text": "", "language": lang_name, "segments": [], "words": [], "groups": [], "spans": 0}

    if use_vad:
        spans = _detect_speech_spans(
            runtime,
            samples,
            src,
            duration=duration,
            merge_gap=float(merge_gap),
            hf_token=hf_token,
            report=report,
        )
        if not spans:
            return {"text": "", "language": lang_name, "segments": [], "words": [], "groups": [], "spans": 0}
    else:
        spans = [(0.0, duration)]

    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        root = ensure_weights(runtime, hf_token=hf_token, report=report)
        register_local_gpu_worker(FAMILY, stop)
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        root = Path(MODEL_REPO)

    mgr.ensure_model_ready(
        model_id=MODEL_REPO,
        kind="cohere_transcribe",
        model_path=root,
        estimated_footprint_mib=LOAD_HEADROOM_MIB,
        free_gpu=free_gpu,
        progress=progress,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(MODEL_REPO)

    clip_results: list[dict[str, Any]] = []
    for w0 in range(0, len(spans), BATCH_SIZE):
        window = spans[w0 : w0 + BATCH_SIZE]
        if use_vad:
            progress(
                f"Transcribing speech turns {w0 + 1}-{w0 + len(window)} of {len(spans)} with Cohere Transcribe 2.0"
                + (" (10 ms word timing)" if align_words else "")
            )
        else:
            progress(
                "Transcribing audio with Cohere Transcribe 2.0"
                + (" (10 ms word timing)" if align_words else "")
            )
        http_clips = [
            {
                "audio": base64.b64encode(
                    encode_pcm16_wav(
                        samples[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)],
                        SAMPLE_RATE,
                    )
                ).decode("ascii"),
                "align_words": bool(align_words),
            }
            for s, e in window
        ]
        resp = mgr.post_json(
            "/v1/audio/transcriptions",
            {
                "model": MODEL_REPO,
                "clips": http_clips,
                "language": lang_code or "auto",
                "transcript_mode": mode,
                "align_words": bool(align_words),
                "response_format": "verbose_json",
            },
            timeout=runtime.generation_timeout,
        )
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve Cohere Transcribe 2.0 failed (HTTP {resp.status_code}): {resp.text[:400]}")
        clip_results.extend(list(resp.json().get("clips") or ()))

    persist_caches()
    return _assemble_transcript_from_clip_results(
        spans,
        clip_results,
        lang_code=lang_code,
        use_vad=use_vad,
        duration=duration,
    )


def transcribe_for_dubbing(
    runtime,
    audio: str | Path,
    *,
    language: str | None = "",
    transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
    use_vad: bool = True,
    merge_gap: float = VAD_MERGE_GAP,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Transcribe ``audio`` into a Dubbing transcript dict with OmniVAD groups and native 10 ms words."""
    reply = transcribe(
        runtime,
        audio,
        language=language,
        align_words=True,
        transcript_mode=transcript_mode,
        use_vad=use_vad,
        merge_gap=merge_gap,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    raw_segments = list(reply.get("segments") or [])
    if not raw_segments:
        raise H3Error("No speech was found in this source.")
    segments = segment_tools.normalize(
        {"start": seg["start"], "end": seg["end"], "source": seg["text"]}
        for seg in raw_segments
    )
    if not segments:
        raise H3Error("No speech was found in this source.")
    words = [
        {
            "text": str(w["text"]),
            "start": float(w["start"]),
            "end": float(w["end"]),
            "speaker": segment_tools.DEFAULT_SPEAKER,
        }
        for w in (reply.get("words") or [])
        if isinstance(w, dict) and str(w.get("text") or "").strip()
    ]
    return {
        "segments": segments,
        "words": words,
        "groups": list(reply.get("groups") or []),
        "speakers": {segment_tools.DEFAULT_SPEAKER: "Single voice (Cohere Transcribe 2.0)"},
        "language": str(reply.get("language") or ""),
    }


__all__ = [
    "BATCH_SIZE",
    "DEFAULT_TRANSCRIPT_MODE",
    "FAMILY",
    "LABEL",
    "LANGUAGES",
    "LINE_PAUSE_SECONDS",
    "MAX_LINE_CHARS",
    "MAX_LINE_SECONDS",
    "MIN_SPAN_SECONDS",
    "MODEL_ID",
    "MODEL_REPO",
    "MODEL_REVISION",
    "REQUIRED_FILES",
    "RequestFailed",
    "SAMPLE_RATE",
    "TRANSCRIPT_MODES",
    "VAD_MERGE_GAP",
    "bundle_dir",
    "download",
    "ensure_weights",
    "infer_language_from_text",
    "join_chunk_texts",
    "join_words",
    "loaded_models",
    "log_dir",
    "merge_spans",
    "models_dir",
    "normalize_transcript_mode",
    "normalize_word_chunks",
    "parse_language",
    "proportional_lines",
    "release_for_job",
    "resolve_language",
    "stop",
    "transcribe",
    "transcribe_for_dubbing",
    "validate_transcript_mode",
    "weights_ready",
    "words_to_segments",
]
