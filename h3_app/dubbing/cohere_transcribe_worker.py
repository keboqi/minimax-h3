"""Standalone entry point: run only with the isolated Cohere Transcribe 2.0 interpreter.

Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`) uses `cohere_asr_v2`, added on
Hugging Face Transformers main, so it runs in its own isolated venv beside ComfyUI and the
Dub & Translate tools worker.

``serve`` keeps `CohereAsrV2ForConditionalGeneration` and `CohereAsrV2Processor` resident on
CUDA until the parent stops the process. Requests arrive one JSON line at a time on stdin;
replies go to the original stdout, and everything else goes to stderr (the log). Serving runs
offline; ``download`` fetches the pinned checkpoint once beforehand.

The parent imports this module for its constants and pure helpers, so keep heavy imports inside
functions.
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import re
import sys
import traceback

MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
MODEL_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"
SAMPLE_RATE = 16000
BATCH_SIZE = 8
VAD_MERGE_GAP = 0.35
MIN_SPAN_SECONDS = 0.2
TRANSCRIPT_MODES = ("verbatim", "clean")
DEFAULT_TRANSCRIPT_MODE = "verbatim"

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

# Lightweight stopwords for Desert Ant Align's 6 Latin languages when Cohere runs with Auto-detect.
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
        "della", "degli", "delle", "perché", "quando", "degli", "abbiamo", "siamo",
    }),
}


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


def resolve_language(requested: str | None) -> tuple[str | None, bool]:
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


def normalize_transcript_mode(mode: str | None) -> str:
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


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if len(sys.argv) >= 3 and sys.argv[1] == "download":
        download(sys.argv[2])
    else:
        raise SystemExit("Usage: cohere_transcribe_worker.py download <models_dir>")
