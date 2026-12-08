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


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.model = None
        self.processor = None

    @property
    def loaded(self) -> list[str]:
        return ["cohere_transcribe"] if self.model is not None else []

    def load_model(self):
        if self.model is not None and self.processor is not None:
            return self.model, self.processor
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("Cohere Transcribe 2.0 requires an available CUDA GPU.")
        root = bundle_dir(self.models_dir)
        if not weights_ready(self.models_dir):
            raise RuntimeError(f"Cohere Transcribe 2.0 weights are missing in {root}.")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(root),
            dtype=dtype,
            local_files_only=True,
        ).to("cuda:0").eval()
        return self.model, self.processor

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_audio(self, audio_path: Path):
        import librosa
        import numpy as np
        import soundfile

        samples, rate = soundfile.read(str(audio_path), dtype="float32")
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if rate != SAMPLE_RATE and len(samples) > 0:
            samples = librosa.resample(samples, orig_sr=rate, target_sr=SAMPLE_RATE)
        return np.ascontiguousarray(samples, dtype=np.float32)

    @staticmethod
    def _speech_spans(audio_16k, duration: float) -> list[tuple[float, float]]:
        from omnivad import OmniVAD

        vad = OmniVAD()
        try:
            result = vad.detect(
                audio_16k,
                sample_rate=SAMPLE_RATE,
                chunk_seconds=600 if duration > 600 else 0,
                overlap_seconds=2.0,
            )
        finally:
            close = getattr(vad, "close", None)
            if close is not None:
                close()
        return [(max(0.0, float(s)), min(duration, float(e))) for s, e in result.get("timestamps") or [] if e > s]

    def _transcribe_span_window(
        self,
        model,
        processor,
        samples,
        span_window: list[tuple[float, float]],
        *,
        lang_code: str | None,
        transcript_mode: str,
        align_words: bool,
        batch_size: int,
        use_vad: bool,
        window_offset: int,
        total_spans: int,
        report,
    ) -> tuple[list[str], list[dict], list[dict], list[dict]]:
        import torch

        clips = [samples[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)] for s, e in span_window]
        audio_arg = clips[0] if len(clips) == 1 else clips
        inputs = processor.apply_transcription_request(
            audio_arg,
            language=lang_code,
            transcript_mode=transcript_mode,
        )
        input_features = inputs["input_features"]
        attention_mask = inputs["attention_mask"]
        decoder_input_ids = inputs["decoder_input_ids"]
        total_rows = int(input_features.shape[0])

        raw_chunk_index = inputs.get("audio_chunk_index")
        if raw_chunk_index is None:
            if len(span_window) == 1:
                raw_chunk_index = [(0, i) for i in range(total_rows)]
            else:
                raw_chunk_index = [(i, None) for i in range(total_rows)]

        hop_duration = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
        row_durations = (attention_mask.sum(-1).float() * hop_duration).tolist()

        per_sample_cursor = [float(s) for s, _ in span_window]
        row_bounds: list[tuple[int, float, float]] = []
        for row_idx, (sample_idx, _chunk_idx) in enumerate(raw_chunk_index):
            s_idx = int(sample_idx)
            r_start = per_sample_cursor[s_idx]
            dur = float(row_durations[row_idx])
            per_sample_cursor[s_idx] = r_start + dur
            r_end = min(float(span_window[s_idx][1]), r_start + dur)
            row_bounds.append((s_idx, r_start, r_end))

        per_sample_chunks: list[list[tuple[float, float, str, list[dict]]]] = [[] for _ in span_window]
        for first in range(0, total_rows, batch_size):
            stop = min(first + batch_size, total_rows)
            if use_vad:
                span_a = window_offset + 1
                span_b = window_offset + len(span_window)
                report(
                    f"Transcribing speech turns {span_a}-{span_b} of {total_spans} with Cohere Transcribe 2.0"
                    + (" (10 ms word timing)" if align_words else "")
                )
            else:
                report(
                    f"Transcribing audio chunks {first + 1}-{stop} of {total_rows} with Cohere Transcribe 2.0"
                    + (" (10 ms word timing)" if align_words else "")
                )
            b_mask = attention_mask[first:stop]
            max_frames = max(1, int(b_mask.sum(-1).max().item()))
            b_feats = input_features[first:stop, :max_frames].to(device=model.device, dtype=model.dtype)
            b_mask_dev = b_mask[:, :max_frames].to(device=model.device)
            b_dec = decoder_input_ids[first:stop].to(device=model.device)

            with torch.inference_mode():
                outputs = model.generate(
                    input_features=b_feats,
                    attention_mask=b_mask_dev,
                    decoder_input_ids=b_dec,
                    return_alignment_logits=align_words,
                )

            sequences = outputs.sequences if align_words else outputs
            decoded = processor.decode(sequences, skip_special_tokens=True)
            batch_texts = [decoded] if isinstance(decoded, str) else list(decoded)

            aligned_batch = None
            if align_words:
                try:
                    aligned_batch = processor.align_word_timestamps(
                        batch_texts,
                        outputs.alignment_logits,
                        b_mask_dev,
                        language=lang_code,
                    )
                    if isinstance(aligned_batch, dict):
                        aligned_batch = [aligned_batch]
                except Exception:
                    traceback.print_exc()
                    aligned_batch = None

            for local_idx, chunk_text in enumerate(batch_texts):
                row_idx = first + local_idx
                s_idx, c_start, c_end = row_bounds[row_idx]
                chunk_words: list[dict] = []
                if aligned_batch is not None and local_idx < len(aligned_batch):
                    entry = aligned_batch[local_idx]
                    chunk_words = normalize_word_chunks(
                        entry.get("chunks") if isinstance(entry, dict) else None,
                        offset=c_start,
                        duration_limit=c_end,
                    )
                per_sample_chunks[s_idx].append((c_start, c_end, str(chunk_text or "").strip(), chunk_words))

        window_texts: list[str] = []
        window_segments: list[dict] = []
        window_words: list[dict] = []
        window_groups: list[dict] = []
        lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""

        for s_idx, (span_start, span_end) in enumerate(span_window):
            chunks = per_sample_chunks[s_idx]
            span_text = join_chunk_texts([text for _, _, text, _ in chunks], lang_code)
            if not span_text:
                continue
            window_texts.append(span_text)
            if not use_vad and len(chunks) > 1:
                # Without VAD, keep each ≤35s chunk as its own refinement group so Align windows stay small.
                for c_start, c_end, c_text, c_words in chunks:
                    if not c_text:
                        continue
                    c_lines = words_to_segments(c_words) if c_words else proportional_lines(c_start, c_end, c_text)
                    window_segments.extend(c_lines)
                    window_words.extend(c_words)
                    window_groups.append({
                        "start": round(c_start, 3),
                        "end": round(c_end, 3),
                        "text": c_text,
                        "language": lang_name,
                        "lines": c_lines,
                        "words": c_words,
                    })
                continue

            span_words: list[dict] = []
            pending_words: list[dict] = []
            span_lines: list[dict] = []
            for c_start, c_end, c_text, c_words in chunks:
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
            if not span_lines:
                span_lines = proportional_lines(span_start, span_end, span_text)
            window_segments.extend(span_lines)
            window_words.extend(span_words)
            window_groups.append({
                "start": round(float(span_start), 3),
                "end": round(float(span_end), 3),
                "text": span_text,
                "language": lang_name,
                "lines": span_lines,
                "words": span_words,
            })

        return window_texts, window_segments, window_words, window_groups

    def transcribe(self, request: dict, *, emit=None) -> dict:
        report = emit or (lambda _msg: None)
        audio_path = Path(str(request["audio"]))
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        lang_code, supported = resolve_language(request.get("language"))
        if not supported:
            raise ValueError(
                f"Cohere Transcribe 2.0 does not support language {request.get('language')!r}. "
                f"Supported: {', '.join(sorted(LANGUAGES.values()))}."
            )
        transcript_mode = normalize_transcript_mode(request.get("transcript_mode"))
        align_words = bool(request.get("align_words", True))
        use_vad = bool(request.get("use_vad", True))
        merge_gap = max(0.0, float(request.get("merge_gap", VAD_MERGE_GAP)))

        report("Loading audio for Cohere Transcribe 2.0")
        samples = self._load_audio(audio_path)
        duration = len(samples) / SAMPLE_RATE
        lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""
        if len(samples) == 0:
            return {"text": "", "language": lang_name, "segments": [], "words": [], "groups": [], "spans": 0}

        if use_vad:
            report("Detecting speech turns with OmniVAD")
            spans = merge_spans(self._speech_spans(samples, duration), merge_gap)
            spans = [(s, e) for s, e in spans if e - s >= MIN_SPAN_SECONDS]
            if not spans:
                return {"text": "", "language": lang_name, "segments": [], "words": [], "groups": [], "spans": 0}
        else:
            spans = [(0.0, duration)]

        report("Loading Cohere Transcribe 2.0 weights")
        model, processor = self.load_model()

        batch_size = max(1, int(request.get("batch_size") or BATCH_SIZE))
        all_texts: list[str] = []
        segments: list[dict] = []
        all_words: list[dict] = []
        groups: list[dict] = []

        for window_offset in range(0, len(spans), batch_size):
            span_window = spans[window_offset:window_offset + batch_size]
            w_texts, w_segments, w_words, w_groups = self._transcribe_span_window(
                model,
                processor,
                samples,
                span_window,
                lang_code=lang_code,
                transcript_mode=transcript_mode,
                align_words=align_words,
                batch_size=batch_size,
                use_vad=use_vad,
                window_offset=window_offset,
                total_spans=len(spans),
                report=report,
            )
            all_texts.extend(w_texts)
            segments.extend(w_segments)
            all_words.extend(w_words)
            groups.extend(w_groups)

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

    def handle(self, request: dict, *, emit=None) -> dict:
        op = request.get("op")
        if op == "transcribe":
            return self.transcribe(request, emit=emit)
        if op == "load":
            self.load_model()
            return {}
        if op == "unload":
            self.unload()
            return {}
        if op == "ping":
            return {}
        raise ValueError(f"Unknown Cohere Transcribe 2.0 request: {op!r}")


def serve(models_dir: str, requests=None, replies=None) -> None:
    from h3_app.workers.protocol import serve_worker

    serve_worker(Worker, models_dir, requests, replies)


if __name__ == "__main__":
    # The isolated interpreter launches this file by path (`h3_app/dubbing/cohere_transcribe_worker.py`).
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    if sys.argv[1] == "download":
        download(sys.argv[2])
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    else:
        raise SystemExit(f"Unknown command: {sys.argv[1]}")
