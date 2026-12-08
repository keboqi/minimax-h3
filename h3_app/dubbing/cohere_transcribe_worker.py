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
CJK_OR_PUNCTUATION = re.compile(r"[　-ヿ㐀-鿿가-힯＀-￯]")
_STANDALONE_PUNCT = re.compile(r"^[,.;:!?%)\]}，。？！；：、…—–]+$")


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

    def transcribe(self, request: dict, *, emit=None) -> dict:
        import torch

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

        report("Loading audio for Cohere Transcribe 2.0")
        samples = self._load_audio(audio_path)
        duration = len(samples) / SAMPLE_RATE
        lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""
        if len(samples) == 0:
            return {"text": "", "language": lang_name, "segments": [], "words": []}

        report("Loading Cohere Transcribe 2.0 weights")
        model, processor = self.load_model()

        report("Preparing audio features for Cohere Transcribe 2.0")
        inputs = processor.apply_transcription_request(
            samples,
            language=lang_code,
            transcript_mode=transcript_mode,
        )
        input_features = inputs["input_features"]
        attention_mask = inputs["attention_mask"]
        decoder_input_ids = inputs["decoder_input_ids"]

        hop_duration = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
        chunk_durations = (attention_mask.sum(-1).float() * hop_duration).tolist()
        chunk_offsets: list[float] = []
        cursor = 0.0
        for dur in chunk_durations:
            chunk_offsets.append(cursor)
            cursor += float(dur)

        total_chunks = int(input_features.shape[0])
        batch_size = max(1, int(request.get("batch_size") or BATCH_SIZE))
        all_chunk_texts: list[str] = []
        all_words: list[dict] = []
        pending_words: list[dict] = []
        segments: list[dict] = []

        for first in range(0, total_chunks, batch_size):
            stop = min(first + batch_size, total_chunks)
            report(
                f"Transcribing audio chunks {first + 1}-{stop} of {total_chunks} with Cohere Transcribe 2.0"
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
            all_chunk_texts.extend(batch_texts)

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
                global_idx = first + local_idx
                c_start = chunk_offsets[global_idx]
                c_end = min(duration, c_start + float(chunk_durations[global_idx]))
                chunk_words: list[dict] = []
                if aligned_batch is not None and local_idx < len(aligned_batch):
                    entry = aligned_batch[local_idx]
                    chunk_words = normalize_word_chunks(
                        entry.get("chunks") if isinstance(entry, dict) else None,
                        offset=c_start,
                        duration_limit=c_end,
                    )
                if chunk_words:
                    all_words.extend(chunk_words)
                    pending_words.extend(chunk_words)
                elif str(chunk_text or "").strip():
                    if pending_words:
                        segments.extend(words_to_segments(pending_words))
                        pending_words = []
                    segments.extend(proportional_lines(c_start, c_end, chunk_text))

        if pending_words:
            segments.extend(words_to_segments(pending_words))

        full_text = join_chunk_texts(all_chunk_texts, lang_code)
        if not segments and full_text:
            segments = proportional_lines(0.0, duration, full_text)

        return {
            "text": full_text,
            "language": lang_name,
            "segments": segments,
            "words": all_words,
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
