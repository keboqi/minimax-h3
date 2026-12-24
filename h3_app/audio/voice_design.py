"""Unified Voice Design service supporting ZONOS3-Small, Qwen3-TTS VoiceDesign, Drama 3, and Modal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import secrets
from typing import Callable
import uuid

from h3_app import voice_design as qwen_vd
from h3_app.drama3 import voice_design as drama3_vd
from h3_app.errors import H3Error
from h3_app.gpt_image import gpt_image_env

from . import pcm
from .tts import Zonos3LineSpeaker
from .zonos3_script import adapt_drama3_text_for_zonos3, strip_speech_tags

ENGINE_ZONOS3 = "ZONOS3-Small"
ENGINE_QWEN = drama3_vd.ENGINE_QWEN
ENGINE_DRAMA3 = drama3_vd.ENGINE_DRAMA3
ENGINE_MODAL = "Modal VoiceDesign"
UNIFIED_VOICE_DESIGN_ENGINES: tuple[str, ...] = (ENGINE_ZONOS3, ENGINE_QWEN, ENGINE_DRAMA3, ENGINE_MODAL)


def modal_tts_url() -> str:
    """Return configured remote MODAL_TTS_URL from env or .env, or empty string if unset."""
    return str(gpt_image_env("MODAL_TTS_URL") or "").strip().rstrip("/")


def modal_tts_timeout() -> float:
    raw = str(gpt_image_env("MODAL_TTS_TIMEOUT") or "").strip()
    try:
        return max(15.0, min(600.0, float(raw))) if raw else 300.0
    except ValueError:
        return 300.0


def _call_modal_voice_design(
    base_url: str,
    description: str,
    preview_text: str,
    *,
    temperature: float = 0.7,
    timeout: float = 300.0,
) -> bytes:
    import requests

    endpoint = f"{base_url.rstrip('/')}/api/design-voice"
    payload = {
        "voice_description": description,
        "text": preview_text,
        "temperature": float(max(0.1, min(1.5, temperature))),
        "top_p": 0.95,
    }
    resp = requests.post(endpoint, json=payload, timeout=(15.0, float(timeout)))
    if not resp.ok:
        raise H3Error(f"Modal VoiceDesign failed (HTTP {resp.status_code}): {resp.text[:300]}")
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype.startswith("audio/") or resp.content[:4] in (b"RIFF", b"fLaC", b"OggS") or resp.content[:3] == b"ID3":
        if len(resp.content) <= 44:
            raise H3Error("Modal VoiceDesign returned empty audio.")
        return resp.content
    data = resp.json()
    audio_url = data.get("audio_url") or data.get("url")
    if not audio_url:
        raise H3Error(f"Modal VoiceDesign returned JSON without audio_url: {list(data)}")
    dl = requests.get(audio_url, timeout=(15.0, float(timeout)))
    if not dl.ok or len(dl.content) <= 44:
        raise H3Error(f"Modal VoiceDesign audio download failed (HTTP {dl.status_code}).")
    return dl.content


@dataclass(frozen=True)
class VoiceDesignCandidate:
    audio_path: Path | None
    transcript: str
    seed: int
    engine: str
    error: str = ""


def design_voice_candidates(
    description: str,
    preview_text: str,
    runtime,
    *,
    engine: str = ENGINE_ZONOS3,
    language: str = "Auto",
    count: int = 2,
    guidance_scale: float = 2.0,
    temperature: float = 0.75,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    services=None,
    drama3_request=None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[VoiceDesignCandidate]:
    """Generate 1–4 synthetic voice audition takes across ZONOS3-Small, Qwen3-TTS, Drama 3, or Modal."""
    desc = " ".join(str(description or "").split()).strip()
    text = " ".join(str(preview_text or "").split()).strip()
    if not desc or len(desc) > 2000:
        raise H3Error("Describe the voice in 1–2000 characters.")
    if not text or len(text) > 1000:
        raise H3Error("Add 1–1000 characters of preview speech.")
    takes_count = max(1, min(4, int(count or 1)))

    if engine == ENGINE_MODAL or str(engine).lower().startswith("modal"):
        base_url = modal_tts_url()
        if not base_url:
            raise H3Error("MODAL_TTS_URL is not configured in .env or environment.")
        out_dir = Path(runtime.output_dir) / "drama3_voices"
        out_dir.mkdir(parents=True, exist_ok=True)
        timeout_s = modal_tts_timeout()
        results: list[VoiceDesignCandidate] = []
        for idx in range(takes_count):
            report(f"Synthesizing voice candidate {idx + 1}/{takes_count} via Modal VoiceDesign…")
            seed = secrets.randbelow(2**31 - 10) + 1
            try:
                raw_audio = _call_modal_voice_design(
                    base_url,
                    desc,
                    text,
                    temperature=min(1.0, max(0.4, float(temperature) * 0.8)),
                    timeout=timeout_s,
                )
                ext = ".wav"
                if raw_audio[:4] == b"fLaC":
                    ext = ".flac"
                elif raw_audio[:4] == b"OggS":
                    ext = ".ogg"
                elif raw_audio[:3] == b"ID3" or raw_audio[:2] == b"\xff\xfb":
                    ext = ".mp3"
                target = out_dir / f"ModalVoiceDesign_{uuid.uuid4().hex}{ext}"
                target.write_bytes(raw_audio)
                results.append(VoiceDesignCandidate(target, text, seed, ENGINE_MODAL))
            except Exception as exc:
                results.append(VoiceDesignCandidate(None, text, seed, ENGINE_MODAL, str(exc)))
        return results

    if engine == ENGINE_ZONOS3 or str(engine).lower().startswith("zonos"):
        adapted_preview = adapt_drama3_text_for_zonos3(text)
        clean_preview = strip_speech_tags(adapted_preview) or adapted_preview
        speaker = Zonos3LineSpeaker(runtime)
        for update in speaker.ready(free_gpu, hf_token=hf_token):
            if getattr(update, "status", ""):
                report(str(update.status))

        out_dir = Path(runtime.output_dir) / "drama3_voices"
        out_dir.mkdir(parents=True, exist_ok=True)
        seeds = [secrets.randbelow(2**31 - 10) + 1 for _ in range(takes_count)]
        lines = [(idx, adapted_preview, None, "") for idx in range(takes_count)]
        if getattr(speaker.server, "uses_vllm_omni", False):
            # vLLM-Omni ZONOS3-Small uses unfiltered Gumbel-max sampling (top_p=1.0, top_k=-1)
            # with temperature ~1.0; Drama 3 / ZONOS3-Mini's top_p=0.69 truncates speech.
            z_temp = max(0.7, min(1.3, float(temperature) if float(temperature) >= 0.85 else 1.0))
            sampling: dict[str, object] = {
                "instructions": desc,
                "temperature": z_temp,
                "top_p": 1.0,
                "top_k": -1,
            }
        else:
            sampling = {
                "instructions": desc,
                "instruction_cfg": max(1.0, min(5.0, float(guidance_scale))),
                "temperature": float(temperature),
                "top_p": 0.8,
                "top_k": 240,
                "repetition_penalty": 2.4,
            }
        if language and str(language).strip().lower() not in {"", "auto"}:
            sampling["language"] = str(language).strip()
        results_z: list[VoiceDesignCandidate | None] = [None] * takes_count
        report(f"Auditioning {takes_count} ZONOS3-Small voice candidate(s)")
        for batch in speaker.speak(
            lines,
            sampling=sampling,
            parallel=takes_count,
            keep_going=True,
            line_seeds=dict(enumerate(seeds)),
        ):
            for spoken in batch:
                idx = int(spoken.key)
                if spoken.samples.size > 0 and not spoken.problem:
                    target = out_dir / f"Zonos3VoiceDesign_{uuid.uuid4().hex}.wav"
                    pcm.write_wav(spoken.samples, spoken.rate, target)
                    results_z[idx] = VoiceDesignCandidate(target, clean_preview, seeds[idx], ENGINE_ZONOS3)
                else:
                    results_z[idx] = VoiceDesignCandidate(
                        None, clean_preview, seeds[idx], ENGINE_ZONOS3, spoken.problem or "No audio generated."
                    )
        return [
            r or VoiceDesignCandidate(None, clean_preview, 0, ENGINE_ZONOS3, "Cancelled")
            for r in results_z
        ]

    if engine == ENGINE_DRAMA3:
        if services is None or drama3_request is None:
            raise H3Error("Drama 3 Voice Design is unavailable in this workspace.")
        briefs = {idx: (desc, text) for idx in range(takes_count)}
        drama_out: dict[int, VoiceDesignCandidate] = {}
        for update in drama3_vd.generate_drama3_references(
            briefs, drama3_request, runtime, services, free_gpu=free_gpu, hf_token=hf_token
        ):
            if isinstance(update, drama3_vd.DesignResult):
                idx = int(update.key)
                drama_out[idx] = VoiceDesignCandidate(
                    Path(update.audio) if update.audio else None,
                    update.transcript,
                    idx + 1,
                    ENGINE_DRAMA3,
                    update.error,
                )
            elif getattr(update, "status", ""):
                report(str(update.status))
        return [
            drama_out.get(i, VoiceDesignCandidate(None, text, i + 1, ENGINE_DRAMA3, "No audio"))
            for i in range(takes_count)
        ]

    # Default / Qwen3-TTS VoiceDesign in audio-tools-venv
    qwen_lang = language if language in qwen_vd.LANGUAGES else "Auto"
    report(f"Auditioning {takes_count} Qwen3-TTS VoiceDesign take(s)")
    raw_results = qwen_vd.generate_references(
        [(desc, text, qwen_lang) for _ in range(takes_count)],
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
    )
    return [
        VoiceDesignCandidate(path, transcript, i + 1, ENGINE_QWEN, err)
        for i, (path, transcript, err) in enumerate(raw_results)
    ]
