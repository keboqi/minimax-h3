"""Unified Audio Studio page (`/audio/`) and its JSON REST API.

Unifies TTS, Voice Design, Song, Music (Instrumental Underscore), Sound Effects (SFX),
Transcribe (ASR & Diarization & Stems), and Word-Level Alignment onto `h3_app/audio/*`,
with zero duplicated backend or player code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Any, Callable
from urllib.parse import quote
import uuid

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from h3_app.audio import align as audio_align
from h3_app.audio import breeze_script
from h3_app.audio import breeze_tags
from h3_app.audio import library as audio_library
from h3_app.audio import music as audio_music
from h3_app.audio import sfx as audio_sfx
from h3_app.audio import transcribe as audio_transcribe
from h3_app.audio import tts as audio_tts
from h3_app.audio import voice_design as audio_vd
from h3_app.audio.serving import (
    BACKEND_CHOICES as BREEZE_BACKEND_CHOICES,
    BreezeServingSettings,
    load_breeze_settings,
    save_breeze_settings,
)
from h3_app.config import RuntimeConfig
from h3_app.drama3.serving.config import load_drama3_settings
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_gpu import is_cpu_only
from h3_models import BREEZE_TTS2_COMFY_MODELS

from ..page_fields import change_writer, writer_defaults, writer_rows
from ..page_routes import install_static_page, interrupt_active_run, owner_of, session_of
from ..page_runs import Run, Runs, guarded
from ..page_state import OwnerPageState, private_page_root

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {"app.js": "application/javascript", "app.css": "text/css"}
ROUTE = "/audio"
API = f"{ROUTE}/api"

MODES = ("tts", "voice_design", "song", "music", "sfx", "transcribe", "align")
RUN_KINDS = ("tts", "voice_design", "sfx", "transcribe", "align", "music_duck")
UPLOAD_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".mp4", ".mov", ".mkv"})


@dataclass(frozen=True)
class AudioPageServices:
    root: Callable[[], Path]
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    hf_token: Callable[[], str | None] = lambda: None
    interrupt: Callable[..., str] | None = None


class AudioRun(Run):
    def __init__(self, owner: str, kind: str, *, status: str = "Waiting for the GPU…"):
        super().__init__(owner, "audio", kind, status=status)
        self.payload: dict[str, Any] | None = None

    def public(self, scene_id=None) -> dict[str, Any]:
        return {**super().public(scene_id), "payload": self.payload}


class AudioPageState(OwnerPageState):
    def __init__(self, services: AudioPageServices):
        super().__init__(services)
        self.runs = {kind: Runs(busy="An audio task of this type is already running.") for kind in RUN_KINDS}

    @classmethod
    def from_bootstrap(cls, app_services) -> "AudioPageState":
        runtime_fn = app_services.engine_deps.runtime_config
        dub_services = getattr(getattr(app_services, "dubbing_actions", None), "services", None)
        free_gpu_fn = getattr(dub_services, "free_gpu", None) or (lambda: None)

        def _hf_token() -> str | None:
            gen_fn = app_services.engine_deps.generation_services
            gen = gen_fn() if callable(gen_fn) else None
            tok = getattr(gen, "hf_token", None)
            return tok() if callable(tok) else (str(tok) if tok else None)

        return cls(
            AudioPageServices(
                root=lambda: private_page_root(runtime_fn(), JOBS.store.root, "audio"),
                runtime=runtime_fn,
                free_gpu=free_gpu_fn,
                hf_token=_hf_token,
                interrupt=app_services.interrupt,
            )
        )

    def active_run(self, owner: str, kind: str) -> AudioRun | None:
        tracker = self.runs.get(kind)
        return tracker.active(owner, "audio", kind) if tracker is not None else None  # type: ignore[return-value]

    def latest_run(self, owner: str, kind: str) -> AudioRun | None:
        tracker = self.runs.get(kind)
        return tracker.latest(owner, "audio") if tracker is not None else None  # type: ignore[return-value]

    def get_run(self, owner: str, kind: str, run_id: str) -> AudioRun | None:
        tracker = self.runs.get(kind)
        if tracker is None:
            return None
        with tracker.lock:
            item = tracker.items.get(run_id)
            if item is not None and item.owner == owner:
                return item  # type: ignore[return-value]
        return None

    def load(self, owner: str) -> dict[str, Any]:
        with self.lock:
            saved = self.read_saved(owner)
            out = self._normalize(saved)
            out["writer"] = self.load_writer(owner, saved)
            return out

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {
            "mode": "tts",
            "tts": {
                "engine": audio_tts.ENGINE_BREEZE_TTS2,
                "voice_key": "",
                "reference_path": "",
                "reference_transcript": "",
                "instructions": "",
                "language": "en",
                "guidance_scale": 2.5,
                "temperature": 0.9,
                "seed": -1,
                "align_output": True,
                "text": "",
            },
            "voice_design": {
                "engine": audio_vd.ENGINE_BREEZE,
                "description": "",
                "preview_text": "",
                "language": "Auto",
                "count": 2,
                "group": "Global",
            },
            "sfx": {
                "description": "",
                "duration": 8,
                "variations": 2,
                "role": "cue",
            },
            "transcribe": {
                "engine": audio_transcribe.ASR_QWEN3,
                "stem_separation": "off",
                "language": "Auto",
                "align_words": True,
                "source_path": "",
            },
            "align": {
                "source_path": "",
                "transcript": "",
                "refine_boundaries": False,
            },
            "writer": writer_defaults(),
            "recent_takes": [],
        }

    def _normalize(self, raw: dict[str, Any]) -> dict[str, Any]:
        defaults = self._defaults()
        out = dict(defaults)
        if raw.get("mode") in MODES:
            out["mode"] = raw["mode"]
        for section in ("tts", "voice_design", "sfx", "transcribe", "align"):
            merged = dict(defaults[section])
            if isinstance(raw.get(section), dict):
                merged.update(raw[section])
            out[section] = merged
        writer = dict(defaults["writer"])
        if isinstance(raw.get("writer"), dict):
            writer.update(raw["writer"])
        out["writer"] = writer
        takes = raw.get("recent_takes")
        out["recent_takes"] = list(takes[:24]) if isinstance(takes, list) else []
        return out

    def media_url_for(self, path: Path, owner: str | None = None) -> str:
        resolved = Path(path).resolve()
        if owner:
            self.grant(owner, resolved)
        return f"{API}/file?path={quote(str(resolved))}"

    def boot_payload(self, owner: str) -> dict[str, Any]:
        runtime = self.services.runtime()
        state = self.load(owner)
        breeze_cfg = load_breeze_settings()
        drama_cfg = load_drama3_settings()
        voices = [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)]
        sounds = [audio_library.serialize_sound(s) for s in audio_library.list_sound_presets(runtime)]
        return {
            "workshop": is_cpu_only(),
            "modes": MODES,
            "state": {k: v for k, v in state.items() if k != "writer"},
            "writer": writer_rows(state["writer"]),
            "speech_engines": [{"label": label, "id": eid} for label, eid in audio_tts.SPEECH_ENGINE_CHOICES],
            "voice_design_engines": list(audio_vd.UNIFIED_VOICE_DESIGN_ENGINES),
            "asr_engines": [{"label": label, "id": eid} for label, eid in audio_transcribe.ASR_ENGINE_CHOICES],
            "stem_modes": [{"label": label, "id": mid} for label, mid in audio_transcribe.STEM_MODES],
            "breeze_tags": breeze_tags.tag_catalog_payload(),
            "breeze_serving": {
                "backend": breeze_cfg.backend,
                "backend_label": breeze_cfg.backend_label,
                "comfy_model": breeze_cfg.comfy_model,
                "active_model_label": breeze_cfg.active_model_label,
                "omni_port": breeze_cfg.omni_port,
                "omni_url": breeze_cfg.omni_url,
                "sleep_mode": breeze_cfg.sleep_mode,
                "backend_choices": [{"label": l, "id": k} for l, k in BREEZE_BACKEND_CHOICES],
                "comfy_models": [{"label": v, "id": k} for k, v in BREEZE_TTS2_COMFY_MODELS.items()],
            },
            "drama3_serving": {
                "backend": drama_cfg.backend,
                "backend_label": drama_cfg.backend_label,
                "active_model_label": drama_cfg.active_model_label,
            },
            "voice_groups": audio_library.list_voice_groups(runtime),
            "voices": voices,
            "sounds": sounds,
            "runs": {
                kind: run.public()
                for kind in self.runs
                if (run := self.latest_run(owner, kind)) is not None
            },
        }

    def upload_file(self, owner: str, upload: UploadFile) -> dict[str, str]:
        suffix = Path(upload.filename or "clip.wav").suffix.lower()
        if suffix not in UPLOAD_EXTENSIONS:
            raise H3Error("Upload an audio or video file (WAV, MP3, FLAC, M4A, OGG, MP4, MOV, MKV, WebM).")
        imports_dir = self.uploads(owner)
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(upload.filename or "clip").stem)[:40]
        dest = imports_dir / f"{safe_stem or 'clip'}_{uuid.uuid4().hex[:10]}{suffix}"
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        return {
            "path": str(dest),
            "name": upload.filename or dest.name,
            "url": self.media_url_for(dest, owner=owner),
        }


def install_audio_page(app: FastAPI, *, pages: AudioPageState) -> None:
    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)

    @app.get(f"{API}/file")
    def stream_audio_file(request: Request, path: str):
        try:
            owner = owner_of(request)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        target = Path(path).resolve()
        runtime = pages.services.runtime()
        public_roots = (Path(runtime.output_dir).resolve(), Path(runtime.outputs_dir).resolve())
        allowed = pages.may_read(owner, target) or any(target.is_relative_to(r) for r in public_roots)
        if not allowed or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(target)

    @app.get(f"{API}/boot")
    @guarded
    def boot(request: Request):
        return pages.boot_payload(owner_of(request))

    @app.post(f"{API}/state")
    @guarded
    def update_state(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        current = pages.load(owner)
        if body.get("mode") in MODES:
            current["mode"] = body["mode"]
        for key in ("tts", "voice_design", "sfx", "transcribe", "align"):
            if isinstance(body.get(key), dict):
                current[key] = {**current.get(key, {}), **body[key]}
        pages.save(owner, current)
        return {"ok": True, "mode": current["mode"]}

    @app.post(f"{API}/writer")
    @guarded
    def update_writer(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        current = pages.load(owner)
        change_writer(current["writer"], body)
        pages.save(owner, current)
        return {"writer": writer_rows(current["writer"])}

    @app.post(f"{API}/serving/breeze")
    @guarded
    def update_breeze_serving(request: Request, body: dict[str, Any] = Body(default={})):
        del request
        existing = load_breeze_settings()
        updated = save_breeze_settings(
            BreezeServingSettings(
                backend=str(body.get("backend") or existing.backend),
                comfy_model=str(body.get("comfy_model") or existing.comfy_model),
                omni_url=str(body.get("omni_url") if "omni_url" in body else existing.omni_url),
                omni_port=int(body.get("omni_port") or existing.omni_port),
                sleep_mode=str(body.get("sleep_mode") or existing.sleep_mode),
            )
        )
        return {
            "backend": updated.backend,
            "backend_label": updated.backend_label,
            "comfy_model": updated.comfy_model,
            "active_model_label": updated.active_model_label,
            "omni_port": updated.omni_port,
            "omni_url": updated.omni_url,
            "sleep_mode": updated.sleep_mode,
        }

    @app.post(f"{API}/upload")
    @guarded
    def upload_media(request: Request, file: UploadFile = File(...)):
        return pages.upload_file(owner_of(request), file)

    @app.get(f"{API}/voices")
    @guarded
    def get_voices(request: Request, group: str | None = None):
        del request
        runtime = pages.services.runtime()
        return {
            "groups": audio_library.list_voice_groups(runtime),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime, group)],
        }

    @app.get(f"{API}/voices/audio")
    def stream_voice_audio(key: str):
        try:
            preset = audio_library.load_voice(key, pages.services.runtime())
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(preset.audio)

    @app.post(f"{API}/voices/save")
    @guarded
    def save_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        del request
        runtime = pages.services.runtime()
        preset = audio_library.save_voice(
            name=str(body.get("name") or ""),
            audio=str(body.get("audio_path") or ""),
            transcript=str(body.get("transcript") or ""),
            runtime=runtime,
            description=str(body.get("description") or ""),
            group=str(body.get("group") or "Global"),
        )
        return {
            "saved": audio_library.serialize_voice(preset),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{API}/voices/delete")
    @guarded
    def remove_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        del request
        runtime = pages.services.runtime()
        audio_library.delete_voice(str(body.get("key") or ""), runtime)
        return {"voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)]}

    @app.get(f"{API}/sounds")
    @guarded
    def get_sounds(request: Request):
        del request
        runtime = pages.services.runtime()
        return {"sounds": [audio_library.serialize_sound(s) for s in audio_library.list_sound_presets(runtime)]}

    @app.get(f"{API}/sounds/audio")
    def stream_sound_audio(name: str):
        try:
            preset = audio_library.load_sound_preset(name, pages.services.runtime())
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(preset.audio)

    @app.post(f"{API}/sounds/save")
    @guarded
    def save_sound_route(request: Request, body: dict[str, Any] = Body(default={})):
        del request
        runtime = pages.services.runtime()
        preset = audio_library.save_sound_preset(
            name=str(body.get("name") or ""),
            audio=str(body.get("audio_path") or ""),
            description=str(body.get("description") or ""),
            duration=float(body.get("duration") or 5),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_sound(preset),
            "sounds": [audio_library.serialize_sound(s) for s in audio_library.list_sound_presets(runtime)],
        }

    @app.post(f"{API}/sounds/delete")
    @guarded
    def remove_sound_route(request: Request, body: dict[str, Any] = Body(default={})):
        del request
        runtime = pages.services.runtime()
        audio_library.delete_sound_preset(str(body.get("name") or ""), runtime)
        return {"sounds": [audio_library.serialize_sound(s) for s in audio_library.list_sound_presets(runtime)]}

    @app.post(f"{API}/breeze-adapt")
    @guarded
    def adapt_script_preview(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        state = pages.load(owner)
        lines_in = body.get("items")
        if not isinstance(lines_in, list) or not lines_in:
            raw_script = str(body.get("script") or "").strip()
            lines_in = []
            for idx, ln in enumerate(raw_script.splitlines()):
                ln = ln.strip()
                if not ln:
                    continue
                if ":" in ln:
                    spk, rest = ln.split(":", 1)
                    lines_in.append({"id": str(idx), "speaker": spk.strip(), "text": rest.strip()})
                else:
                    lines_in.append({"id": str(idx), "speaker": "Narrator", "text": ln})
        adapted = breeze_script.adapt_drama3_lines_for_breeze(
            lines_in,
            runtime=pages.services.runtime(),
            writer_config=state.get("writer"),
            language_hint=str(body.get("language") or ""),
            use_llm=bool(body.get("use_llm", True)),
        )
        return {
            "items": [
                {
                    "id": a.id,
                    "speaker": a.speaker,
                    "language": a.language,
                    "instructions": a.instructions,
                    "text": a.text,
                    "source_mode": a.source_mode,
                }
                for a in adapted
            ]
        }

    @app.post(f"{API}/tts")
    @guarded
    def start_tts(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "tts") is not None:
            raise H3Error("A speech synthesis job is already running.")
        run = AudioRun(owner, "tts", status="Queued speech synthesis…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with JOBS.claim("audio_tts", owner=owner) as job:
                run.job_id = job.id
                voice_key = str(body.get("voice_key") or "").strip()
                ref_path = str(body.get("reference_path") or "").strip()
                ref_transcript = str(body.get("reference_transcript") or "").strip()
                if voice_key:
                    preset = audio_library.load_voice(voice_key, runtime)
                    ref_path = str(preset.audio)
                    ref_transcript = preset.transcript
                elif ref_path and not ref_transcript:
                    run.status = "Auto-transcribing reference audio clip…"
                    ref_transcript = audio_transcribe.transcribe_reference_clip(
                        ref_path,
                        runtime,
                        free_gpu=pages.services.free_gpu,
                        hf_token=pages.services.hf_token(),
                        report=lambda m: setattr(run, "status", m),
                    )
                res = audio_tts.synthesize_single_speech(
                    str(body.get("text") or ""),
                    runtime,
                    engine=str(body.get("engine") or audio_tts.ENGINE_BREEZE_TTS2),
                    instructions=str(body.get("instructions") or ""),
                    reference_audio=ref_path or None,
                    reference_transcript=ref_transcript,
                    language=str(body.get("language") or "Auto"),
                    guidance_scale=float(body.get("guidance_scale") or 2.5),
                    temperature=float(body.get("temperature") or 0.9),
                    seed=int(body.get("seed") if body.get("seed") is not None else -1),
                    align_output=bool(body.get("align_output", True)),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                run.payload = {
                    "audio_path": str(res.audio_path),
                    "audio_url": pages.media_url_for(res.audio_path, owner=owner),
                    "duration_seconds": res.duration_seconds,
                    "sample_rate": res.sample_rate,
                    "engine": res.engine,
                    "backend_label": res.backend_label,
                    "spoken_text": res.spoken_text,
                    "reference_transcript": ref_transcript,
                    "words": res.words,
                }
                run.status = f"Generated {res.duration_seconds:.2f}s ({res.backend_label})"

        pages.runs["tts"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{API}/voice-design")
    @guarded
    def start_voice_design(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "voice_design") is not None:
            raise H3Error("Voice Design audition is already running.")
        run = AudioRun(owner, "voice_design", status="Queued Voice Design…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with JOBS.claim("drama3_voice", owner=owner) as job:
                run.job_id = job.id
                candidates = audio_vd.design_voice_candidates(
                    str(body.get("description") or ""),
                    str(body.get("preview_text") or ""),
                    runtime,
                    engine=str(body.get("engine") or audio_vd.ENGINE_BREEZE),
                    language=str(body.get("language") or "Auto"),
                    count=int(body.get("count") or 2),
                    guidance_scale=float(body.get("guidance_scale") or 3.0),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                run.payload = {
                    "candidates": [
                        {
                            "audio_path": str(c.audio_path) if c.audio_path else "",
                            "audio_url": pages.media_url_for(c.audio_path, owner=owner) if c.audio_path else "",
                            "transcript": c.transcript,
                            "seed": c.seed,
                            "engine": c.engine,
                            "error": c.error,
                        }
                        for c in candidates
                    ]
                }
                ok_count = sum(1 for c in candidates if c.audio_path is not None)
                run.status = f"Audition ready ({ok_count}/{len(candidates)} candidate takes)"

        pages.runs["voice_design"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{API}/sfx")
    @guarded
    def start_sfx(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "sfx") is not None:
            raise H3Error("Sound effect generation is already running.")
        run = AudioRun(owner, "sfx", status="Queued Stable Audio 3…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with JOBS.claim("drama3_sound", owner=owner) as job:
                run.job_id = job.id
                run.status = "Generating sound effects with Stable Audio 3 Medium…"
                takes = audio_sfx.generate_sfx_takes(
                    str(body.get("description") or ""),
                    float(body.get("duration") or 5),
                    variations=int(body.get("variations") or 2),
                    role=str(body.get("role") or "cue"),
                    runtime=runtime,
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                )
                run.payload = {
                    "takes": [
                        {
                            "audio_path": str(t.audio_path) if t.audio_path else "",
                            "audio_url": pages.media_url_for(t.audio_path, owner=owner) if t.audio_path else "",
                            "description": t.description,
                            "duration_seconds": t.duration_seconds,
                            "role": t.role,
                            "error": t.error,
                        }
                        for t in takes
                    ]
                }
                run.status = f"Generated {sum(1 for t in takes if t.audio_path)} sound clip(s)"

        pages.runs["sfx"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{API}/transcribe")
    @guarded
    def start_transcribe(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "transcribe") is not None:
            raise H3Error("Transcription is already running.")
        run = AudioRun(owner, "transcribe", status="Queued transcription…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with JOBS.claim("dubbing_analyze", owner=owner) as job:
                run.job_id = job.id
                res = audio_transcribe.transcribe_audio(
                    str(body.get("source_path") or ""),
                    runtime,
                    engine=str(body.get("engine") or audio_transcribe.ASR_QWEN3),
                    language=str(body.get("language") or ""),
                    align_words=bool(body.get("align_words", True)),
                    stem_separation=str(body.get("stem_separation") or "off"),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                run.payload = {
                    "text": res.text,
                    "language": res.language,
                    "engine": res.engine,
                    "segments": res.segments,
                    "words": res.words,
                    "vtt": audio_align.format_vtt(res.segments, include_word_tags=False) if res.segments else "",
                    "srt": audio_align.format_srt(res.segments) if res.segments else "",
                    "vocals_url": pages.media_url_for(res.vocals_path, owner=owner) if res.vocals_path else "",
                    "background_url": pages.media_url_for(res.background_path, owner=owner) if res.background_path else "",
                }
                run.status = f"Transcribed {len(res.segments)} segment(s)"

        pages.runs["transcribe"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{API}/align")
    @guarded
    def start_align(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        if pages.active_run(owner, "align") is not None:
            raise H3Error("Word alignment is already running.")
        run = AudioRun(owner, "align", status="Queued ForcedAligner…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with JOBS.claim("dubbing_words", owner=owner) as job:
                run.job_id = job.id
                res = audio_align.align_audio_words(
                    str(body.get("source_path") or ""),
                    str(body.get("transcript") or ""),
                    runtime,
                    language=str(body.get("language") or ""),
                    refine_boundaries=bool(body.get("refine_boundaries", False)),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                run.payload = {
                    "duration_seconds": res.duration_seconds,
                    "refined": res.refined,
                    "lines": res.lines,
                    "words": res.words,
                    "vtt": audio_align.format_vtt(res.lines, include_word_tags=True),
                    "srt": audio_align.format_srt(res.lines),
                    "json": audio_align.format_alignment_json(res),
                }
                run.status = f"Aligned {len(res.words)} word(s) across {len(res.lines)} line(s)"

        pages.runs["align"].start(run, work)
        return {"run": run.public()}

    @app.post(f"{API}/music/duck")
    @guarded
    def start_music_duck_mix(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        speech_path = Path(str(body.get("speech_path") or ""))
        music_path = Path(str(body.get("music_path") or ""))
        if not speech_path.is_file() or not music_path.is_file():
            raise H3Error("Select both a speech clip and an instrumental music cue to preview ducking.")
        out_path = Path(runtime.output_dir) / "audio" / f"ducked_mix_{uuid.uuid4().hex[:10]}.mp3"
        mixed = audio_music.mix_underscore_bed(
            speech_path,
            music_path,
            out_path,
            volume_percent=float(body.get("volume_percent") or 24.0),
            ducking=bool(body.get("ducking", True)),
        )
        return {"audio_path": str(mixed), "audio_url": pages.media_url_for(mixed, owner=owner)}

    @app.get(f"{API}/runs/{{kind}}/{{run_id}}")
    @guarded
    def poll_run(request: Request, kind: str, run_id: str):
        if kind not in pages.runs:
            raise HTTPException(status_code=404)
        run = pages.get_run(owner_of(request), kind, run_id)
        if run is None:
            raise HTTPException(status_code=404)
        return {"run": run.public()}

    @app.post(f"{API}/interrupt")
    @guarded
    def stop_active(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        kind = str(body.get("kind") or "")
        target_kinds = [kind] if kind in pages.runs else list(pages.runs)
        for k in target_kinds:
            active = pages.active_run(owner, k)
            if active is not None:
                family_map = {
                    "tts": "audio_tts",
                    "voice_design": "drama3_voice",
                    "sfx": "drama3_sound",
                    "transcribe": "dubbing_analyze",
                    "align": "dubbing_words",
                }
                msg = interrupt_active_run(
                    request,
                    active,
                    family_map.get(active.kind, "audio_tts"),
                    pages.services.interrupt,
                    session=session_of(request),
                )
                return {"message": msg}
        return {"message": "Nothing is running."}
