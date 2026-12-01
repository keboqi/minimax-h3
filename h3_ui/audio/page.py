"""Unified Audio Studio page (`/audio/`) and its JSON REST API.

Unifies TTS, Voice Design, Song, Music (Instrumental Underscore), Sound Effects (SFX),
Transcribe (ASR, Diarization & Stems), and Word-Level Alignment onto `h3_app/audio/*`,
with zero duplicated backend or player code.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil
import time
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
from h3_app.audio import pcm as audio_pcm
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
from h3_app.generation.requests import Drama3Request
from h3_app.llm.gemini import owner_context
from h3_app.drama3.serving.config import (
    BACKEND_CHOICES as DRAMA3_BACKEND_CHOICES,
    COMFY_EXPERTS_CHOICES as DRAMA3_COMFY_EXPERTS_CHOICES,
    apply_drama3_settings_update,
    comfy_model_choices as drama3_comfy_model_choices,
    load_drama3_settings,
    sglang_model_choices as drama3_sglang_model_choices,
)
from h3_app.errors import H3Error
from h3_app.jobs import CURRENT_JOB, JOBS, Job
from h3_app import voice_design as qwen_voice_design
from h3_gpu import is_a100, is_cpu_only
from h3_models import BREEZE_TTS2_COMFY_MODELS

from ..page_fields import change_writer, plain, writer_defaults, writer_rows
from ..page_routes import install_static_page, interrupt_active_run, owner_of, session_of
from ..page_runs import Run, Runs, guarded
from ..page_state import OwnerPageState, private_page_root

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {"app.js": "application/javascript", "app.css": "text/css"}
ROUTE = "/audio"
API = f"{ROUTE}/api"

MODES = ("tts", "voice_design", "song", "music", "sfx", "transcribe", "align")
RUN_KINDS = ("tts", "voice_design", "sfx", "transcribe", "align", "music_duck")
AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"})
VIDEO_EXTS = frozenset({".webm", ".mp4", ".mov", ".mkv"})
UPLOAD_EXTENSIONS = AUDIO_EXTS | VIDEO_EXTS
MAX_SESSION_TAKES = 24


@dataclass(frozen=True)
class AudioPageServices:
    root: Callable[[], Path]
    runtime: Callable[[], RuntimeConfig]
    free_gpu: Callable[[], None]
    hf_token: Callable[[], str | None] = lambda: None
    interrupt: Callable[..., str] | None = None
    generation_services: Callable[[], Any] | None = None


class AudioRun(Run):
    def __init__(self, owner: str, kind: str, *, status: str = "Waiting for the GPU…"):
        super().__init__(owner, "audio", kind, status=status)
        self.payload: dict[str, Any] | None = None

    def public(self, scene_id=None) -> dict[str, Any]:
        return {**super().public(scene_id), "done": self.finished_at is not None, "payload": self.payload}


@contextmanager
def _claim_audio_job(owner: str, family: str, run: Run):
    """Acquire the GPU lease for an Audio Studio run, expose ``run.job_id``, and bind ``CURRENT_JOB``."""
    job = Job(owner, family)
    run.job_id = job.id
    with JOBS.run(owner, family, accepted=job):
        token = CURRENT_JOB.set(job)
        try:
            yield job
        finally:
            CURRENT_JOB.reset(token)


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
                generation_services=app_services.engine_deps.generation_services,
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
                "voice_source": "saved",
                "voice_key": "",
                "reference_path": "",
                "reference_name": "",
                "reference_transcript": "",
                "instructions": "",
                "language": "en",
                "qwen_language": "Auto",
                "guidance_scale": 2.5,
                "temperature": 0.9,
                "top_p": 0.95,
                "top_k": 50,
                "drama3_temperature": 1.0,
                "drama3_top_p": 0.9,
                "drama3_top_k": 0,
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
                "group": "",
            },
            "music": {
                "speech_path": "",
                "speech_name": "",
                "music_path": "",
                "music_name": "",
                "duck_depth_db": 6.0,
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
                "source_name": "",
            },
            "align": {
                "source_path": "",
                "source_name": "",
                "transcript": "",
                "refine_boundaries": False,
            },
            "ui": {
                "take_a": "",
                "take_b": "",
                "fine_open": False,
            },
            "writer": writer_defaults(),
            "recent_takes": [],
        }

    def _normalize(self, raw: dict[str, Any]) -> dict[str, Any]:
        defaults = self._defaults()
        out = dict(defaults)
        if raw.get("mode") in MODES:
            out["mode"] = raw["mode"]
        for section in ("tts", "voice_design", "music", "sfx", "transcribe", "align", "ui"):
            merged = dict(defaults[section])
            if isinstance(raw.get(section), dict):
                merged.update(raw[section])
            out[section] = merged
        writer = dict(defaults["writer"])
        if isinstance(raw.get("writer"), dict):
            writer.update(raw["writer"])
        out["writer"] = writer
        takes = raw.get("recent_takes")
        kept: list[dict[str, Any]] = []
        if isinstance(takes, list):
            for item in takes:
                if isinstance(item, dict) and item.get("audio_path") and Path(str(item["audio_path"])).is_file():
                    kept.append(dict(item))
        out["recent_takes"] = kept[:MAX_SESSION_TAKES]
        return out

    def may_read_media(self, owner: str, path: Path) -> bool:
        if path.suffix.lower() not in UPLOAD_EXTENSIONS:
            return False
        runtime = self.services.runtime()
        public_roots = (Path(runtime.output_dir).resolve(), Path(runtime.outputs_dir).resolve())
        return self.may_read(owner, path) or any(path.is_relative_to(root) for root in public_roots)

    def require_media(self, owner: str, path: Any) -> Path:
        target = Path(str(path or "")).resolve()
        if not self.may_read_media(owner, target) or not target.is_file():
            raise H3Error("Choose an accessible media clip.")
        return target

    def media_url_for(self, path: Path | str, owner: str | None = None) -> str:
        resolved = Path(path).resolve()
        if owner:
            self.grant(owner, resolved)
        return f"{API}/file?path={quote(str(resolved))}"

    def serialize_takes(self, owner: str, takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for item in takes:
            audio_path = str(item.get("audio_path") or "")
            if not audio_path or not Path(audio_path).is_file():
                continue
            result.append({
                **item,
                "audio_url": self.media_url_for(audio_path, owner=owner),
            })
        return result

    def record_take(
        self,
        owner: str,
        *,
        kind: str,
        title: str,
        meta: str,
        audio_path: Path | str,
        duration_seconds: float = 0.0,
        seed: int | None = None,
        words: list[dict[str, Any]] | None = None,
        draft: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        resolved = str(Path(audio_path).resolve())
        entry = {
            "id": uuid.uuid4().hex[:10],
            "kind": kind,
            "title": title,
            "meta": meta,
            "audio_path": resolved,
            "name": Path(resolved).name,
            "duration_seconds": round(float(duration_seconds or 0.0), 2),
            "seed": seed,
            "words": list(words or []),
            "draft": dict(draft or {}),
            "created_at": round(time.time(), 2),
        }
        with self.lock:
            current = self.load(owner)
            existing = [t for t in current["recent_takes"] if t.get("audio_path") != resolved]
            prev_a = current["ui"].get("take_a") or (existing[0]["id"] if existing else "")
            current["recent_takes"] = [entry, *existing][:MAX_SESSION_TAKES]
            current["ui"]["take_a"] = entry["id"]
            if prev_a and prev_a != entry["id"]:
                current["ui"]["take_b"] = prev_a
            self.save(owner, current)
            return self.serialize_takes(owner, current["recent_takes"])

    def list_media_clips(
        self,
        owner: str,
        *,
        kind: str = "all",
        query: str = "",
        limit: int = 48,
    ) -> list[dict[str, Any]]:
        runtime = self.services.runtime()
        wanted_kind = str(kind or "all").lower()
        allowed_exts = (
            AUDIO_EXTS if wanted_kind == "audio"
            else VIDEO_EXTS if wanted_kind == "video"
            else UPLOAD_EXTENSIONS
        )
        needle = str(query or "").strip().lower()
        max_items = max(1, min(int(limit or 48), 120))

        roots = [
            self.uploads(owner),
            Path(runtime.outputs_dir),
            Path(runtime.output_dir),
        ]
        seen: set[Path] = set()
        found: list[tuple[float, Path]] = []
        for folder in roots:
            folder = folder.resolve()
            if not folder.is_dir():
                continue
            try:
                candidates = list(folder.rglob("*"))
            except OSError:
                continue
            for file in candidates:
                if not file.is_file() or file.suffix.lower() not in allowed_exts:
                    continue
                resolved = file.resolve()
                if resolved in seen or not resolved.is_relative_to(folder):
                    continue
                if needle and needle not in file.name.lower():
                    continue
                seen.add(resolved)
                try:
                    mtime = resolved.stat().st_mtime
                except OSError:
                    continue
                found.append((mtime, resolved))

        found.sort(key=lambda pair: pair[0], reverse=True)
        items: list[dict[str, Any]] = []
        for _mtime, path in found[:max_items]:
            suffix = path.suffix.lower()
            items.append({
                "name": path.name,
                "path": str(path),
                "url": self.media_url_for(path, owner=owner),
                "kind": "video" if suffix in VIDEO_EXTS else "audio",
            })
        return items

    @staticmethod
    def _drama3_serving_payload() -> dict[str, Any]:
        drama_cfg = load_drama3_settings()
        return {
            "backend": drama_cfg.backend,
            "backend_label": drama_cfg.backend_label,
            "model": drama_cfg.active_model_key,
            "active_model_label": drama_cfg.active_model_label,
            "comfy_experts": drama_cfg.comfy_experts,
            "backend_choices": [{"label": lbl, "id": val} for lbl, val in DRAMA3_BACKEND_CHOICES],
            "sglang_models": [{"label": lbl, "id": val} for lbl, val in drama3_sglang_model_choices()],
            "comfy_models": [{"label": lbl, "id": val} for lbl, val in drama3_comfy_model_choices()],
            "experts_choices": [{"label": lbl, "id": val} for lbl, val in DRAMA3_COMFY_EXPERTS_CHOICES],
            "is_a100": is_a100(),
        }

    def sound_library(self, owner: str, runtime: RuntimeConfig) -> list[dict]:
        return [
            {**audio_library.serialize_sound(sound), "audio_path": self.grant(owner, sound.audio.resolve())}
            for sound in audio_library.list_sound_presets(runtime)
        ]

    def boot_payload(self, owner: str) -> dict[str, Any]:
        runtime = self.services.runtime()
        state = self.load(owner)
        breeze_cfg = load_breeze_settings()
        voices = [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)]
        sounds = self.sound_library(owner, runtime)
        public_state = {k: v for k, v in state.items() if k != "writer"}
        public_state["recent_takes"] = self.serialize_takes(owner, state["recent_takes"])
        return {
            "workshop": is_cpu_only(),
            "modes": MODES,
            "state": public_state,
            "writer": writer_rows(state["writer"]),
            "speech_engines": [{"label": label, "id": eid} for label, eid in audio_tts.SPEECH_ENGINE_CHOICES],
            "voice_design_engines": list(audio_vd.UNIFIED_VOICE_DESIGN_ENGINES),
            "asr_engines": [{"label": label, "id": eid} for label, eid in audio_transcribe.ASR_ENGINE_CHOICES],
            "stem_modes": [{"label": label, "id": mid} for label, mid in audio_transcribe.STEM_MODES],
            "breeze_tags": breeze_tags.tag_catalog_payload(),
            "qwen_languages": list(qwen_voice_design.LANGUAGES),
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
            "drama3_serving": self._drama3_serving_payload(),
            "qwen_serving": {
                "backend_label": "Resident Worker",
                "active_model_label": "Qwen3-TTS 1.7B VoiceDesign (BF16)",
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
    def stream_audio_file(request: Request, path: str, download: bool = False):
        try:
            owner = owner_of(request)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        target = Path(path).resolve()
        if not pages.may_read_media(owner, target) or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(target, filename=target.name if download else None)

    @app.get(f"{API}/boot")
    @guarded
    def boot(request: Request):
        return pages.boot_payload(owner_of(request))

    @app.get(f"{API}/media")
    @guarded
    def list_media(request: Request, kind: str = "all", query: str = "", limit: int = 48):
        owner = owner_of(request)
        return {"items": pages.list_media_clips(owner, kind=kind, query=query, limit=limit)}

    @app.post(f"{API}/state")
    @guarded
    def update_state(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        with pages.lock:
            current = pages.load(owner)
            if body.get("mode") in MODES:
                current["mode"] = body["mode"]
            for key in ("tts", "voice_design", "music", "sfx", "transcribe", "align", "ui"):
                if isinstance(body.get(key), dict):
                    current[key] = {**current.get(key, {}), **body[key]}
            pages.save(owner, current)
        return {"ok": True, "mode": current["mode"], "ui": current["ui"]}

    @app.post(f"{API}/takes/delete")
    @guarded
    def delete_session_take(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        take_id = str(body.get("id") or "")
        with pages.lock:
            current = pages.load(owner)
            current["recent_takes"] = [t for t in current["recent_takes"] if t.get("id") != take_id]
            for slot in ("take_a", "take_b"):
                if current["ui"].get(slot) == take_id:
                    current["ui"][slot] = ""
            pages.save(owner, current)
            return {
                "recent_takes": pages.serialize_takes(owner, current["recent_takes"]),
                "ui": current["ui"],
            }

    @app.post(f"{API}/takes/clear")
    @guarded
    def clear_session_takes(request: Request):
        owner = owner_of(request)
        with pages.lock:
            current = pages.load(owner)
            current["recent_takes"] = []
            current["ui"]["take_a"] = ""
            current["ui"]["take_b"] = ""
            pages.save(owner, current)
        return {"recent_takes": [], "ui": current["ui"]}

    @app.post(f"{API}/writer")
    @guarded
    def update_writer(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        with pages.lock:
            current = pages.load(owner)
            change_writer(current["writer"], body)
            pages.save(owner, current)
        return {"writer": writer_rows(current["writer"])}

    @app.post(f"{API}/serving/breeze")
    @guarded
    def update_breeze_serving(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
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

    @app.post(f"{API}/serving/drama3")
    @guarded
    def update_drama3_serving(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        _saved, status_md = apply_drama3_settings_update(
            str(body.get("backend") or ""),
            str(body.get("model") or ""),
            str(body.get("comfy_experts") or ""),
        )
        error_marker = "\n\n**Could not apply change:** "
        error = plain(status_md.split(error_marker, 1)[1]) if error_marker in status_md else None
        payload = pages._drama3_serving_payload()
        if error:
            raise H3Error(error)
        return payload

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
        return FileResponse(preset.audio, headers={"Cache-Control": "no-cache"})

    @app.post(f"{API}/voices/save")
    @guarded
    def save_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        source_path = pages.require_media(owner, body.get("audio_path"))
        start_sec = body.get("start")
        end_sec = body.get("end")
        audio_to_save: str | Path = source_path
        if start_sec is not None and end_sec is not None and float(end_sec) > float(start_sec):
            rate = 24000
            samples = audio_pcm.load_audio_file(source_path, rate, stereo=False)
            first = max(0, min(len(samples), int(round(float(start_sec) * rate))))
            last = max(first, min(len(samples), int(round(float(end_sec) * rate))))
            if last - first < int(0.4 * rate):
                raise H3Error("Select a speaker segment at least 0.4 seconds long.")
            slice_dest = pages.uploads(owner) / f"voice_turn_{uuid.uuid4().hex[:10]}.wav"
            audio_pcm.write_wav(samples[first:last], rate, slice_dest)
            audio_to_save = slice_dest
        transcript = str(body.get("transcript") or "").strip()
        if not transcript and bool(body.get("auto_transcribe", False)):
            transcript = audio_transcribe.transcribe_reference_clip(
                audio_to_save,
                runtime,
                free_gpu=pages.services.free_gpu,
                hf_token=pages.services.hf_token(),
            )
        preset = audio_library.save_voice(
            name=str(body.get("name") or ""),
            audio=str(audio_to_save),
            transcript=transcript,
            runtime=runtime,
            description=str(body.get("description") or ""),
            group=str(body.get("group") or "Global"),
        )
        return {
            "saved": audio_library.serialize_voice(preset),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{API}/voices/update")
    @guarded
    def update_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        updated = audio_library.update_voice(
            key=str(body.get("key") or ""),
            name=str(body.get("name") or ""),
            transcript=str(body.get("transcript") or ""),
            description=str(body.get("description") or ""),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_voice(updated),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{API}/voices/copy")
    @guarded
    def copy_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        copied = audio_library.copy_voice(
            key=str(body.get("key") or ""),
            group=str(body.get("group") or "Global"),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_voice(copied),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{API}/voices/groups")
    @guarded
    def create_voice_group_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        group = audio_library.create_voice_group(str(body.get("name") or ""), runtime)
        return {
            "group": group,
            "groups": audio_library.list_voice_groups(runtime),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
        }

    @app.post(f"{API}/voices/groups/delete")
    @guarded
    def delete_voice_group_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        audio_library.delete_voice_group(str(body.get("group") or ""), runtime)
        return {
            "groups": audio_library.list_voice_groups(runtime),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
        }

    @app.post(f"{API}/voices/delete")
    @guarded
    def remove_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        audio_library.delete_voice(str(body.get("key") or ""), runtime)
        return {
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.get(f"{API}/sounds")
    @guarded
    def get_sounds(request: Request):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        return {"sounds": pages.sound_library(owner, runtime)}

    @app.get(f"{API}/sounds/audio")
    def stream_sound_audio(name: str):
        try:
            preset = audio_library.load_sound_preset(name, pages.services.runtime())
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(preset.audio, headers={"Cache-Control": "no-cache"})

    @app.post(f"{API}/sounds/save")
    @guarded
    def save_sound_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        preset = audio_library.save_sound_preset(
            name=str(body.get("name") or ""),
            audio=pages.require_media(owner, body.get("audio_path")),
            description=str(body.get("description") or ""),
            duration=float(body.get("duration") or 5),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_sound(preset),
            "sounds": pages.sound_library(owner, runtime),
        }

    @app.post(f"{API}/sounds/delete")
    @guarded
    def remove_sound_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        audio_library.delete_sound_preset(str(body.get("name") or ""), runtime)
        return {"sounds": pages.sound_library(owner, runtime)}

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
        with owner_context(owner):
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

    @app.post(f"{API}/align/format")
    @guarded
    def format_adjusted_alignment(request: Request, body: dict[str, Any] = Body(default={})):
        del request
        raw_lines = body.get("lines")
        raw_words = body.get("words")
        lines: list[dict[str, Any]] = []
        if isinstance(raw_lines, list) and raw_lines:
            for item in raw_lines:
                if not isinstance(item, dict):
                    continue
                ws = [
                    {
                        "text": str(w.get("text") or ""),
                        "start": round(max(0.0, float(w.get("start") or 0.0)), 3),
                        "end": round(max(float(w.get("start") or 0.0) + 0.02, float(w.get("end") or 0.0)), 3),
                    }
                    for w in (item.get("words") or [])
                    if isinstance(w, dict) and str(w.get("text") or "").strip()
                ]
                start = ws[0]["start"] if ws else float(item.get("start") or 0.0)
                end = ws[-1]["end"] if ws else max(start + 0.2, float(item.get("end") or start + 0.5))
                lines.append({
                    "speaker": item.get("speaker") or "",
                    "text": str(item.get("text") or " ".join(w["text"] for w in ws)).strip(),
                    "start": start,
                    "end": end,
                    "words": ws,
                })
        elif isinstance(raw_words, list) and raw_words:
            ws = [
                {
                    "text": str(w.get("text") or ""),
                    "start": round(max(0.0, float(w.get("start") or 0.0)), 3),
                    "end": round(max(float(w.get("start") or 0.0) + 0.02, float(w.get("end") or 0.0)), 3),
                }
                for w in raw_words
                if isinstance(w, dict) and str(w.get("text") or "").strip()
            ]
            if ws:
                lines.append({
                    "text": " ".join(w["text"] for w in ws),
                    "start": ws[0]["start"],
                    "end": ws[-1]["end"],
                    "words": ws,
                })
        flat_words = [w for ln in lines for w in (ln.get("words") or [])]
        duration = max((float(ln.get("end") or 0.0) for ln in lines), default=float(body.get("duration_seconds") or 0.0))
        aligned = audio_align.WordAlignmentResult(
            duration_seconds=duration,
            lines=lines,
            words=flat_words,
            refined=bool(body.get("refined", False)),
        )
        return {
            "lines": lines,
            "words": flat_words,
            "vtt": audio_align.format_vtt(lines, include_word_tags=True) if lines else "",
            "srt": audio_align.format_srt(lines) if lines else "",
            "json": audio_align.format_alignment_json(aligned),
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
            with _claim_audio_job(owner, "audio_tts", run):
                resolved_engine = audio_tts.normalize_speech_engine(
                    str(body.get("engine") or audio_tts.ENGINE_BREEZE_TTS2),
                    default=audio_tts.ENGINE_BREEZE_TTS2,
                )
                is_qwen = resolved_engine == audio_tts.ENGINE_QWEN3_TTS
                voice_key = "" if is_qwen else str(body.get("voice_key") or "").strip()
                ref_path = "" if is_qwen else str(body.get("reference_path") or "").strip()
                ref_transcript = "" if is_qwen else str(body.get("reference_transcript") or "").strip()
                voice_label = "VoiceDesign" if is_qwen else "Preset"
                if voice_key:
                    preset = audio_library.load_voice(voice_key, runtime)
                    ref_path = str(preset.audio)
                    ref_transcript = preset.transcript
                    voice_label = preset.name
                elif ref_path:
                    ref_path = str(pages.require_media(owner, ref_path))
                    voice_label = Path(ref_path).stem[:24]
                if ref_path and not ref_transcript:
                    run.status = "Transcribing reference clip…"
                    ref_transcript = audio_transcribe.transcribe_reference_clip(
                        ref_path,
                        runtime,
                        free_gpu=pages.services.free_gpu,
                        hf_token=pages.services.hf_token(),
                        report=lambda m: setattr(run, "status", m),
                    )
                seed_val = int(body["seed"]) if body.get("seed") not in (None, "") else -1
                default_temp = 1.0 if resolved_engine == audio_tts.ENGINE_DRAMA3 else 0.9
                default_top_p = 0.9 if resolved_engine == audio_tts.ENGINE_DRAMA3 else 0.95
                default_top_k = 0 if resolved_engine == audio_tts.ENGINE_DRAMA3 else 50
                guidance_val = float(body["guidance_scale"]) if body.get("guidance_scale") not in (None, "") else 2.5
                temp_val = float(body["temperature"]) if body.get("temperature") not in (None, "") else default_temp
                top_p_val = float(body["top_p"]) if body.get("top_p") not in (None, "") else default_top_p
                top_k_val = int(body["top_k"]) if body.get("top_k") not in (None, "") else default_top_k
                res = audio_tts.synthesize_single_speech(
                    str(body.get("text") or ""),
                    runtime,
                    engine=resolved_engine,
                    instructions=str(body.get("instructions") or ""),
                    reference_audio=ref_path or None,
                    reference_transcript=ref_transcript,
                    language=str(body.get("language") or "Auto"),
                    guidance_scale=guidance_val,
                    temperature=temp_val,
                    top_p=top_p_val,
                    top_k=top_k_val,
                    seed=seed_val,
                    align_output=bool(body.get("align_output", True)),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                recent = pages.record_take(
                    owner,
                    kind="tts",
                    title=f"{voice_label} · Speech",
                    meta=res.backend_label,
                    audio_path=res.audio_path,
                    duration_seconds=res.duration_seconds,
                    seed=seed_val if seed_val >= 0 else None,
                    words=res.words,
                    draft={
                        "engine": res.engine,
                        "voice_key": voice_key,
                        "instructions": str(body.get("instructions") or ""),
                        "language": str(body.get("language") or ("Auto" if is_qwen else "en")),
                        "text": str(body.get("text") or ""),
                        "guidance_scale": guidance_val,
                        "temperature": temp_val,
                        "top_p": top_p_val,
                        "top_k": top_k_val,
                    },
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
                    "recent_takes": recent,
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
            with _claim_audio_job(owner, "drama3_voice", run):
                engine = str(body.get("engine") or audio_vd.ENGINE_BREEZE)
                count = int(body.get("count") or 2)
                generation = pages.services.generation_services
                drama3_options = {}
                if engine == audio_vd.ENGINE_DRAMA3 and generation is not None:
                    drama3_options = {
                        "services": generation(),
                        "drama3_request": Drama3Request("", parallel=max(1, min(4, count))),
                    }
                candidates = audio_vd.design_voice_candidates(
                    str(body.get("description") or ""),
                    str(body.get("preview_text") or ""),
                    runtime,
                    engine=engine,
                    language=str(body.get("language") or "Auto"),
                    count=count,
                    guidance_scale=float(body.get("guidance_scale") or 3.0),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                    **drama3_options,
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
        take_kind = body.get("take_kind")
        if take_kind not in ("song", "music"):
            take_kind = "sfx"
        if pages.active_run(owner, "sfx") is not None:
            raise H3Error("Sound effect generation is already running.")
        run = AudioRun(owner, "sfx", status="Queued sound generation…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "drama3_sound", run):
                run.status = "Generating stereo sound takes…"
                desc = str(body.get("description") or "")
                role = str(body.get("role") or "cue")
                takes = audio_sfx.generate_sfx_takes(
                    desc,
                    float(body.get("duration") or 5),
                    variations=int(body.get("variations") or 2),
                    role=role,
                    runtime=runtime,
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                )
                recent: list[dict[str, Any]] = []
                for idx, t in enumerate(takes):
                    if t.audio_path is not None:
                        recent = pages.record_take(
                            owner,
                            kind=take_kind,
                            title=f"{(desc[:26].strip() or 'Sound Effect')} · v{idx + 1}",
                            meta="Ambient Bed" if t.role == "bed" else "One-Shot Cue",
                            audio_path=t.audio_path,
                            duration_seconds=t.duration_seconds,
                            draft={"description": desc, "duration": t.duration_seconds, "role": t.role},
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
                    ],
                    "recent_takes": recent,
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
            with _claim_audio_job(owner, "dubbing_analyze", run):
                src_str = str(pages.require_media(owner, body.get("source_path")))
                res = audio_transcribe.transcribe_audio(
                    src_str,
                    runtime,
                    engine=str(body.get("engine") or audio_transcribe.ASR_QWEN3),
                    language=str(body.get("language") or ""),
                    align_words=bool(body.get("align_words", True)),
                    stem_separation=str(body.get("stem_separation") or "off"),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                src_url = pages.media_url_for(src_str)
                run.payload = {
                    "source_path": src_str,
                    "source_url": src_url,
                    "text": res.text,
                    "language": res.language,
                    "engine": res.engine,
                    "segments": res.segments,
                    "words": res.words,
                    "vtt": audio_align.format_vtt(res.segments, include_word_tags=False) if res.segments else "",
                    "srt": audio_align.format_srt(res.segments) if res.segments else "",
                    "vocals_path": str(res.vocals_path or ""),
                    "background_path": str(res.background_path or ""),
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
        run = AudioRun(owner, "align", status="Queued word alignment…")
        runtime = pages.services.runtime()

        def work(_run: Run):
            with _claim_audio_job(owner, "dubbing_words", run):
                src_str = str(pages.require_media(owner, body.get("source_path")))
                res = audio_align.align_audio_words(
                    src_str,
                    str(body.get("transcript") or ""),
                    runtime,
                    language=str(body.get("language") or ""),
                    refine_boundaries=bool(body.get("refine_boundaries", False)),
                    free_gpu=pages.services.free_gpu,
                    hf_token=pages.services.hf_token(),
                    report=lambda m: setattr(run, "status", m),
                )
                src_url = pages.media_url_for(src_str)
                run.payload = {
                    "source_path": src_str,
                    "source_url": src_url,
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
        speech_path = pages.require_media(owner, body.get("speech_path"))
        music_path = pages.require_media(owner, body.get("music_path"))
        run = AudioRun(owner, "music_duck", status="Mixing dialogue and music")

        def work(_run: Run):
            with _claim_audio_job(owner, "audio_music_duck", run) as job:
                depth_db = abs(float(body.get("duck_depth_db") or 6.0))
                out_path = Path(runtime.output_dir) / "audio" / f"ducked_mix_{uuid.uuid4().hex[:10]}.mp3"
                mixed = audio_music.mix_underscore_bed(
                    speech_path,
                    music_path,
                    out_path,
                    volume_percent=float(body.get("volume_percent", 24.0)),
                    ducking=bool(body.get("ducking", True)),
                    duck_depth_db=depth_db,
                )
                job.check()
                recent = pages.record_take(
                    owner,
                    kind="music",
                    title=f"Ducked Mix · {speech_path.stem[:18]}",
                    meta=f"Underscore -{depth_db:g} dB",
                    audio_path=mixed,
                )
                run.payload = {
                    "audio_path": str(mixed),
                    "audio_url": pages.media_url_for(mixed, owner=owner),
                    "duck_depth_db": depth_db,
                    "recent_takes": recent,
                }
                run.status = "Ducked mix ready."

        pages.runs["music_duck"].start(run, work)
        return {"run": run.public()}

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
                    "music_duck": "audio_music_duck",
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
