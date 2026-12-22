"""Unified Audio Studio page (`/audio/`) and its JSON REST API.

Unifies TTS, Voice Design, Song & Music (vocals and instrumental underscore), Sound Effects (SFX),
Transcribe (ASR, Diarization & Stems), and Word-Level Alignment onto `h3_app/audio/*`,
with zero duplicated backend or player code.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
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
from h3_app.audio import transcribe as audio_transcribe
from h3_app.audio import translate as audio_translate
from h3_app.audio import tts as audio_tts
from h3_app.audio import voice_design as audio_vd
from h3_app.audio.serving import (
    BACKEND_CHOICES as BREEZE_BACKEND_CHOICES,
    BreezeServingSettings,
    load_breeze_settings,
    save_breeze_settings,
)
from h3_app.config import RuntimeConfig
from h3_app.dubbing import gemini_transcribe, mai_transcribe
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
from h3_app.jobs import JOBS
from h3_app import voice_design as qwen_voice_design
from h3_gpu import is_a100, is_cpu_only, local_gpu_summary, runtime_capabilities
from h3_models import BREEZE_TTS2_COMFY_MODELS

from ..page_fields import change_writer, global_llm_summary, plain, resolve_page_writer, writer_defaults, writer_rows
from ..page_routes import install_static_page, owner_of
from ..page_runs import Runs, guarded
from ..page_state import OwnerPageState, private_page_root
from .library_routes import install_library_routes
from .run_routes import AudioRun, install_run_routes

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {
    "app.js": "application/javascript",
    "app.css": "text/css",
    "takes.js": "application/javascript",
    "voice_library.js": "application/javascript",
    "align_ui.js": "application/javascript",
}
ROUTE = "/audio"
API = f"{ROUTE}/api"

MODES = ("tts", "voice_design", "music", "sfx", "transcribe", "align")
MODE_ALIASES = {"song": "music"}
RUN_KINDS = ("tts", "voice_design", "sfx", "transcribe", "align", "translate", "music_duck")


def _normalize_mode(mode: Any) -> str | None:
    resolved = MODE_ALIASES.get(str(mode or ""), str(mode or ""))
    return resolved if resolved in MODES else None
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
            if callable(tok):
                resolved = tok()
                if resolved:
                    return str(resolved)
            elif tok:
                return str(tok)
            from h3_models import resolve_hf_token

            return resolve_hf_token()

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
                "gemini_transcribe_tier": gemini_transcribe.DEFAULT_TIER,
                "stem_separation": "off",
                "language": "Auto",
                "align_words": True,
                "transcript_mode": "verbatim",
                "use_vad": True,
                "refine_boundaries": True,
                "source_path": "",
                "source_name": "",
                "translate_language": "English",
                "translator": "",
                "translate_model": audio_translate.DEFAULT_TRANSLATION_MODEL,
                "translate_context": False,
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
        if (mode := _normalize_mode(raw.get("mode"))) is not None:
            out["mode"] = mode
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
        from ..page_routes import file_version

        resolved = Path(path).resolve()
        if owner:
            self.grant(owner, resolved)
        ver = file_version(resolved)
        return f"{API}/file?path={quote(str(resolved))}" + (f"&v={quote(ver)}" if ver else "")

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
        def matches():
            seen: set[Path] = set()
            for folder in dict.fromkeys(root.resolve() for root in roots):
                if not folder.is_dir():
                    continue
                try:
                    for file in folder.rglob("*"):
                        if file.suffix.lower() not in allowed_exts or (needle and needle not in file.name.lower()):
                            continue
                        try:
                            if not file.is_file():
                                continue
                            resolved = file.resolve()
                            if resolved in seen or not resolved.is_relative_to(folder):
                                continue
                            mtime = resolved.stat().st_mtime
                        except OSError:
                            continue
                        seen.add(resolved)
                        yield mtime, resolved
                except OSError:
                    continue

        items: list[dict[str, Any]] = []
        for _mtime, path in heapq.nlargest(max_items, matches(), key=lambda pair: pair[0]):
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

    @staticmethod
    def _gemini_transcribe_status(owner: str) -> dict[str, Any]:
        with owner_context(owner):
            return gemini_transcribe.tier_status()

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
            "local_gpu": local_gpu_summary(),
            "capabilities": runtime_capabilities(),
            "modes": MODES,
            "state": public_state,
            "writer": writer_rows(state["writer"]),
            "global_llm": global_llm_summary(owner),
            "speech_engines": [{"label": label, "id": eid} for label, eid in audio_tts.SPEECH_ENGINE_CHOICES],
            "voice_design_engines": list(audio_vd.UNIFIED_VOICE_DESIGN_ENGINES),
            "asr_engines": [{"label": label, "id": eid} for label, eid in audio_transcribe.ASR_ENGINE_CHOICES],
            "mai_configured": mai_transcribe.available(),
            "gemini_transcribe": self._gemini_transcribe_status(owner),
            "stem_modes": [{"label": label, "id": mid} for label, mid in audio_transcribe.STEM_MODES],
            "translation_languages": list(audio_translate.TARGET_LANGUAGES),
            "translation_translators": list(audio_translate.TRANSLATORS),
            "translation_models": list(audio_translate.TRANSLATION_MODELS),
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
        from ..page_routes import file_response, file_version

        try:
            owner = owner_of(request)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        target = Path(path).resolve()
        if not pages.may_read_media(owner, target) or not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return file_response(
            target,
            request=request,
            version=file_version(target),
            unversioned_cache="private, max-age=3600",
            filename=target.name if download else None,
        )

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
            if (mode := _normalize_mode(body.get("mode"))) is not None:
                current["mode"] = mode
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

    install_library_routes(app, pages, API)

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
                writer_config=resolve_page_writer(state.get("writer"), owner=owner),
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
        return audio_align.format_edited_alignment(body)

    install_run_routes(app, pages, API)
