"""BaoCut `.bcpuppet` virtual host catalog, asset store, and 30 Hz offline/live lip-sync extractors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen
import zipfile

import numpy as np

from h3_app.audio import pcm
from h3_app.errors import H3Error

from h3_app.podcast.schema import SAMPLE_RATE_NATIVE, atomic_write_json, clamp, path_lock
from .paths import default_virtual_hosts_root, legacy_library

BAOCUT_HOSTS_BASE_URL = (
    os.getenv("H3_BAOCUT_HOSTS_URL", "").strip().rstrip("/")
    or "https://raw.githubusercontent.com/JimLiu/baocut/main/stickers/hosts"
)

AVATAR_LIP_FPS = 30
HOST_RIG_VERSION = 2  # Saved source metadata, independent of the BaoCut file format.
LIVE_SUBFRAMES_PER_TICK = 4  # 7.5 Hz * 4 = 30 Hz sub-frame lip-sync
MAX_CUSTOM_PUPPET_BYTES = 48 * 1024 * 1024  # 48 MB upload cap

_AVATAR_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_TEX_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_SMALL_CANVAS = (384, 576)


def _small_texture(data: bytes, canvas: list[int]) -> bytes | None:
    """Scale every cut by the same factor, keeping the original rig coordinates."""
    from PIL import Image

    width, height = canvas
    scale = min(_SMALL_CANVAS[0] / width, _SMALL_CANVAS[1] / height)
    with Image.open(io.BytesIO(data), formats=("PNG", "WEBP", "JPEG")) as image:
        if image.width * image.height > 16_777_216:
            return None
        size = tuple(max(1, round(d * scale)) for d in image.size)
        small = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    out = io.BytesIO()
    small.save(out, format="WEBP", lossless=True, method=1)
    return out.getvalue()

# MIT-licensed original characters from JimLiu/baocut (`stickers/hosts/host-<slug>.bcpuppet`).
BAOCUT_BUILTIN_HOSTS: tuple[dict[str, str], ...] = (
    {
        "id": "host-ren",
        "slug": "ren",
        "name": "Ren",
        "zh": "莲",
        "style": "anime",
        "gender": "male",
        "age": "twenties",
        "look": "messy navy blue hair, amber eyes; grey hoodie over a white T-shirt",
    },
    {
        "id": "host-rin",
        "slug": "rin",
        "name": "Rin",
        "zh": "凛",
        "style": "anime",
        "gender": "female",
        "age": "twenties",
        "look": "shoulder-length brown hair, brown eyes; cream cardigan over a light blue blouse",
    },
    {
        "id": "host-haru",
        "slug": "haru",
        "name": "Haru",
        "zh": "阿春",
        "style": "anime",
        "gender": "male",
        "age": "twenties",
        "look": "wavy light brown hair, green eyes; brown vest over a cream shirt",
    },
    {
        "id": "host-kenji",
        "slug": "kenji",
        "name": "Kenji",
        "zh": "健司",
        "style": "anime",
        "gender": "male",
        "age": "thirties",
        "look": "short black hair, brown eyes; navy suit jacket over a light blue shirt",
    },
    {
        "id": "host-tsubasa",
        "slug": "tsubasa",
        "name": "Tsubasa",
        "zh": "翼",
        "style": "anime",
        "gender": "male",
        "age": "teen",
        "look": "spiky black hair, blue eyes; black track jacket over a red T-shirt",
    },
    {
        "id": "host-akane",
        "slug": "akane",
        "name": "Akane",
        "zh": "茜",
        "style": "anime",
        "gender": "female",
        "age": "teen",
        "look": "red hair in a side ponytail, amber eyes; red and white track jacket",
    },
    {
        "id": "host-mio",
        "slug": "mio",
        "name": "Mio",
        "zh": "澪",
        "style": "anime",
        "gender": "female",
        "age": "twenties",
        "look": "silver bob, blue eyes; black turtleneck sweater",
    },
    {
        "id": "host-natsu",
        "slug": "natsu",
        "name": "Natsu",
        "zh": "小夏",
        "style": "anime",
        "gender": "female",
        "age": "twenties",
        "look": "orange high ponytail, brown eyes; denim jacket over a white top",
    },
    {
        "id": "host-yuki",
        "slug": "yuki",
        "name": "Yuki",
        "zh": "小雪",
        "style": "anime",
        "gender": "female",
        "age": "twenties",
        "look": "very long silver-white hair, violet eyes; cream coat with a fur collar",
    },
    {
        "id": "host-kaede",
        "slug": "kaede",
        "name": "Kaede",
        "zh": "枫",
        "style": "anime",
        "gender": "female",
        "age": "twenties",
        "look": "auburn hair in a side braid, brown eyes; cream cardigan over a light blue shirt",
    },
    {
        "id": "host-lumi",
        "slug": "lumi",
        "name": "Lumi",
        "zh": "露米",
        "style": "anime",
        "gender": "female",
        "age": "twenties",
        "look": "long wavy blonde hair, blue eyes; pink dress with a white collar",
    },
    {
        "id": "host-hikari",
        "slug": "hikari",
        "name": "Hikari",
        "zh": "光",
        "style": "anime",
        "gender": "female",
        "age": "teen",
        "look": "very long straight black hair with blunt bangs, red eyes; white blouse with a navy ribbon",
    },
    {
        "id": "host-sakura",
        "slug": "sakura",
        "name": "Sakura",
        "zh": "小樱",
        "style": "anime",
        "gender": "female",
        "age": "teen",
        "look": "long pink twin tails with white ribbons, green eyes; mint green hoodie",
    },
    {
        "id": "host-sumi",
        "slug": "sumi",
        "name": "Sumi",
        "zh": "阿澄",
        "style": "anime",
        "gender": "female",
        "age": "teen",
        "look": "short dark green hair with a star hair clip, amber eyes; navy sailor uniform with a white scarf",
    },
    {
        "id": "host-rui",
        "slug": "rui",
        "name": "Rui",
        "zh": "瑞",
        "style": "anime",
        "gender": "androgynous",
        "age": "twenties",
        "look": "straight lavender hair with bangs, grey-violet eyes; beige sweater",
    },
    {
        "id": "host-momo",
        "slug": "momo",
        "name": "Momo",
        "zh": "桃桃",
        "style": "chibi",
        "gender": "female",
        "age": "child",
        "look": "pink bob with bangs, big teal eyes; cream cable-knit sweater with a white collar",
    },
    {
        "id": "host-pip",
        "slug": "pip",
        "name": "Pip",
        "zh": "皮皮",
        "style": "chibi",
        "gender": "male",
        "age": "child",
        "look": "messy brown hair, big brown eyes; orange hoodie",
    },
    {
        "id": "host-nana",
        "slug": "nana",
        "name": "Nana",
        "zh": "娜娜",
        "style": "chibi",
        "gender": "female",
        "age": "child",
        "look": "lavender hair in two buns, big purple eyes; white sailor blouse with a red bow",
    },
    {
        "id": "host-kuro",
        "slug": "kuro",
        "name": "Kuro",
        "zh": "小黑",
        "style": "chibi",
        "gender": "female",
        "age": "child",
        "look": "long dark purple hair with blunt bangs, big amber eyes; navy capelet with a gold brooch",
    },
)

BUILTIN_BY_ID: dict[str, dict[str, str]] = {item["id"]: item for item in BAOCUT_BUILTIN_HOSTS}


def normalize_avatar_id(raw: Any, *, default: str = "") -> str:
    val = str(raw or "").strip().lower()
    if not val:
        return default
    if _AVATAR_ID_RE.match(val):
        return val
    return default


def validate_bcpuppet_bytes(raw: bytes) -> dict[str, Any]:
    """Validate a `.bcpuppet` ZIP archive and return its parsed `model.json`."""
    if not raw:
        raise H3Error("Uploaded avatar package is empty.")
    if len(raw) > MAX_CUSTOM_PUPPET_BYTES:
        raise H3Error("Avatar package exceeds the 48 MB size limit.")
    return _read_puppet_model(io.BytesIO(raw))


def _read_puppet_model(
    source: Path | io.BytesIO, *, textures: set[str] | None = None, core: set[str] | None = None,
) -> dict[str, Any]:
    try:
        zf = zipfile.ZipFile(source, "r")
    except zipfile.BadZipFile as exc:
        raise H3Error("Invalid .bcpuppet file: not a valid ZIP archive.") from exc
    with zf:
        names = set(zf.namelist())
        if "model.json" not in names:
            raise H3Error("Invalid .bcpuppet file: missing model.json at archive root.")
        try:
            model = json.loads(zf.read("model.json").decode("utf-8"))
        except Exception as exc:
            raise H3Error(f"Invalid model.json inside .bcpuppet: {exc}") from exc
        if not isinstance(model, dict):
            raise H3Error("Invalid model.json: root must be a JSON object.")
        if model.get("format") != "baocut-puppet" or model.get("version") not in (1, "1", 2, "2"):
            raise H3Error("Unsupported puppet format: expected format='baocut-puppet' version=1 or 2.")
        layers = model.get("layers")
        if not isinstance(layers, list) or not layers:
            raise H3Error("Invalid .bcpuppet file: model.json contains no layers.")
        has_base = False
        for layer in layers:
            if not isinstance(layer, dict):
                raise H3Error("Invalid .bcpuppet file: each layer must be an object.")
            refs: list[str] = []
            for key in ("texture", "mask", "talk", "brow_tex"):
                v = layer.get(key)
                if v is not None and not isinstance(v, str):
                    raise H3Error(f"Invalid texture reference for {key}.")
                if isinstance(v, str) and v.strip():
                    refs.append(v.strip())
                    if key == "texture" and not layer.get("expression"):
                        has_base = True
            frames = layer.get("frames")
            if isinstance(frames, list):
                if any(not isinstance(f, str) or not f.strip() for f in frames):
                    raise H3Error("Invalid frame texture reference.")
                refs.extend(f.strip() for f in frames)
                if frames and not layer.get("expression"):
                    has_base = True
            for ref in refs:
                norm = ref.replace("\\", "/")
                if norm.startswith("/") or ".." in Path(norm).parts or not _SAFE_TEX_RE.match(norm):
                    raise H3Error(f"Unsafe texture path inside .bcpuppet: {ref}")
                if norm not in names:
                    raise H3Error(f"Missing texture '{norm}' referenced by model.json.")
                if textures is not None:
                    textures.add(norm)
                if core is not None and not layer.get("expression"):
                    core.add(norm)
        if not has_base:
            raise H3Error("Invalid .bcpuppet file: no base textures.")
        return model


def _read_custom_index(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, list):
        raise ValueError("Invalid virtual host index.")
    # Upserts append. Keep the last record for each package in older indexes.
    entries = {}
    for entry in data:
        if isinstance(entry, dict):
            aid = normalize_avatar_id(entry.get("id"))
            if aid and aid not in BUILTIN_BY_ID:
                entries[aid] = {**entry, "id": aid}
    return entries


def _migrate_legacy_podcast_avatars(target_root: Path) -> None:
    """Import once so later requests cannot restore a deleted host from the old library."""
    marker = target_root / ".podcast-migrated"
    legacy = legacy_library(target_root)
    if marker.exists() or not legacy.is_dir() or legacy.resolve() == target_root.resolve():
        return
    index = target_root / "custom" / "index.json"
    with path_lock(index):
        if marker.exists():
            return
        try:
            current = _read_custom_index(index)
            previous = _read_custom_index(legacy / "custom" / "index.json")
            for sub in ("baocut", "custom"):
                source = legacy / sub
                if not source.is_dir():
                    continue
                destination = target_root / sub
                destination.mkdir(parents=True, exist_ok=True)
                for item in source.iterdir():
                    target = destination / item.name
                    if item.name != "index.json" and item.is_file() and not target.exists():
                        shutil.copy2(item, target)
            additions = [
                entry for aid, entry in previous.items()
                if aid not in current and (index.parent / f"{aid}.bcpuppet").is_file()
            ]
            if additions:
                atomic_write_json(index, [*current.values(), *additions])
            marker.touch()
        except (OSError, ValueError):
            # Keep the current library available and retry an incomplete migration later.
            return


def _atomic_write_bytes(target: Path, raw_bytes: bytes) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(raw_bytes)
        tmp_path.replace(target)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


class PodcastAvatarStore:
    """Manages shared MIT BaoCut host presets and custom `.bcpuppet` Virtual Host packages."""

    def __init__(self, root: Path, *, base_url: str = BAOCUT_HOSTS_BASE_URL) -> None:
        self.root = Path(root).resolve()
        self.baocut_dir = self.root / "baocut"
        self.custom_dir = self.root / "custom"
        self.base_url = base_url.rstrip("/")
        self._meta_lock = path_lock(self._custom_index_path)
        self.baocut_dir.mkdir(parents=True, exist_ok=True)
        self.custom_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_runtime(cls, runtime: Any | None = None, *, base_url: str = BAOCUT_HOSTS_BASE_URL) -> "PodcastAvatarStore":
        root = default_virtual_hosts_root(runtime)
        _migrate_legacy_podcast_avatars(root)
        return cls(root, base_url=base_url)

    @property
    def _custom_index_path(self) -> Path:
        return self.custom_dir / "index.json"

    @property
    def _voice_defaults_path(self) -> Path:
        return self.root / "voice_defaults.json"

    def _load_voice_defaults(self) -> dict[str, str]:
        with path_lock(self._voice_defaults_path):
            try:
                raw = json.loads(self._voice_defaults_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, OSError, ValueError):
                return {}
            if not isinstance(raw, dict):
                return {}
            out: dict[str, str] = {}
            for k, v in raw.items():
                aid = normalize_avatar_id(k)
                val = str(v or "").strip()
                if aid and val:
                    out[aid] = val
            return out

    def _save_voice_defaults(self, mapping: dict[str, str]) -> None:
        clean = {
            aid: str(val).strip()
            for aid, val in mapping.items()
            if normalize_avatar_id(aid) and str(val or "").strip()
        }
        with path_lock(self._voice_defaults_path):
            atomic_write_json(self._voice_defaults_path, clean)

    def get_default_voice(self, avatar_id: str) -> str:
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            return ""
        if aid not in BUILTIN_BY_ID:
            for entry in self._load_custom_index():
                if entry.get("id") == aid:
                    val = str(entry.get("default_voice_key") or "").strip()
                    if val:
                        return val
                    break
        return self._load_voice_defaults().get(aid, "")

    def set_default_voice(self, avatar_id: str, voice_key: str) -> dict[str, Any]:
        """Assign or clear the default voice library key for any builtin or custom virtual host."""
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            raise H3Error("Invalid avatar ID.")
        clean_key = str(voice_key or "").strip()
        if aid in BUILTIN_BY_ID:
            defaults = self._load_voice_defaults()
            if clean_key:
                defaults[aid] = clean_key
            else:
                defaults.pop(aid, None)
            self._save_voice_defaults(defaults)
            found = self.get_avatar(aid)
            if found is None:
                raise H3Error(f"Virtual host '{aid}' not found.")
            return found
        with self._meta_lock:
            entries = self._load_custom_index()
            found_entry: dict[str, Any] | None = None
            for entry in entries:
                if entry.get("id") == aid:
                    if clean_key:
                        entry["default_voice_key"] = clean_key
                    else:
                        entry.pop("default_voice_key", None)
                    entry["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    found_entry = dict(entry)
                    break
            if found_entry is None or not (self.custom_dir / f"{aid}.bcpuppet").is_file():
                raise H3Error(f"Custom virtual host '{aid}' not found.")
            self._save_custom_index(entries)
        defaults = self._load_voice_defaults()
        if aid in defaults:
            defaults.pop(aid, None)
            self._save_voice_defaults(defaults)
        found = self.get_avatar(aid)
        if found is None:
            raise H3Error(f"Custom virtual host '{aid}' not found.")
        return found

    def get_avatar(self, avatar_id: str) -> dict[str, Any] | None:
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            return None
        for item in self.list_presets():
            if item["id"] == aid:
                return item
        return None

    def resolve_source_ref_path(self, avatar_id: str) -> tuple[Path, str] | None:
        """Return the raw creation reference image path and MIME type if saved for this custom host."""
        aid = normalize_avatar_id(avatar_id)
        if not aid or not aid.startswith("custom-"):
            return None
        for ext, mime in ((".png", "image/png"), (".webp", "image/webp"), (".jpg", "image/jpeg"), (".jpeg", "image/jpeg")):
            cand = self.custom_dir / f"{aid}.ref{ext}"
            if cand.is_file() and cand.stat().st_size > 0:
                return cand, mime
        return None

    def set_creation_source(
        self,
        avatar_id: str,
        *,
        prompt: str | None = None,
        ref_image_path: str | Path | None = None,
        clear_ref: bool = False,
    ) -> dict[str, Any]:
        """Link a raw creation description and/or reference image durably to a custom virtual host."""
        aid = normalize_avatar_id(avatar_id)
        if not aid or not aid.startswith("custom-"):
            raise H3Error("Only custom virtual hosts can store creation sources.")
        saved_ref_name: str | None = None
        if clear_ref:
            for ext in (".png", ".webp", ".jpg", ".jpeg"):
                (self.custom_dir / f"{aid}.ref{ext}").unlink(missing_ok=True)
            saved_ref_name = ""
        elif ref_image_path is not None:
            src = Path(ref_image_path)
            if src.is_file() and src.stat().st_size > 0:
                ext = src.suffix.lower()
                if ext not in (".png", ".webp", ".jpg", ".jpeg"):
                    ext = ".png"
                for old_ext in (".png", ".webp", ".jpg", ".jpeg"):
                    if old_ext != ext:
                        (self.custom_dir / f"{aid}.ref{old_ext}").unlink(missing_ok=True)
                target = self.custom_dir / f"{aid}.ref{ext}"
                _atomic_write_bytes(target, src.read_bytes())
                saved_ref_name = target.name
        with self._meta_lock:
            entries = self._load_custom_index()
            found_entry: dict[str, Any] | None = None
            for entry in entries:
                if entry.get("id") == aid:
                    if prompt is not None:
                        clean_prompt = str(prompt).strip()
                        if clean_prompt:
                            entry["source_prompt"] = clean_prompt
                        else:
                            entry.pop("source_prompt", None)
                    if saved_ref_name is not None:
                        if saved_ref_name:
                            entry["source_ref"] = saved_ref_name
                        else:
                            entry.pop("source_ref", None)
                    entry["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    found_entry = dict(entry)
                    break
            if found_entry is None or not (self.custom_dir / f"{aid}.bcpuppet").is_file():
                raise H3Error(f"Custom virtual host '{aid}' not found.")
            self._save_custom_index(entries)
        found = self.get_avatar(aid)
        if found is None:
            raise H3Error(f"Custom virtual host '{aid}' not found.")
        return found

    def resolve_portrait_image(self, avatar_id: str) -> tuple[Path, str]:
        """Return the highest-quality portrait image for an avatar (prefers editable `base.png` over thumbnail)."""
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            raise H3Error("Invalid avatar ID.")
        if aid.startswith("custom-"):
            base_png = self.custom_dir / f"{aid}.sources" / "base.png"
            if base_png.is_file() and base_png.stat().st_size > 0:
                return base_png, "image/png"
        return self.resolve_thumbnail_path(aid)

    def _load_custom_index(self) -> list[dict[str, Any]]:
        with self._meta_lock:
            try:
                return list(_read_custom_index(self._custom_index_path).values())
            except (OSError, ValueError):
                return []

    def _save_custom_index(self, entries: list[dict[str, Any]]) -> None:
        with self._meta_lock:
            atomic_write_json(self._custom_index_path, entries)

    def _download_file(self, url: str, target: Path, *, timeout: float = 30.0, refresh: bool = False) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        with path_lock(target):
            if not refresh and target.is_file() and target.stat().st_size > 0:
                return target
            req = UrlRequest(url, headers={"User-Agent": "MiniMax-H3-PodcastStudio/1.0"})
            try:
                with urlopen(req, timeout=timeout) as resp:
                    if target.suffix == ".bcpuppet":
                        data = resp.read(MAX_CUSTOM_PUPPET_BYTES + 1)
                        validate_bcpuppet_bytes(data)
                    else:
                        data = resp.read()
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                raise H3Error(f"Could not download BaoCut host asset ({target.name}): {exc}") from exc
            if not data:
                raise H3Error(f"Downloaded empty asset for {target.name}.")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target.parent,
                    prefix=f".{target.stem}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    handle.write(data)
                tmp_path.replace(target)
            except Exception:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                raise
            return target

    @staticmethod
    def package_revision(pkg: Path) -> str:
        try:
            stat = pkg.stat()
        except FileNotFoundError:
            return ""
        if not stat.st_size:
            return ""
        return f"{stat.st_mtime_ns:x}-{stat.st_size:x}-{_SMALL_CANVAS[0]}x{_SMALL_CANVAS[1]}"

    def list_presets(self) -> list[dict[str, Any]]:
        voice_defaults = self._load_voice_defaults()
        out: list[dict[str, Any]] = []
        for item in BAOCUT_BUILTIN_HOSTS:
            aid = item["id"]
            pkg = self.baocut_dir / f"{aid}.bcpuppet"
            revision = self.package_revision(pkg)
            out.append({
                "id": aid,
                "name": item["name"],
                "zh": item["zh"],
                "style": item["style"],
                "gender": item["gender"],
                "age": item["age"],
                "look": item["look"],
                "source": "baocut",
                "license": "MIT",
                "rig_type": "baocut_v1",
                "cached": bool(revision),
                "asset_rev": revision,
                "default_voice_key": voice_defaults.get(aid, ""),
            })
        out.extend(self._custom_catalog(include_rig=True, voice_defaults=voice_defaults))
        return out

    def resolve_package_path(self, avatar_id: str, *, download: bool = True) -> Path:
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            raise H3Error("Invalid avatar ID.")
        if aid in BUILTIN_BY_ID:
            target = self.baocut_dir / f"{aid}.bcpuppet"
            if target.is_file() and target.stat().st_size > 0:
                return target
            if not download:
                raise H3Error(f"Avatar preset '{aid}' is not cached yet.")
            return self._download_file(f"{self.base_url}/{aid}.bcpuppet", target, timeout=60.0)
        custom_target = self.custom_dir / f"{aid}.bcpuppet"
        if custom_target.is_file() and custom_target.stat().st_size > 0:
            return custom_target
        raise H3Error(f"Unknown avatar preset '{aid}'.")

    def resolve_thumbnail_path(self, avatar_id: str) -> tuple[Path, str]:
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            raise H3Error("Invalid avatar ID.")
        if aid in BUILTIN_BY_ID:
            target = self.baocut_dir / f"{aid}.webp"
            if not (target.is_file() and target.stat().st_size > 0):
                self._download_file(f"{self.base_url}/{aid}.webp", target, timeout=20.0)
            return target, "image/webp"
        for ext, mime in ((".webp", "image/webp"), (".png", "image/png"), (".jpg", "image/jpeg")):
            cand = self.custom_dir / f"{aid}{ext}"
            if cand.is_file() and cand.stat().st_size > 0:
                return cand, mime
        # Fallback: extract face/body texture from the custom .bcpuppet (supports .webp and legacy .png)
        pkg = self.resolve_package_path(aid, download=False)
        with zipfile.ZipFile(pkg, "r") as zf:
            names = set(zf.namelist())
            for candidate in (
                "textures/face.webp",
                "textures/face.png",
                "textures/face_base.webp",
                "textures/face_base.png",
                "textures/body.webp",
                "textures/body.png",
                "textures/body_inner.webp",
                "textures/body_inner.png",
            ):
                if candidate in names:
                    ext = Path(candidate).suffix.lower()
                    mime = "image/webp" if ext == ".webp" else "image/png"
                    out_thumb = self.custom_dir / f"{aid}{ext}"
                    out_thumb.write_bytes(zf.read(candidate))
                    return out_thumb, mime
        raise H3Error(f"No thumbnail found for avatar '{aid}'.")

    def read_model_json(self, avatar_id: str) -> dict[str, Any]:
        aid = normalize_avatar_id(avatar_id)
        pkg = self.resolve_package_path(aid, download=True)
        with path_lock(pkg):
            try:
                return _read_puppet_model(pkg)
            except H3Error:
                if aid not in BUILTIN_BY_ID:
                    raise
            # Replace corrupt preset caches only after validating the new download.
            self._download_file(f"{self.base_url}/{aid}.bcpuppet", pkg, timeout=60.0, refresh=True)
            return _read_puppet_model(pkg)

    def _write_small_texture_from_bytes(
        self,
        aid: str,
        clean: str,
        raw_bytes: bytes,
        *,
        info_crc: int,
        info_size: int,
        model_crc: int,
        canvas: list[int],
    ) -> tuple[bytes | None, str]:
        """Resize/encode one texture into `.small/<aid>/` cache, returning `(bytes_or_none, status)`."""
        revision = f"{clean}:{info_crc}:{info_size}:{model_crc}:{_SMALL_CANVAS}"
        key = hashlib.sha256(revision.encode()).hexdigest()
        target = self.root / ".small" / aid / f"{key}.webp"

        def read_cached() -> bytes | None:
            try:
                cached = target.read_bytes()
            except FileNotFoundError:
                return None
            if cached[8:12] == b"WEBP" and int.from_bytes(cached[4:8], "little") + 8 == len(cached):
                return cached
            return None

        cached = read_cached()
        if cached:
            return cached, "reused"
        with path_lock(target):
            cached = read_cached()
            if cached:
                return cached, "reused"
            if not isinstance(canvas, list) or len(canvas) != 2 or not all(type(d) is int and d > 0 for d in canvas):
                return None, "skipped"
            if all(d <= limit for d, limit in zip(canvas, _SMALL_CANVAS)):
                return None, "skipped"
            data = _small_texture(raw_bytes, canvas)
            if data is None:
                return None, "skipped"
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
            temp_path = Path(tmp.name)
            try:
                with tmp:
                    tmp.write(data)
                temp_path.replace(target)
            finally:
                temp_path.unlink(missing_ok=True)
            return data, "generated"

    def _cached_small_texture(
        self,
        aid: str,
        zf: zipfile.ZipFile,
        clean: str,
        *,
        stats: dict[str, int] | None = None,
        canvas: list[int] | None = None,
        model_crc: int | None = None,
    ) -> bytes | None:
        # Include the model CRC because a canvas change also changes every cut's scale.
        info = zf.getinfo(clean)
        mcrc = zf.getinfo("model.json").CRC if model_crc is None else model_crc
        revision = f"{clean}:{info.CRC}:{info.file_size}:{mcrc}:{_SMALL_CANVAS}"
        key = hashlib.sha256(revision.encode()).hexdigest()
        target = self.root / ".small" / aid / f"{key}.webp"

        def read_cached() -> bytes | None:
            try:
                cached = target.read_bytes()
            except FileNotFoundError:
                return None
            if cached[8:12] == b"WEBP" and int.from_bytes(cached[4:8], "little") + 8 == len(cached):
                if stats is not None:
                    stats["reused"] += 1
                return cached
            return None

        cached = read_cached()
        if cached:
            return cached
        eff_canvas = canvas if canvas is not None else json.loads(zf.read("model.json")).get("canvas", [1024, 1536])
        if not isinstance(eff_canvas, list) or len(eff_canvas) != 2 or not all(type(d) is int and d > 0 for d in eff_canvas):
            return None
        if all(d <= limit for d, limit in zip(eff_canvas, _SMALL_CANVAS)):
            return None
        data, status = self._write_small_texture_from_bytes(
            aid,
            clean,
            zf.read(info),
            info_crc=info.CRC,
            info_size=info.file_size,
            model_crc=mcrc,
            canvas=eff_canvas,
        )
        if stats is not None and status in ("reused", "generated"):
            stats[status] += 1
        return data

    def prepare_compact_library(
        self, *, download: bool = False, report: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Prepare referenced textures one host at a time. Startup never needs the network."""
        hosts = [host for host in self.list_presets() if download or host["cached"]]
        stats = {"generated": 0, "reused": 0}
        failures = []
        max_workers = min(8, max(2, os.cpu_count() or 4))
        for index, host in enumerate(hosts, 1):
            aid = host["id"]
            if report:
                report(f"{index}/{len(hosts)} · {host['name']}")
            try:
                pkg = self.resolve_package_path(aid, download=download)
                with path_lock(pkg):
                    textures: set[str] = set()
                    model = _read_puppet_model(pkg, textures=textures)
                    canvas = model.get("canvas", [1024, 1536])
                    if not isinstance(canvas, list) or len(canvas) != 2 or not all(type(d) is int and d > 0 for d in canvas):
                        raise H3Error("Invalid canvas dimensions.")
                    if all(d <= limit for d, limit in zip(canvas, _SMALL_CANVAS)):
                        continue
                    with zipfile.ZipFile(pkg) as zf:
                        model_crc = zf.getinfo("model.json").CRC
                        jobs = []
                        for name in sorted(textures):
                            info = zf.getinfo(name)
                            jobs.append((name, zf.read(info), info.CRC, info.file_size))
                    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(jobs)))) as pool:
                        results = list(
                            pool.map(
                                lambda item: self._write_small_texture_from_bytes(
                                    pkg.stem,
                                    item[0],
                                    item[1],
                                    info_crc=item[2],
                                    info_size=item[3],
                                    model_crc=model_crc,
                                    canvas=canvas,
                                ),
                                jobs,
                            )
                        )
                    for (name, _, _, _), (data, status) in zip(jobs, results):
                        if data is None:
                            raise H3Error(f"Cannot resize {name}.")
                        if status in ("reused", "generated"):
                            stats[status] += 1
            except Exception as exc:
                failures.append({"id": aid, "name": host["name"], "error": str(exc)})
        return {**stats, "total": len(hosts), "ready": len(hosts) - len(failures), "failures": failures}

    def prepare_small_textures(self, avatar_id: str, puppet_bytes: bytes) -> None:
        """Warm the local cache for a freshly generated package in parallel, without changing exports."""
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            return
        try:
            with zipfile.ZipFile(io.BytesIO(puppet_bytes)) as zf:
                canvas = json.loads(zf.read("model.json")).get("canvas", [1024, 1536])
                if not isinstance(canvas, list) or len(canvas) != 2 or not all(type(d) is int and d > 0 for d in canvas):
                    return
                if all(d <= limit for d, limit in zip(canvas, _SMALL_CANVAS)):
                    return
                model_crc = zf.getinfo("model.json").CRC
                jobs = []
                for name in zf.namelist():
                    if name.startswith("textures/") and name.lower().endswith((".png", ".webp")):
                        info = zf.getinfo(name)
                        jobs.append((name, zf.read(info), info.CRC, info.file_size))
            if not jobs:
                return
            workers = min(len(jobs), min(12, max(2, os.cpu_count() or 4)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(
                    pool.map(
                        lambda item: self._write_small_texture_from_bytes(
                            aid,
                            item[0],
                            item[1],
                            info_crc=item[2],
                            info_size=item[3],
                            model_crc=model_crc,
                            canvas=canvas,
                        ),
                        jobs,
                    )
                )
        except (OSError, ValueError, KeyError, ImportError, zipfile.BadZipFile):
            return  # A cache failure must not fail an already completed build.

    def preview_textures(
        self, avatar_id: str, *, expressions: bool,
    ) -> tuple[str, dict[str, Any], dict[str, bytes]]:
        """Read a stage's base or expression textures together from one package revision."""
        pkg = self.resolve_package_path(avatar_id)
        textures: set[str] = set()
        core: set[str] = set()
        images = {}
        with path_lock(pkg):
            revision = self.package_revision(pkg)
            model = _read_puppet_model(pkg, textures=textures, core=core)
            canvas = model.get("canvas", [1024, 1536])
            remaining = MAX_CUSTOM_PUPPET_BYTES
            with zipfile.ZipFile(pkg) as zf:
                model_crc = zf.getinfo("model.json").CRC
                for name in sorted(textures - core if expressions else core):
                    if zf.getinfo(name).file_size > MAX_CUSTOM_PUPPET_BYTES:
                        raise H3Error("Avatar texture too large for preview.")
                    data = (
                        self._cached_small_texture(
                            pkg.stem, zf, name, canvas=canvas, model_crc=model_crc
                        )
                        or zf.read(name)
                    )
                    remaining -= len(data)
                    if remaining < 0:
                        raise H3Error("Avatar preview exceeds the package size limit.")
                    images[name] = data
        return revision, model, images

    def read_texture_bytes(self, avatar_id: str, rel_path: str, *, small: bool = False) -> tuple[bytes, str]:
        clean = str(rel_path or "").strip().replace("\\", "/").lstrip("/")
        if not clean or ".." in Path(clean).parts or not _SAFE_TEX_RE.match(clean):
            raise H3Error("Invalid avatar texture path.")
        pkg = self.resolve_package_path(avatar_id, download=True)
        with zipfile.ZipFile(pkg, "r") as zf:
            if clean not in zf.namelist():
                raise H3Error(f"Texture '{clean}' not found in '{avatar_id}'.")
            if small and clean.lower().endswith((".png", ".webp", ".jpg", ".jpeg")):
                try:
                    compact = self._cached_small_texture(pkg.stem, zf, clean)
                    if compact:
                        return compact, "image/webp"
                except (OSError, ValueError, KeyError, ImportError):
                    pass  # Optional cache or codec unavailable. Serve the original.
            data = zf.read(clean)
        ext = Path(clean).suffix.lower()
        mime = {
            ".png": "image/png",
            ".webp": "image/webp",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(ext, "application/octet-stream")
        return data, mime

    def import_custom_bcpuppet(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        display_name: str = "",
    ) -> dict[str, Any]:
        model = validate_bcpuppet_bytes(raw_bytes)
        inferred_name = (
            " ".join(str(display_name or model.get("name") or Path(filename or "custom").stem).split())[:60]
            or "Custom Host"
        )
        slug_base = re.sub(r"[^a-z0-9]+", "-", inferred_name.lower()).strip("-")[:28] or "host"
        short_hash = hashlib.sha1(raw_bytes).hexdigest()[:6]
        aid = f"custom-{slug_base}-{short_hash}"
        target = self.custom_dir / f"{aid}.bcpuppet"
        with path_lock(target):
            _atomic_write_bytes(target, raw_bytes)
        rig_type = (
            "mesh_webgl2"
            if (model.get("rig_type") == "mesh_webgl2" or model.get("version") in (2, "2"))
            else "baocut_v1"
        )
        pipeline = str((model.get("rig") or {}).get("pipeline") or ("nextgen" if rig_type == "mesh_webgl2" else "classic"))
        layer_count = len(model.get("layers") or [])
        look_label = (
            f"Next-Gen WebGL2 rig ({layer_count} mesh parts)"
            if rig_type == "mesh_webgl2"
            else (
                f"Multiplexed .bcpuppet ({layer_count} layers)"
                if pipeline == "compact"
                else f"Custom .bcpuppet ({layer_count} layers)"
            )
        )
        entry = {
            "id": aid,
            "name": inferred_name,
            "style": str((model.get("profile") or {}).get("id") or "custom")[:32],
            "gender": "",
            "look": look_label,
            "rig_type": rig_type,
            "pipeline": pipeline,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.upsert_custom_avatar_entry(entry)
        return {
            **entry,
            "zh": "",
            "age": "",
            "source": "custom",
            "license": "Custom",
            "cached": True,
            "default_voice_key": "",
        }

    def sources_dir(self, avatar_id: str) -> Path:
        aid = normalize_avatar_id(avatar_id)
        if not aid or not aid.startswith("custom-"):
            raise H3Error("Only custom virtual hosts have editable layer sources.")
        return self.custom_dir / f"{aid}.sources"

    def source_thumbnail(self, avatar_id: str, path: Path) -> Path | None:
        """Cache workbench previews separately from the editable source PNGs."""
        from PIL import Image

        revision = self.package_revision(path)
        if not revision:
            return None
        target = self.root / ".small" / normalize_avatar_id(avatar_id) / "sources" / f"{path.stem}-{revision}.webp"
        with path_lock(target):
            if target.is_file() and target.stat().st_size:
                return target
            with Image.open(path) as image:
                if image.width <= _SMALL_CANVAS[0] and image.height <= _SMALL_CANVAS[1]:
                    return None
                image.thumbnail(_SMALL_CANVAS, Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                image.save(buf, "WEBP", lossless=True, method=1)
            target.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(target, buf.getvalue())
            return target

    def has_editable_sources(self, avatar_id: str) -> bool:
        aid = normalize_avatar_id(avatar_id)
        if not aid or not aid.startswith("custom-"):
            return False
        return (self.custom_dir / f"{aid}.sources" / "base.png").is_file()

    def can_upgrade_rig(self, avatar_id: str) -> bool:
        if not self.has_editable_sources(avatar_id):
            return False
        return self._can_upgrade_sources(self.sources_dir(avatar_id))

    @staticmethod
    def _can_upgrade_sources(directory: Path) -> bool:
        try:
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            meta = {}
        except (OSError, ValueError):
            return False
        if not isinstance(meta, dict) or meta.get("dirty"):
            return False
        version = meta.get("rig_version", 1)
        if not isinstance(version, int) or version >= HOST_RIG_VERSION:
            return False
        required = ("partmap", "bald", "lids", "mouth_open")
        return all((directory / f"{key}.png").is_file() for key in required)

    def update_custom_bcpuppet(
        self,
        avatar_id: str,
        raw_bytes: bytes,
        *,
        thumb_webp: bytes | None = None,
    ) -> dict[str, Any]:
        """Atomically replace an existing custom `.bcpuppet` package in-place, preserving its ID."""
        aid = normalize_avatar_id(avatar_id)
        if not aid or not aid.startswith("custom-"):
            raise H3Error("Only custom virtual hosts can be updated.")
        model = validate_bcpuppet_bytes(raw_bytes)
        target = self.custom_dir / f"{aid}.bcpuppet"
        if not target.is_file():
            raise H3Error(f"Custom virtual host '{aid}' not found.")
        with path_lock(target):
            _atomic_write_bytes(target, raw_bytes)
            if thumb_webp:
                _atomic_write_bytes(self.custom_dir / f"{aid}.webp", thumb_webp)
            shutil.rmtree(self.root / ".small" / aid, ignore_errors=True)
        rig_type = (
            "mesh_webgl2"
            if (model.get("rig_type") == "mesh_webgl2" or model.get("version") in (2, "2"))
            else "baocut_v1"
        )
        pipeline = str((model.get("rig") or {}).get("pipeline") or ("nextgen" if rig_type == "mesh_webgl2" else "classic"))
        layer_count = len(model.get("layers") or [])
        look_label = (
            f"Next-Gen WebGL2 rig ({layer_count} mesh parts)"
            if rig_type == "mesh_webgl2"
            else (
                f"Multiplexed .bcpuppet ({layer_count} layers)"
                if pipeline == "compact"
                else f"Custom .bcpuppet ({layer_count} layers)"
            )
        )
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._meta_lock:
            entries = self._load_custom_index()
            found: dict[str, Any] | None = None
            for entry in entries:
                if entry.get("id") == aid:
                    entry["look"] = look_label
                    entry["rig_type"] = rig_type
                    entry["pipeline"] = pipeline
                    entry["updated_at"] = now
                    found = dict(entry)
                    break
            if found is None:
                found = {
                    "id": aid,
                    "name": str(model.get("name") or aid)[:60],
                    "style": str((model.get("profile") or {}).get("id") or "custom")[:32],
                    "gender": "",
                    "look": look_label,
                    "rig_type": rig_type,
                    "pipeline": pipeline,
                    "created_at": now,
                    "updated_at": now,
                }
                entries.append(found)
            self._save_custom_index(entries)
        return {
            **found,
            "zh": "",
            "age": "",
            "source": "custom",
            "license": "Custom",
            "cached": True,
            "has_sources": self.has_editable_sources(aid),
            "default_voice_key": str(found.get("default_voice_key") or ""),
        }

    def list_custom_avatars(self) -> list[dict[str, Any]]:
        """Return only user-created / uploaded custom `.bcpuppet` virtual hosts."""
        return self._custom_catalog()

    def _custom_catalog(
        self,
        *,
        include_rig: bool = False,
        only_id: str = "",
        voice_defaults: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        fallback_voices = voice_defaults if voice_defaults is not None else self._load_voice_defaults()
        out = []
        for entry in self._load_custom_index():
            aid = entry["id"]
            if only_id and aid != only_id:
                continue
            revision = self.package_revision(self.custom_dir / f"{aid}.bcpuppet")
            if not revision:
                continue
            has_sources = self.has_editable_sources(aid)
            default_voice = str(entry.get("default_voice_key") or fallback_voices.get(aid, "")).strip()
            source_prompt = str(entry.get("source_prompt") or "").strip()
            has_source_ref = self.resolve_source_ref_path(aid) is not None
            out.append({
                "id": aid,
                "name": str(entry.get("name") or aid),
                "style": str(entry.get("style") or "custom"),
                "gender": str(entry.get("gender") or ""),
                "look": str(entry.get("look") or "Custom .bcpuppet package"),
                "rig_type": str(entry.get("rig_type") or "baocut_v1"),
                "pipeline": str(entry.get("pipeline") or "classic"),
                "created_at": str(entry.get("created_at") or ""),
                "updated_at": str(entry.get("updated_at") or entry.get("created_at") or ""),
                "source": "custom",
                "license": "Custom",
                "cached": True,
                "has_sources": has_sources,
                "default_voice_key": default_voice,
                "source_prompt": source_prompt,
                "has_source_ref": has_source_ref,
            })
            if include_rig:
                out[-1].update(
                    zh="", age="", asset_rev=revision,
                    can_upgrade=has_sources and self._can_upgrade_sources(self.sources_dir(aid)),
                )
        return out

    def get_custom_avatar(self, avatar_id: str) -> dict[str, Any] | None:
        aid = normalize_avatar_id(avatar_id)
        if not aid:
            return None
        matches = self._custom_catalog(only_id=aid)
        return matches[0] if matches else None

    def upsert_custom_avatar_entry(self, entry: dict[str, Any]) -> None:
        aid = normalize_avatar_id(entry.get("id"))
        if not aid:
            raise H3Error("Invalid custom avatar ID.")
        with self._meta_lock:
            entries = [e for e in self._load_custom_index() if e.get("id") != aid]
            entries.append(dict(entry))
            self._save_custom_index(entries)

    def rename_custom_avatar(self, avatar_id: str, new_name: str) -> dict[str, Any]:
        aid = normalize_avatar_id(avatar_id)
        clean = " ".join(str(new_name or "").split())[:60]
        if not aid or not aid.startswith("custom-"):
            raise H3Error("Only custom virtual hosts can be renamed.")
        if not clean:
            raise H3Error("Virtual host name cannot be empty.")
        with self._meta_lock:
            entries = self._load_custom_index()
            found: dict[str, Any] | None = None
            for entry in entries:
                if entry.get("id") == aid:
                    entry["name"] = clean
                    entry["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    found = dict(entry)
                    break
            if found is None or not (self.custom_dir / f"{aid}.bcpuppet").is_file():
                raise H3Error(f"Custom virtual host '{aid}' not found.")
            self._save_custom_index(entries)
        return {
            **found,
            "zh": "",
            "age": "",
            "source": "custom",
            "license": "Custom",
            "cached": True,
            "default_voice_key": str(found.get("default_voice_key") or ""),
        }

    def delete_custom_avatar(self, avatar_id: str) -> bool:
        aid = normalize_avatar_id(avatar_id)
        if not aid or not aid.startswith("custom-"):
            raise H3Error("Only custom uploaded avatars can be deleted.")
        src_dir = self.sources_dir(aid)
        with path_lock(src_dir), path_lock(self.custom_dir / f"{aid}.bcpuppet"):
            removed = False
            for suffix in (".bcpuppet", ".png", ".webp", ".jpg", ".ref.png", ".ref.webp", ".ref.jpg", ".ref.jpeg"):
                p = self.custom_dir / f"{aid}{suffix}"
                if p.is_file():
                    p.unlink(missing_ok=True)
                    removed = True
            shutil.rmtree(self.root / ".small" / aid, ignore_errors=True)
            if src_dir.is_dir():
                shutil.rmtree(src_dir, ignore_errors=True)
                removed = True
            with self._meta_lock:
                entries = [e for e in self._load_custom_index() if e.get("id") != aid]
                self._save_custom_index(entries)
            defaults = self._load_voice_defaults()
            if aid in defaults:
                defaults.pop(aid, None)
                self._save_voice_defaults(defaults)
        return removed


VirtualHostStore = PodcastAvatarStore


# ---------------------------------------------------------------------------
# Lip-Sync Signal Extraction (30 Hz offline + live sub-frame)
# ---------------------------------------------------------------------------

_ROUND_CHARS = frozenset("ouōóǒòūúǔùwおおううぉォオウヴ오우")
_WIDE_CHARS = frozenset("ieīíǐìēéěèyえいエイエィ이예에")
_OPEN_CHARS = frozenset("aāáǎàああアァ아")


def _word_vowel_hint(word: str) -> float | None:
    """Return a rough vowel bias in [-1, 1] (-1 round O/U, +1 wide I/E, 0 open A) or None."""
    if not word:
        return None
    s = word.lower()
    r_cnt = sum(1 for ch in s if ch in _ROUND_CHARS)
    w_cnt = sum(1 for ch in s if ch in _WIDE_CHARS)
    o_cnt = sum(1 for ch in s if ch in _OPEN_CHARS)
    total = r_cnt + w_cnt + o_cnt
    if total == 0:
        return None
    if r_cnt > w_cnt and r_cnt >= o_cnt:
        return -0.82
    if w_cnt > r_cnt and w_cnt >= o_cnt:
        return 0.82
    if o_cnt > 0:
        return 0.0
    return clamp((w_cnt - r_cnt) / float(total), -0.85, 0.85)


def _subframe_spectral_vowel(chunk: np.ndarray, sample_rate: int, frame_rms: float) -> float:
    """Estimate a smooth vowel shape in [-1, 1] (-1 round, +1 wide) from 3-band spectral balance."""
    if frame_rms < 0.012 or len(chunk) < 64:
        return 0.0
    n = len(chunk)
    win = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(chunk * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    e_low = float(np.sum(spec[(freqs >= 140.0) & (freqs < 700.0)] ** 2))
    e_mid = float(np.sum(spec[(freqs >= 700.0) & (freqs < 2100.0)] ** 2))
    e_hi = float(np.sum(spec[(freqs >= 2100.0) & (freqs < 5200.0)] ** 2))
    tot = e_low + e_mid + e_hi
    if tot < 1e-10:
        return 0.0
    r_low = e_low / tot
    r_hi = e_hi / tot
    # Round vowels (o/u) concentrate energy in F1 (<700 Hz); wide vowels (i/e) push strong F2/F3 (>2100 Hz).
    raw = (r_hi * 2.4) - (r_low * 1.15)
    return float(clamp(raw, -1.0, 1.0))


def _rms_to_mouth_open(val_rms: float, *, floor: float = 0.010, ceil: float = 0.22) -> float:
    if val_rms <= floor:
        return 0.0
    norm = clamp((val_rms - floor) / max(1e-5, ceil - floor), 0.0, 1.0)
    return float(norm ** 0.72)


def extract_live_lip_subframes(
    samples: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE_NATIVE,
    subframes: int = LIVE_SUBFRAMES_PER_TICK,
    text_hint: str = "",
) -> tuple[list[float], list[float]]:
    """Split a 7.5 Hz live audio tick into 4 × 30 Hz `(mouth_open, vowel)` sub-frames."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    k = max(1, int(subframes))
    if len(arr) == 0:
        return ([0.0] * k, [0.0] * k)
    step = max(1, len(arr) // k)
    text_v = _word_vowel_hint(text_hint) if text_hint else None
    mouths: list[float] = []
    vowels: list[float] = []
    for i in range(k):
        seg = arr[i * step : (i + 1) * step if i < k - 1 else len(arr)]
        if len(seg) == 0:
            mouths.append(0.0)
            vowels.append(0.0)
            continue
        r = float(np.sqrt(np.mean(seg * seg)))
        m = _rms_to_mouth_open(r)
        v = _subframe_spectral_vowel(seg, sample_rate, r)
        if text_v is not None and m > 0.14:
            v = float(clamp(0.55 * v + 0.45 * text_v, -1.0, 1.0))
        mouths.append(round(m, 3))
        vowels.append(round(v, 3))
    return mouths, vowels


def extract_offline_lip_track(
    audio_path: Path,
    *,
    words: Sequence[dict[str, Any]] = (),
    fps: int = AVATAR_LIP_FPS,
) -> tuple[list[float], list[float], float]:
    """Compute a 30 Hz `(mouth_open, vowel)` track for one isolated host WAV stem (vectorized NumPy)."""
    sr = SAMPLE_RATE_NATIVE
    samples = np.asarray(pcm.load_audio_file(Path(audio_path), sr, stereo=False), dtype=np.float32).reshape(-1)
    if len(samples) == 0 or sr <= 0:
        return [], [], 0.0
    duration_s = len(samples) / float(sr)
    hop = max(1, int(round(sr / float(fps))))
    n_frames = max(1, int(math.ceil(len(samples) / float(hop))))

    # Pad to exact multiple of hop and reshape once for vectorized RMS + batched FFT.
    pad_len = n_frames * hop - len(samples)
    padded = np.pad(samples, (0, pad_len)) if pad_len > 0 else samples
    frames = padded.reshape(n_frames, hop)
    raw_rms = np.sqrt(np.mean(frames * frames, axis=1, dtype=np.float64)).astype(np.float32)

    raw_vowel = np.zeros(n_frames, dtype=np.float32)
    voiced_idx = np.flatnonzero(raw_rms >= 0.012)
    if len(voiced_idx) > 0 and hop >= 64:
        win = np.hanning(hop).astype(np.float32)
        freqs = np.fft.rfftfreq(hop, d=1.0 / float(sr))
        m_low = (freqs >= 140.0) & (freqs < 700.0)
        m_mid = (freqs >= 700.0) & (freqs < 2100.0)
        m_hi = (freqs >= 2100.0) & (freqs < 5200.0)
        # Process voiced frames in chunks of 4096 to keep peak RAM tiny even on 1-hour episodes.
        for start in range(0, len(voiced_idx), 4096):
            batch_ids = voiced_idx[start : start + 4096]
            spec = np.abs(np.fft.rfft(frames[batch_ids] * win, axis=1))
            pwr = spec * spec
            e_low = np.sum(pwr[:, m_low], axis=1)
            e_mid = np.sum(pwr[:, m_mid], axis=1)
            e_hi = np.sum(pwr[:, m_hi], axis=1)
            tot = e_low + e_mid + e_hi
            valid = tot > 1e-10
            vals = np.zeros(len(batch_ids), dtype=np.float32)
            if np.any(valid):
                r_low = e_low[valid] / tot[valid]
                r_hi = e_hi[valid] / tot[valid]
                vals[valid] = np.clip((r_hi * 2.4) - (r_low * 1.15), -1.0, 1.0).astype(np.float32)
            raw_vowel[batch_ids] = vals

    # Adaptive ceiling based on 95th percentile of voiced frames so quiet/loud voices both open nicely.
    voiced = raw_rms[voiced_idx]
    p95 = float(np.percentile(voiced, 95)) if len(voiced) >= 10 else 0.20
    ceil = max(0.08, min(0.45, p95 * 1.15))
    floor = max(0.008, min(0.018, ceil * 0.06))

    # Vectorized target mouth curve + fast asymmetric attack/release smoothing at 30 Hz.
    targets = np.clip((raw_rms - floor) / max(1e-5, ceil - floor), 0.0, 1.0)
    targets = np.where(raw_rms > floor, np.power(targets, 0.72), 0.0).astype(np.float32)

    mouth_arr = np.zeros(n_frames, dtype=np.float32)
    prev = 0.0
    alpha_up = 0.68
    alpha_dn = 0.34
    for i, target in enumerate(targets.tolist()):
        prev = prev + (alpha_up if target >= prev else alpha_dn) * (target - prev)
        mouth_arr[i] = prev

    # Blend word-aligned vowel hints when Step 4 alignment exists.
    vowel_arr = raw_vowel.copy()
    if words:
        for w in words:
            hint = _word_vowel_hint(str(w.get("word") or ""))
            if hint is None:
                continue
            s_ms = float(w.get("global_start_ms") if w.get("global_start_ms") is not None else (w.get("start_ms") or 0.0))
            e_ms = float(w.get("global_end_ms") if w.get("global_end_ms") is not None else (w.get("end_ms") or s_ms + 80.0))
            f0 = max(0, int(math.floor((s_ms / 1000.0) * fps)))
            f1 = min(n_frames, max(f0 + 1, int(math.ceil((e_ms / 1000.0) * fps))))
            sl_m = mouth_arr[f0:f1]
            mask = sl_m > 0.12
            if np.any(mask):
                sl_v = vowel_arr[f0:f1]
                sl_v[mask] = np.clip(0.40 * sl_v[mask] + 0.60 * hint, -1.0, 1.0)

    # Mild temporal smoothing on vowel to avoid single-frame flips.
    if n_frames >= 3:
        v_smooth = vowel_arr.copy()
        v_smooth[1:-1] = 0.25 * vowel_arr[:-2] + 0.50 * vowel_arr[1:-1] + 0.25 * vowel_arr[2:]
        vowel_arr = v_smooth

    return (
        np.round(mouth_arr, 2).tolist(),
        np.round(vowel_arr, 2).tolist(),
        round(duration_s, 3),
    )


def build_episode_avatar_tracks(
    project: dict[str, Any],
    project_dir: Path,
    timeline: dict[str, Any],
) -> dict[str, Any]:
    """Build or return cached 30 Hz lip-sync tracks for `track_1_host_a.wav` and `track_2_host_b.wav`."""
    export_dir = Path(project_dir) / "export"
    t1 = export_dir / "track_1_host_a.wav"
    t2 = export_dir / "track_2_host_b.wav"
    if not t1.is_file() or not t2.is_file():
        raise H3Error("Build 4-Bus Stems & Master in Step 5 before loading offline avatar lip-sync tracks.")

    all_words = list(timeline.get("words") or [])
    words_a = [w for w in all_words if w.get("speaker") == "host_a"]
    words_b = [w for w in all_words if w.get("speaker") == "host_b"]

    from h3_app.podcast.schema import file_signature

    sig_parts = [
        file_signature(t1),
        file_signature(t2),
        f"w:{len(words_a)}:{len(words_b)}",
    ]
    sig = hashlib.sha1("|".join(sig_parts).encode("utf-8")).hexdigest()[:16]
    cache_path = export_dir / "avatar_lipsync_tracks.json"
    with path_lock(cache_path):
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("sig") == sig:
                    return cached
            except Exception:
                pass
        mouth_a, vowel_a, dur_a = extract_offline_lip_track(t1, words=words_a, fps=AVATAR_LIP_FPS)
        mouth_b, vowel_b, dur_b = extract_offline_lip_track(t2, words=words_b, fps=AVATAR_LIP_FPS)
        payload = {
            "format": "baocut-puppet-track-lite",
            "version": 1,
            "sig": sig,
            "fps": AVATAR_LIP_FPS,
            "duration_s": max(dur_a, dur_b),
            "host_a": {"mouth": mouth_a, "vowel": vowel_a},
            "host_b": {"mouth": mouth_b, "vowel": vowel_b},
        }
        atomic_write_json(cache_path, payload)
        return payload


def build_soundstage_avatar_tracks(
    audio_path: Path,
    lines: Sequence[dict[str, Any]],
    *,
    fps: int = AVATAR_LIP_FPS,
    chunks: Sequence[dict[str, Any]] | None = None,
    takes_dir: Path | str | None = None,
    duration_s: float | None = None,
) -> dict[str, Any]:
    """Build or return cached 30 Hz per-speaker lip-sync tracks for a Sound Stage mix.

    When ``chunks`` and ``takes_dir`` are provided, each speaker's mouth/vowel envelope is extracted
    directly from its dry saved chunk WAV (``takes_dir/<take>.wav``), eliminating BGM/SFX mouth-bleed
    and overlapping-speaker cross-talk. Missing takes fall back to ``audio_path`` (preferring the
    dry lossless speech master).
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise H3Error("Mix audio file not found.")

    takes_root = Path(takes_dir) if takes_dir else None
    st = audio_path.stat()
    line_sig_parts = [f"v2:{st.st_size}:{st.st_mtime_ns}:{fps}"]
    speakers_order: list[str] = []
    seen_fold: set[str] = set()

    def _register_speaker(name: str) -> str:
        spk = str(name or "").strip()
        if not spk:
            return ""
        fold = spk.casefold()
        if fold not in seen_fold:
            seen_fold.add(fold)
            speakers_order.append(spk)
        return fold

    for line in lines or ():
        fold = _register_speaker(line.get("speaker") or "")
        if fold:
            line_sig_parts.append(f"L:{fold}:{line.get('start', 0)}:{line.get('end', 0)}")

    chunk_take_paths: list[tuple[dict[str, Any], Path | None]] = []
    for chunk in chunks or ():
        if not isinstance(chunk, dict):
            continue
        _register_speaker(chunk.get("name") or "")
        take_key = str(chunk.get("take") or "").strip()
        take_wav = (takes_root / f"{take_key}.wav") if (takes_root is not None and take_key) else None
        if take_wav is not None and take_wav.is_file():
            tst = take_wav.stat()
            line_sig_parts.append(
                f"T:{take_key}:{tst.st_size}:{tst.st_mtime_ns}:{chunk.get('start', 0)}:{chunk.get('end', 0)}"
            )
            chunk_take_paths.append((chunk, take_wav))
        else:
            line_sig_parts.append(f"M:{chunk.get('name', '')}:{chunk.get('start', 0)}:{chunk.get('end', 0)}")
            chunk_take_paths.append((chunk, None))

    sig = hashlib.sha1("|".join(line_sig_parts).encode("utf-8")).hexdigest()[:16]
    cache_path = audio_path.with_name(f"{audio_path.stem}_avatar_tracks.json")

    with path_lock(cache_path):
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("sig") == sig:
                    return cached
            except Exception:
                pass

        use_dry_takes = bool(chunk_take_paths) and any(wav is not None for _, wav in chunk_take_paths)
        fallback_needed = (not use_dry_takes) or any(wav is None for _, wav in chunk_take_paths)

        base_mouth_arr: np.ndarray | None = None
        base_vowel_arr: np.ndarray | None = None
        dur_s = float(duration_s or 0.0)
        if fallback_needed or dur_s <= 0.0:
            bm_list, bv_list, audio_dur = extract_offline_lip_track(audio_path, fps=fps)
            base_mouth_arr = np.asarray(bm_list, dtype=np.float32)
            base_vowel_arr = np.asarray(bv_list, dtype=np.float32)
            if dur_s <= 0.0:
                dur_s = float(audio_dur)

        if dur_s <= 0.0 and lines:
            dur_s = max(float(line.get("end") or 0.0) for line in lines)
        n_frames = (
            len(base_mouth_arr)
            if (base_mouth_arr is not None and len(base_mouth_arr) > 0 and not use_dry_takes)
            else max(0, int(math.ceil(dur_s * fps)))
        )

        tracks: dict[str, dict[str, list[float]]] = {}
        if n_frames > 0:
            mouth_by_spk: dict[str, np.ndarray] = {spk.casefold(): np.zeros(n_frames, dtype=np.float32) for spk in speakers_order}
            vowel_by_spk: dict[str, np.ndarray] = {spk.casefold(): np.zeros(n_frames, dtype=np.float32) for spk in speakers_order}

            if use_dry_takes:
                for chunk, take_wav in chunk_take_paths:
                    fold = str(chunk.get("name") or "").strip().casefold()
                    if fold not in mouth_by_spk:
                        continue
                    c_start = float(chunk.get("start") or 0.0)
                    c_end = float(chunk.get("end") or c_start)
                    if c_end <= c_start:
                        continue
                    f0 = max(0, int(math.floor(c_start * fps)))
                    f1 = min(n_frames, max(f0 + 1, int(math.ceil(c_end * fps))))
                    span = f1 - f0
                    if span <= 0:
                        continue
                    if take_wav is not None:
                        cm_list, cv_list, _ = extract_offline_lip_track(take_wav, fps=fps)
                        cm = np.asarray(cm_list, dtype=np.float32)
                        cv = np.asarray(cv_list, dtype=np.float32)
                        if len(cm) == 0:
                            continue
                        if len(cm) != span:
                            src_x = np.linspace(0.0, 1.0, len(cm), dtype=np.float32)
                            dst_x = np.linspace(0.0, 1.0, span, dtype=np.float32)
                            cm = np.interp(dst_x, src_x, cm).astype(np.float32)
                            cv = np.interp(dst_x, src_x, cv).astype(np.float32)
                    elif base_mouth_arr is not None and base_vowel_arr is not None:
                        src_end = min(len(base_mouth_arr), f1)
                        if src_end <= f0:
                            continue
                        cm = base_mouth_arr[f0:src_end]
                        cv = base_vowel_arr[f0:src_end]
                        f1 = src_end
                        span = f1 - f0
                    else:
                        continue

                    # Gate out silent pauses between sub-lines within a multi-line chunk if line intervals exist.
                    sub_lines = chunk.get("lines")
                    if isinstance(sub_lines, list) and sub_lines:
                        sub_mask = np.zeros(span, dtype=bool)
                        has_any = False
                        for sl in sub_lines:
                            ls = float(sl.get("start") or 0.0)
                            le = float(sl.get("end") or ls)
                            if le > ls:
                                lf0 = max(0, int(math.floor(ls * fps)) - f0)
                                lf1 = min(span, max(lf0 + 1, int(math.ceil(le * fps)) - f0))
                                if lf1 > lf0:
                                    sub_mask[lf0:lf1] = True
                                    has_any = True
                        if has_any:
                            cm = np.where(sub_mask, cm, 0.0)
                            cv = np.where(sub_mask, cv, 0.0)

                    prev_m = mouth_by_spk[fold][f0:f1]
                    take_wins = cm >= prev_m
                    mouth_by_spk[fold][f0:f1] = np.maximum(prev_m, cm)
                    vowel_by_spk[fold][f0:f1] = np.where(take_wins, cv, vowel_by_spk[fold][f0:f1])
            elif base_mouth_arr is not None and base_vowel_arr is not None:
                for spk in speakers_order:
                    fold = spk.casefold()
                    mask = np.zeros(n_frames, dtype=bool)
                    for line in lines or ():
                        if str(line.get("speaker") or "").strip().casefold() != fold:
                            continue
                        s_sec = float(line.get("start") or 0.0)
                        e_sec = float(line.get("end") or s_sec)
                        if e_sec <= s_sec:
                            continue
                        f0 = max(0, int(math.floor(s_sec * fps)))
                        f1 = min(n_frames, max(f0 + 1, int(math.ceil(e_sec * fps))))
                        mask[f0:f1] = True
                    mouth_by_spk[fold] = np.where(mask, base_mouth_arr[:n_frames], 0.0)
                    vowel_by_spk[fold] = np.where(mask, base_vowel_arr[:n_frames], 0.0)

            # Blend word-aligned vowel hints onto active speech frames for every speaker.
            for line in lines or ():
                fold = str(line.get("speaker") or "").strip().casefold()
                if fold not in mouth_by_spk:
                    continue
                s_sec = float(line.get("start") or 0.0)
                e_sec = float(line.get("end") or s_sec)
                if e_sec <= s_sec:
                    continue
                f0 = max(0, int(math.floor(s_sec * fps)))
                f1 = min(n_frames, max(f0 + 1, int(math.ceil(e_sec * fps))))
                words_obj = line.get("words")
                word_items = words_obj.get("items") if isinstance(words_obj, dict) else ()
                m_arr = mouth_by_spk[fold]
                v_arr = vowel_by_spk[fold]
                for w in word_items or ():
                    hint = _word_vowel_hint(str(w.get("text") or w.get("word") or ""))
                    if hint is None:
                        continue
                    ws = float(w.get("start") if w.get("start") is not None else s_sec)
                    we = float(w.get("end") if w.get("end") is not None else ws + 0.08)
                    wf0 = max(f0, int(math.floor(ws * fps)))
                    wf1 = min(f1, max(wf0 + 1, int(math.ceil(we * fps))))
                    sl_m = m_arr[wf0:wf1]
                    active_w = sl_m > 0.12
                    if np.any(active_w):
                        sl_v = v_arr[wf0:wf1]
                        sl_v[active_w] = np.clip(0.40 * sl_v[active_w] + 0.60 * hint, -1.0, 1.0)

            for spk in speakers_order:
                fold = spk.casefold()
                tracks[fold] = {
                    "name": spk,
                    "mouth": np.round(mouth_by_spk[fold], 2).tolist(),
                    "vowel": np.round(vowel_by_spk[fold], 2).tolist(),
                }
        payload = {
            "format": "baocut-soundstage-track-lite",
            "version": 2,
            "sig": sig,
            "fps": fps,
            "duration_s": dur_s,
            "source": "dry_takes" if use_dry_takes else "master",
            "speakers": tracks,
        }
        atomic_write_json(cache_path, payload)
        return payload
