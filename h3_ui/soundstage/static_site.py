"""Build a portable Soundstage player from the same local assets as the video renderer."""
from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from h3_app.errors import H3Error
from h3_app.soundstage.hyperframes import model3d_slot_is_ready, video_slot_is_ready
from h3_app.soundstage.visual_effects import EFFECT_PRESETS

from .effects_export import PAGE, PAGE_STATIC_DIR, VIRTUAL_HOSTS_DIR, _build_scene_assets

PLAYER = Path(__file__).with_name("static_player")
MODULES = (
    "stage", "stage_interact", "fullscreen", "hyperframe_host", "export_gpu",
    "effects", "effects_presets", "effects_canvas2d", "effects_webgpu",
    "effects_geometry", "effects_lens", "effects_shaders",
    "dialogue_stage", "dialogue_export", "subtitle_renderer", "host_loader",
)
# Leave headroom under Cloudflare Pages' 25 MiB individual asset limit.
PART_SIZE = 24 * 1024 * 1024
_MEDIA_MIMES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".glb": "model/gltf-binary",
}
_MIME_SUFFIXES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/avif": ".avif",
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _avatars(archive, dialogue, runtime):
    """Include only hosts used by spoken lines. Use portable IDs in the public site."""
    names = {line["speaker"].strip().casefold() for line in dialogue.get("lines", [])}
    speakers = []
    ids = {}
    store = None
    for speaker in dialogue.get("speakers", []):
        avatar = speaker.get("avatar") or {}
        key = avatar.get("avatar_id")
        if not key or not avatar.get("enabled"):
            continue
        matches = [speaker.get(k) for k in ("name", "save_name", "saved_name")
                   if (speaker.get(k) or "").strip().casefold() in names]
        if not matches:
            continue
        if key not in ids:
            if store is None:
                from h3_app.virtual_hosts.store import VirtualHostStore

                store = VirtualHostStore.for_runtime(runtime)
            alias = ids[key] = f"host-{len(ids)}"
            model = store.read_model_json(key)
            base = f"avatars/{alias}"
            textures = {}

            def texture(ref):
                if ref not in textures:
                    data, mime = store.read_texture_bytes(key, ref)
                    suffix = _MIME_SUFFIXES.get((mime or "").split(";", 1)[0].strip().lower()) or mimetypes.guess_extension(mime) or ".png"
                    textures[ref] = f"{len(textures)}{suffix}"
                    archive.writestr(f"{base}/tex/{textures[ref]}", data)
                return textures[ref]

            for layer in model["layers"]:
                for field in ("texture", "mask", "talk", "brow_tex"):
                    if layer.get(field):
                        layer[field] = texture(layer[field])
                if layer.get("frames"):
                    layer["frames"] = [texture(ref) for ref in layer["frames"]]
            archive.writestr(f"{base}/model.json", _json(model), compress_type=ZIP_DEFLATED)
        for name in dict.fromkeys(matches):
            speakers.append({"name": name, "slot": speaker["slot"], "avatar": {**avatar, "avatar_id": ids[key]}})
    dialogue["speakers"] = speakers


def build_site(target, *, title, audio, video, timeline, dialogue, folder, runtime):
    stills = video.get("stills") or {}
    shots = stills.get("shots") or []
    if not shots:
        raise H3Error("Create a playable stage before exporting a website.")
    folder = Path(folder).resolve()
    images = []
    for shot in shots:
        if not shot.get("url"):
            images.append(None)
            continue
        filename = parse_qs(urlsplit(shot["url"]).query).get("file", [""])[0]
        path = (folder / filename).resolve()
        if path.parent != folder or not path.is_file():
            raise H3Error("A stage image is missing. Check the shot plan and try again.")
        images.append(path)
    assets = _build_scene_assets(shots, images, stills_folder=folder, output_dir=runtime.output_dir)
    parts = {}
    paths = {}
    urls = {}
    with ZipFile(target, "w") as archive:
        for filename in ("index.html", "player.js", "player.css"):
            archive.write(PLAYER / filename, filename, compress_type=ZIP_DEFLATED)
        archive.writestr(".nojekyll", b"")
        for module in MODULES:
            archive.write(PAGE / f"{module}.js", f"{module}.js", compress_type=ZIP_DEFLATED)
        archive.write(VIRTUAL_HOSTS_DIR / "avatar.js", "avatar.js", compress_type=ZIP_DEFLATED)
        archive.write(PAGE_STATIC_DIR / "rich_subtitles.js", "rich_subtitles.js", compress_type=ZIP_DEFLATED)
        archive.write(PAGE_STATIC_DIR / "glb_viewer.js", "glb_viewer.js", compress_type=ZIP_DEFLATED)
        public_dialogue = {
            **dialogue,
            "lines": [{k: v for k, v in line.items() if k != "take"} for line in dialogue.get("lines", [])],
        }
        _avatars(archive, public_dialogue, runtime)

        def add(path):
            path = Path(path).resolve()
            if path in paths:
                return paths[path]
            suffix = path.suffix.lower()
            if suffix not in _MEDIA_MIMES or not path.is_file():
                raise H3Error(f"Missing or unsupported stage asset: {path.name}")
            name = paths[path] = f"media/{len(paths)}{suffix}"
            if path.stat().st_size <= PART_SIZE:
                archive.write(path, name)
            else:
                chunks = []
                with path.open("rb") as stream:
                    while chunk := stream.read(PART_SIZE):
                        chunks.append(f"{name}.{len(chunks)}.bin")
                        archive.writestr(chunks[-1], chunk)
                parts[name] = {"files": chunks, "type": _MEDIA_MIMES.get(suffix) or mimetypes.guess_type(name)[0] or "application/octet-stream"}
            return name

        mix = add(audio)
        for group in ("images", "masks", "depths", "normals", "clips", "models3d"):
            for url, path in assets[f"{group}_by_url"].items():
                if group not in ("clips", "models3d") and not path.resolve().is_relative_to(folder):
                    raise H3Error("A stage asset is outside the project's stills folder.")
                urls[url] = add(path)

        for i, (shot, original) in enumerate(zip(assets["timeline"], shots, strict=True)):
            if video_slot_is_ready(original.get("video")) and not shot.get("video_url"):
                raise H3Error(f"Shot {i + 1} is missing its attached video.")
            if model3d_slot_is_ready(original.get("model3d")) and not shot.get("model3d_url"):
                raise H3Error(f"Shot {i + 1} is missing its attached 3D model.")
            if shot.get("hyperframe_url"):
                html = assets["hyperframes_by_url"][shot["hyperframe_url"]].decode("utf-8")
                if clip := shot.get("video_url"):
                    html = html.replace(clip, urls[clip])
                if m3d := shot.get("model3d_url"):
                    html = html.replace(m3d, urls[m3d])
                html = html.replace("/page-common/glb_viewer.js", "glb_viewer.js")
                shot["hyperframe_url"] = f"scene-{i}.html"
                archive.writestr(shot["hyperframe_url"], html, compress_type=ZIP_DEFLATED)
            for key in ("url", "depth_url", "normal_url", "video_url", "model3d_url"):
                if shot.get(key):
                    shot[key] = urls[shot[key]]
            for layer in shot.get("effect_layers", []):
                if layer.get("mask_url"):
                    layer["mask_url"] = urls[layer["mask_url"]]
                if layer.get("mask_urls"):
                    layer["mask_urls"] = [urls[u] for u in layer["mask_urls"]]
            shot["regions"] = [{**region, "url": urls[region["url"]]} for region in shot.get("regions", [])
                               if region.get("url") in urls]
            if shot.get("video"):
                shot["video"] = {k: shot["video"][k] for k in ("enabled", "state", "rect", "window") if k in shot["video"]}
            if shot.get("model3d"):
                shot["model3d"] = {k: shot["model3d"][k] for k in ("enabled", "state", "rect", "window", "motion") if k in shot["model3d"]}
            for key in ("beat", "hyperframe", "depth_file", "normal_file"):
                shot.pop(key, None)
        sounds = timeline.get("sounds") or []
        speakers = [
            {k: s[k] for k in ("name", "tone", "pan") if k in s}
            for s in (timeline.get("speakers") or [])
            if isinstance(s, dict) and s.get("name")
        ]
        duration = float(timeline.get("duration") or 0)
        if duration <= 0:
            duration = max(
                [0.0]
                + [float(s.get("end") or 0) for s in assets["timeline"]]
                + [float(l.get("end") or 0) for l in public_dialogue.get("lines", [])]
                + [float(s.get("end") or 0) for s in sounds]
            )
        used_presets = {
            preset
            for shot in assets["timeline"]
            for preset in (shot.get("effects") or [])
            if preset in EFFECT_PRESETS
        }
        effect_presets = {
            preset: {"label": EFFECT_PRESETS[preset].get("label", preset)}
            for preset in sorted(used_presets)
        }
        music = timeline.get("music")
        scene = {
            "title": title,
            "audio": mix,
            "parts": parts,
            "duration": duration,
            "orientation": stills.get("orientation"),
            "shots": assets["timeline"],
            "speakers": speakers,
            "sounds": sounds,
            "music": {"start": float(music.get("start", 0)), "end": float(music.get("end", duration))} if isinstance(music, dict) else None,
            "dialogue": public_dialogue,
            "effect_presets": effect_presets,
            "effects_enabled": video["effects_enabled"],
            "effects_override_reduced_motion": video["effects_override_reduced_motion"],
        }
        archive.writestr("scene.json", _json(scene), compress_type=ZIP_DEFLATED)
