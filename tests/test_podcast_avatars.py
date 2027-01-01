"""Tests for BaoCut `.bcpuppet` virtual host catalog, store, lip-sync extractors, and routes."""

from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from h3_app.audio import pcm
from h3_app.errors import H3Error
from h3_app.virtual_hosts import providers, store as podcast_avatars
from h3_app.podcast import schema as podcast_schema


def _make_sample_bcpuppet(name: str = "Test Host") -> bytes:
    buf = io.BytesIO()
    model = {
        "format": "baocut-puppet",
        "version": 1,
        "name": name,
        "canvas": [512, 768],
        "profile": {"id": "anime_half", "facing": "front", "glasses": False},
        "anchors": {
            "head": {"cx": 256, "cy": 200, "rx": 90, "ry": 110},
            "neck_y": 310,
            "top_y": 10,
            "bottom_y": 767,
            "chest": {"cx": 256, "cy": 560, "rx": 140, "ry": 90},
        },
        "layers": [
            {"id": "body", "texture": "textures/body.png", "x": 0, "y": 200, "w": 512, "h": 568, "group": "body", "depth": 0},
            {"id": "face", "texture": "textures/face.png", "x": 160, "y": 90, "w": 192, "h": 220, "group": "head", "depth": 0},
            {
                "id": "mouth",
                "texture": "textures/mouth_closed.png",
                "frames": ["textures/mouth_closed.png", "textures/mouth_open.png"],
                "visemes": ["closed", "open"],
                "x": 230,
                "y": 250,
                "w": 52,
                "h": 30,
                "group": "head",
                "depth": 0,
                "role": "mouth",
            },
        ],
    }
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGBA", (32, 24), (10, 20, 30, 128)).save(image, "PNG")
    tiny_png = image.getvalue()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("model.json", json.dumps(model))
        zf.writestr("textures/body.png", tiny_png)
        zf.writestr("textures/face.png", tiny_png)
        zf.writestr("textures/mouth_closed.png", tiny_png)
        zf.writestr("textures/mouth_open.png", tiny_png)
    return buf.getvalue()


def test_schema_default_and_normalize_speaker_avatar():
    proj = podcast_schema.new_project_payload("Avatar Test")
    assert proj["speakers"]["host_a"]["avatar"]["avatar_id"] == "host-ren"
    assert proj["speakers"]["host_b"]["avatar"]["avatar_id"] == "host-rin"
    assert proj["speakers"]["host_a"]["avatar"]["enabled"] is True

    proj["speakers"]["host_a"]["avatar"] = {
        "enabled": False,
        "avatar_id": "host-akane",
        "flip_x": True,
        "scale": 5.0,
    }
    proj["speakers"]["host_b"]["avatar"] = {"avatar_id": "../evil"}
    norm = podcast_schema.normalize_project(proj)
    assert norm["speakers"]["host_a"]["avatar"] == {
        "enabled": False,
        "avatar_id": "host-akane",
        "flip_x": True,
        "scale": 1.8,
    }
    assert norm["speakers"]["host_b"]["avatar"]["avatar_id"] == "host-rin"


def test_avatar_store_catalog_and_custom_bcpuppet_roundtrip(tmp_path: Path):
    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    presets = store.list_presets()
    assert len(presets) == 19
    assert all(p["license"] == "MIT" and p["source"] == "baocut" for p in presets)

    raw = _make_sample_bcpuppet("My Custom Host")
    entry = store.import_custom_bcpuppet("my_host.bcpuppet", raw)
    assert entry["id"].startswith("custom-my-custom-host-")
    assert entry["source"] == "custom"

    model = store.read_model_json(entry["id"])
    assert model["format"] == "baocut-puppet"
    assert model["name"] == "My Custom Host"

    tex_bytes, mime = store.read_texture_bytes(entry["id"], "textures/face.png")
    assert mime == "image/png"
    assert tex_bytes.startswith(b"\x89PNG")

    thumb_path, thumb_mime = store.resolve_thumbnail_path(entry["id"])
    assert thumb_path.is_file()
    assert thumb_mime == "image/png"

    with pytest.raises(H3Error):
        store.read_texture_bytes(entry["id"], "../secret.txt")

    assert store.delete_custom_avatar(entry["id"]) is True
    assert all(p["id"] != entry["id"] for p in store.list_presets())


def test_legacy_migration_does_not_restore_deleted_hosts(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path))
    legacy = podcast_avatars.PodcastAvatarStore(tmp_path / "podcast_projects" / "_avatars")
    entry = legacy.import_custom_bcpuppet("host.bcpuppet", _make_sample_bcpuppet())
    store = podcast_avatars.VirtualHostStore.for_runtime()
    assert store.delete_custom_avatar(entry["id"])
    assert podcast_avatars.VirtualHostStore.for_runtime().list_custom_avatars() == []
    assert legacy.get_custom_avatar(entry["id"]) is not None


def test_custom_catalog_uses_last_valid_record_per_package(tmp_path: Path):
    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    entry = store.import_custom_bcpuppet("host.bcpuppet", _make_sample_bcpuppet())
    store._save_custom_index([entry, None, {"id": "../bad"}, {**entry, "name": "Updated"}])
    custom = store.list_custom_avatars()
    assert len(custom) == 1 and custom[0]["name"] == "Updated"
    assert store.get_custom_avatar(entry["id"]) == custom[0]
    assert [row["name"] for row in store.list_presets() if row["source"] == "custom"] == ["Updated"]


def test_preset_download_and_cache_repair(tmp_path: Path, monkeypatch):
    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    target = store.baocut_dir / "host-ren.bcpuppet"
    responses = iter([b"not a zip", b"bad replacement", _make_sample_bcpuppet()])
    monkeypatch.setattr(podcast_avatars, "urlopen", lambda req, timeout: io.BytesIO(next(responses)))
    with pytest.raises(H3Error):
        store.read_model_json("host-ren")
    assert not target.exists()
    target.write_bytes(b"old corrupt cache")
    with pytest.raises(H3Error):
        store.read_model_json("host-ren")
    assert target.read_bytes() == b"old corrupt cache"
    assert store.read_model_json("host-ren")["name"] == "Test Host"
    assert store.read_model_json("host-ren")["name"] == "Test Host"


def test_workshop_compact_cache_is_local_and_idempotent(tmp_path: Path, monkeypatch):
    from h3_workshop import _warm_host_textures

    monkeypatch.setenv("H3_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(podcast_avatars, "urlopen", lambda *_a, **_kw: pytest.fail("unexpected download"))
    store = podcast_avatars.VirtualHostStore.for_runtime()
    (store.baocut_dir / "host-ren.bcpuppet").write_bytes(b"invalid")
    (store.baocut_dir / "host-rin.bcpuppet").write_bytes(_make_sample_bcpuppet())
    store.import_custom_bcpuppet("custom.bcpuppet", _make_sample_bcpuppet())
    _warm_host_textures(None)
    assert len(list((store.root / ".small").glob("*/*.webp"))) == 8
    progress = []
    result = store.prepare_compact_library(report=progress.append)
    assert len(progress) == result["total"] == 3
    assert result["ready"] == 2
    assert result["generated"] == 0 and result["reused"] == 8
    assert result["failures"][0]["id"] == "host-ren"


def test_compact_texture_cache_reuse_repair_and_invalidation(tmp_path: Path, monkeypatch):
    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    raw = _make_sample_bcpuppet()
    aid = store.import_custom_bcpuppet("test.bcpuppet", raw)["id"]
    cache = tmp_path / ".small" / aid
    rel = "textures/face.png"
    original = store.read_texture_bytes(aid, rel)
    compact = store.read_texture_bytes(aid, rel, small=True)
    assert compact[1] == "image/webp"
    next(cache.glob("*.webp")).write_bytes(b"truncated")
    assert store.read_texture_bytes(aid, rel, small=True) == compact
    with monkeypatch.context() as patch:
        patch.setattr(podcast_avatars, "_small_texture", lambda *_: pytest.fail("unexpected resize"))
        assert podcast_avatars.PodcastAvatarStore(tmp_path).read_texture_bytes(aid, rel, small=True) == compact
    store.update_custom_bcpuppet(aid, _make_sample_bcpuppet("Updated"))
    assert not cache.exists()
    monkeypatch.setattr(podcast_avatars, "_small_texture", lambda *_: None)
    assert store.read_texture_bytes(aid, rel, small=True) == original
    with pytest.raises(H3Error):
        store.read_texture_bytes(aid, "../secret.png", small=True)


def test_source_thumbnail_reused_until_source_changes(tmp_path):
    from PIL import Image

    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    aid = "custom-preview"
    source = store.sources_dir(aid) / "base.png"
    source.parent.mkdir(parents=True)
    Image.new("RGBA", (800, 1200), (100, 120, 150, 128)).save(source)
    preview = store.source_thumbnail(aid, source)
    with Image.open(preview) as image:
        assert image.size == (384, 576)
        assert image.getpixel((0, 0))[3] == 128
    stamp = preview.stat().st_mtime_ns
    assert store.source_thumbnail(aid, source).stat().st_mtime_ns == stamp
    Image.new("RGB", (1200, 800), "red").save(source)
    assert store.source_thumbnail(aid, source) != preview


def test_validate_bcpuppet_rejects_bad_archive():
    with pytest.raises(H3Error, match="not a valid ZIP"):
        podcast_avatars.validate_bcpuppet_bytes(b"not a zip")


def test_live_and_offline_lipsync_extractors(tmp_path: Path):
    sr = podcast_schema.SAMPLE_RATE_NATIVE
    t = np.arange(podcast_schema.FRAME_SAMPLES, dtype=np.float32) / float(sr)
    # Silence then voiced 350 Hz (round-ish) tone
    voiced = 0.18 * np.sin(2.0 * np.pi * 350.0 * t).astype(np.float32)
    silent = np.zeros_like(voiced)

    m_sil, v_sil = podcast_avatars.extract_live_lip_subframes(silent)
    assert len(m_sil) == 4 and all(x == 0.0 for x in m_sil)
    assert len(v_sil) == 4

    m_voi, v_voi = podcast_avatars.extract_live_lip_subframes(voiced, text_hint="oh")
    assert len(m_voi) == 4 and all(x > 0.3 for x in m_voi)
    assert all(x < 0.0 for x in v_voi)  # low freq + "oh" -> round vowel (< 0)

    # Offline 1.0 s WAV: 0.5s silence + 0.5s 3000 Hz wide-ish sound
    t_off = np.arange(sr, dtype=np.float32) / float(sr)
    sig = np.zeros(sr, dtype=np.float32)
    sig[sr // 2 :] = 0.2 * np.sin(2.0 * np.pi * 2800.0 * t_off[sr // 2 :])
    wav_path = tmp_path / "host_a.wav"
    pcm.write_wav(sig, sr, wav_path)

    words = [{"word": "see", "global_start_ms": 500, "global_end_ms": 950}]
    mouth, vowel, dur = podcast_avatars.extract_offline_lip_track(wav_path, words=words, fps=30)
    assert dur == pytest.approx(1.0, abs=0.05)
    assert len(mouth) >= 28
    assert max(mouth[:10]) < 0.05
    assert max(mouth[16:]) > 0.4
    assert max(vowel[16:]) > 0.4  # high freq + "see" -> wide vowel (> 0)


def test_avatar_api_routes_roundtrip(tmp_path: Path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from h3_ui.podcast import avatar_routes

    from h3_ui.virtual_hosts import routes
    monkeypatch.setattr(routes, "owner_of", lambda _req: "test-owner")
    app = FastAPI()
    pstore = podcast_schema.PodcastStore(tmp_path / "podcasts")
    astore = podcast_avatars.PodcastAvatarStore(tmp_path / "podcasts" / "_avatars")
    proj = podcast_schema.new_project_payload("API Test")
    pstore.save(proj)

    avatar_routes.install_avatar_routes(
        app,
        api="/podcast/api",
        store=lambda: pstore,
        avatar_store=lambda: astore,
        project_payload=lambda _owner, pid: {"project": pstore.load(pid)},
    )
    client = TestClient(app)

    r_list = client.get("/podcast/api/avatars")
    assert r_list.status_code == 200
    assert len(r_list.json()["avatars"]) == 19

    raw = _make_sample_bcpuppet("Route Host")
    r_up = client.post(
        "/podcast/api/avatars/upload",
        files={"file": ("route_host.bcpuppet", raw, "application/zip")},
        data={"project_id": proj["project_id"], "role": "host_a"},
    )
    assert r_up.status_code == 200
    body = r_up.json()
    aid = body["avatar"]["id"]
    assert body["project"]["speakers"]["host_a"]["avatar"]["avatar_id"] == aid

    r_model = client.get(f"/podcast/api/avatars/{aid}/model.json")
    assert r_model.status_code == 200
    assert r_model.json()["name"] == "Route Host"
    revision = r_model.headers["x-avatar-revision"]
    assert revision and revision == astore.list_presets()[-1]["asset_rev"]
    for asset in ("model.json", "thumb", "tex/textures/face.png?size=small"):
        cached = client.get(f"/podcast/api/avatars/{aid}/{asset}" + ("&" if "?" in asset else "?") + f"v={revision}")
        assert cached.status_code == 200
        assert cached.headers["cache-control"] == "private, max-age=31536000, immutable"

    r_tex = client.get(f"/podcast/api/avatars/{aid}/tex/textures/face.png")
    assert r_tex.status_code == 200
    assert r_tex.content.startswith(b"\x89PNG")
    from PIL import Image

    small = client.get(f"/podcast/api/avatars/{aid}/tex/textures/face.png?size=small")
    assert small.headers["content-type"] == "image/webp"
    with Image.open(io.BytesIO(small.content)) as img:
        assert img.size == (24, 18)
        assert img.getpixel((0, 0))[3] == 128
    assert Image.open(io.BytesIO(r_tex.content)).size == (32, 24)

    from email.parser import BytesParser
    from email.policy import default

    preview_url = f"/podcast/api/avatars/{aid}/preview?v={revision}"
    preview = client.get(preview_url)
    assert preview.status_code == 200 and "immutable" in preview.headers["cache-control"]
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {preview.headers['content-type']}\r\n\r\n".encode() + preview.content
    )
    cuts = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()}
    assert json.loads(cuts.pop("@model")) == r_model.json()
    revalidated = client.get(f"/podcast/api/avatars/{aid}/preview", headers={"If-None-Match": preview.headers["etag"]})
    assert revalidated.status_code == 304 and not revalidated.content
    assert set(cuts) == {"textures/body.png", "textures/face.png", "textures/mouth_closed.png", "textures/mouth_open.png"}
    assert cuts["textures/face.png"] == small.content

    astore.resolve_package_path(aid).write_bytes(_make_sample_bcpuppet("Updated Route Host"))
    assert client.get(preview_url).status_code == 409
    updated = client.get(f"/podcast/api/avatars/{aid}/model.json?v={revision}")
    assert updated.headers["x-avatar-revision"] != revision
    assert "no-cache" in updated.headers["cache-control"]
    r_del = client.delete(f"/podcast/api/avatars/{aid}")
    assert r_del.status_code == 200
    assert not (astore.root / ".small" / aid).exists()


def _write_synthetic_partmap_and_base(tmp_path: Path):
    from PIL import Image

    w, h = 256, 384
    bg = (0, 177, 64)
    base = np.full((h, w, 3), bg, dtype=np.uint8)
    part = np.full((h, w, 3), bg, dtype=np.uint8)
    bald = np.full((h, w, 3), bg, dtype=np.uint8)

    # Back hair (blue)
    base[40:260, 50:206] = (45, 55, 110)
    part[40:260, 50:206] = (0, 0, 255)
    # Body / clothes (grey)
    base[200:384, 40:216] = (80, 90, 100)
    part[200:384, 40:216] = (128, 128, 128)
    bald[200:384, 40:216] = (80, 90, 100)
    # Neck (orange)
    base[180:210, 110:146] = (235, 195, 170)
    part[180:210, 110:146] = (255, 128, 0)
    bald[180:210, 110:146] = (235, 195, 170)
    # Face (yellow)
    base[70:185, 80:176] = (242, 206, 182)
    part[70:185, 80:176] = (255, 255, 0)
    bald[55:185, 80:176] = (242, 206, 182)
    # Eyes (sclera white + iris cyan)
    for x0, x1 in ((95, 120), (136, 161)):
        base[110:130, x0:x1] = (250, 250, 252)
        part[110:130, x0:x1] = (255, 255, 255)
        base[113:127, x0 + 6 : x1 - 6] = (60, 110, 180)
        part[113:127, x0 + 6 : x1 - 6] = (0, 255, 255)
    # Brows (purple)
    base[96:102, 95:122] = (40, 30, 30)
    part[96:102, 95:122] = (128, 0, 255)
    base[96:102, 134:161] = (40, 30, 30)
    part[96:102, 134:161] = (128, 0, 255)
    # Mouth (dark red)
    base[154:160, 116:140] = (150, 70, 70)
    part[154:160, 116:140] = (128, 0, 0)
    # Side hair (magenta) + Front hair (red)
    base[90:210, 62:82] = (45, 55, 110)
    part[90:210, 62:82] = (255, 0, 255)
    base[40:92, 72:184] = (55, 65, 130)
    part[40:92, 72:184] = (255, 0, 0)

    lids = base.copy()
    lids[110:130, 95:120] = (242, 206, 182)
    lids[120:123, 95:120] = (30, 25, 25)
    lids[110:130, 136:161] = (242, 206, 182)
    lids[120:123, 136:161] = (30, 25, 25)

    smile = base.copy()
    smile[150:166, 110:146] = (210, 90, 95)

    paths: dict[str, Path] = {}
    for key, arr in (
        ("base", base),
        ("partmap", part),
        ("bald", bald),
        ("lids", lids),
        ("smile", smile),
    ):
        p = tmp_path / f"{key}.png"
        Image.fromarray(arr, mode="RGB").save(p, "PNG")
        paths[key] = p
    for mk in ("half", "open", "round", "wide"):
        m_arr = base.copy()
        m_arr[150:166, 114:142] = (180, 60, 70)
        p = tmp_path / f"mouth_{mk}.png"
        Image.fromarray(m_arr, mode="RGB").save(p, "PNG")
        paths[f"mouth_{mk}"] = p
    return paths


def test_generated_avatar_quality_checks(tmp_path: Path):
    from PIL import Image
    from h3_app.virtual_hosts import creator as avatar_creator

    paths = _write_synthetic_partmap_and_base(tmp_path)
    mouths = {v: paths[f"mouth_{v}"] for v in ("half", "open", "round", "wide")}

    def pack():
        raw, _ = avatar_creator.slice_and_pack_bcpuppet(
            name="Quality", style="anime", base_path=paths["base"], partmap_path=paths["partmap"],
            bald_path=paths["bald"], lids_path=paths["lids"], mouth_paths=mouths,
        )
        return podcast_avatars.validate_bcpuppet_bytes(raw)["quality"]

    assert "identical" in pack()["warnings"][0]
    pose = np.array(Image.open(paths["mouth_wide"]))
    pose[153:159, 110:146] = (90, 30, 40)
    Image.fromarray(pose).save(mouths["wide"])
    assert pack()["warnings"] == []
    mouths["half"] = paths["base"]
    paths["lids"] = paths["base"]
    pm = np.array(Image.open(paths["partmap"]))
    pm[110:130, 95:120] = (255, 255, 0)
    Image.fromarray(pm).save(paths["partmap"])
    report = pack()
    assert len(report["eye_mask_pixels"]) == 1
    assert report["mouth_change_pixels"]["half"] == 0
    warnings = " ".join(report["warnings"])
    assert "blink" in warnings and "eye mask" in warnings and "half" in warnings
    mouths.clear()
    with pytest.raises(H3Error, match="mouth movement"):
        pack()
    Image.new("RGB", (256, 384), "blue").save(paths["partmap"])
    with pytest.raises(H3Error, match="partmap"):
        pack()
    Image.new("RGB", (256, 384), "green").save(paths["base"])
    with pytest.raises(H3Error, match="foreground"):
        pack()


def test_bad_map_stops_early_and_static_lips_retry_only_speech(tmp_path, monkeypatch):
    from h3_app.virtual_hosts import creator

    draft = tmp_path / "_drafts" / "quality"
    draft.mkdir(parents=True)
    (draft / "draft.json").write_text('{"width":256,"height":384}')
    paths = _write_synthetic_partmap_and_base(tmp_path)
    (draft / "base.png").write_bytes(paths["base"].read_bytes())
    store = podcast_avatars.VirtualHostStore(tmp_path)
    calls = []
    outputs = {"partmap": "base", "mouth": "base", "bald": "bald", "lids": "lids"}

    def edit(prompt, **kwargs):
        key = ("partmap" if "segmentation map" in prompt else "bald" if "smooth and bare" in prompt
               else "lids" if "blink" in prompt else "mouth")
        calls.append(key)
        return paths[outputs[key]]

    monkeypatch.setattr(creator, "_run_layer_edit", edit)
    options = dict(avatar_store=store, draft_id="quality", name="Retry", expression_preset="none",
                   services=None, runtime=None)
    with pytest.raises(H3Error, match="partmap"):
        creator.build_puppet_from_draft(**options)
    assert calls == ["partmap"]
    outputs["partmap"] = "partmap"
    with pytest.raises(H3Error, match="mouth movement"):
        creator.build_puppet_from_draft(**options)
    assert not store.list_custom_avatars()
    outputs["mouth"] = "mouth_open"
    calls.clear()
    creator.build_puppet_from_draft(**options)
    assert sorted(calls) == ["lids", "mouth", "mouth"]  # blink shares the open mouth
    assert not (draft / "pending.json").exists()


def test_shifted_edits_and_static_frames_are_repaired_locally(tmp_path):
    from PIL import Image
    from h3_app.virtual_hosts import slicer

    paths = _write_synthetic_partmap_and_base(tmp_path)
    original = np.array(Image.open(paths["mouth_round"]))
    shifted = np.roll(original, (2, -3), axis=(0, 1))
    Image.fromarray(shifted).save(paths["mouth_round"])
    exposure = np.clip(np.array(Image.open(paths["base"]), dtype=np.int16) + 24, 0, 255)
    Image.fromarray(exposure.astype(np.uint8)).save(paths["mouth_open"])
    raw, _ = slicer.slice_and_pack_bcpuppet(
        name="Shift", style="anime", base_path=paths["base"], partmap_path=paths["partmap"],
        bald_path=paths["bald"], lids_path=paths["lids"],
        mouth_paths={"half": paths["base"], "open": paths["mouth_open"], "round": paths["mouth_round"]},
        expression_paths={"smile": paths["base"]},
    )
    model = podcast_avatars.validate_bcpuppet_bytes(raw)
    mouth = next(layer for layer in model["layers"] if layer.get("role") == "mouth")
    assert mouth["visemes"] == ["closed", "round"]
    assert model["expressions"] == []
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        frame = np.array(Image.open(io.BytesIO(archive.read(mouth["frames"][1]))))
        x, y = mouth["x"], mouth["y"]
        np.testing.assert_array_equal(frame[:, :, :3], original[y:y + mouth["h"], x:x + mouth["w"]])


def test_fringe_check_ignores_interior_green():
    from h3_app.virtual_hosts.slicer import _has_green_fringe

    rgb = np.zeros((80, 80, 3), dtype=np.uint8)
    mask = np.zeros((80, 80), dtype=bool)
    mask[10:70, 10:70] = True
    rgb[30:50, 30:50, 1] = 180
    assert not _has_green_fringe(rgb, mask)
    rgb[10:12, 10:70, 1] = 180
    assert _has_green_fringe(rgb, mask)


def test_failed_quality_check_keeps_bundled_avatar(tmp_path: Path):
    from h3_app.virtual_hosts import creator as avatar_creator

    store = podcast_avatars.PodcastAvatarStore(tmp_path / "hosts")
    raw = _make_sample_bcpuppet()
    aid = store.import_custom_bcpuppet("working.bcpuppet", raw)["id"]
    sources = store.sources_dir(aid)
    sources.mkdir(parents=True, exist_ok=True)
    paths = _write_synthetic_partmap_and_base(sources)
    for pose in ("half", "open", "round", "wide"):
        paths[f"mouth_{pose}"].write_bytes(paths["base"].read_bytes())
    meta = sources / "meta.json"
    meta.write_text('{"dirty": true}', encoding="utf-8")
    with pytest.raises(H3Error, match="mouth movement"):
        avatar_creator.rebundle_avatar_from_sources(avatar_store=store, avatar_id=aid)
    assert store.resolve_package_path(aid).read_bytes() == raw
    assert json.loads(meta.read_text(encoding="utf-8"))["dirty"]


def _mock_partmap(monkeypatch, paths):
    from h3_app.generation.results import GenerationUpdate

    def generate(engine, model, resolution, batch, prompt, references, runtime, **kwargs):
        assert (engine, model) == ("nano_banana", "gemini-nano-banana-3")
        assert "segmentation map" in prompt and len(references) == 1
        yield GenerationUpdate([str(paths["partmap"])], "done")

    monkeypatch.setattr(providers, "generate_hosted_image", generate)


def test_avatar_creator_prompts_and_slicer_roundtrip(tmp_path: Path, monkeypatch):
    from h3_app.virtual_hosts import creator as avatar_creator

    t2i_p = avatar_creator.build_base_portrait_prompt("silver hair, blue hoodie", style="anime", has_reference=False)
    assert "#00B140" in t2i_p and "silver hair, blue hoodie" in t2i_p
    i2i_p = avatar_creator.build_base_portrait_prompt("keep glasses", style="chibi", has_reference=True)
    assert "attached reference image" in i2i_p and "chibi" in i2i_p.lower()

    paths = _write_synthetic_partmap_and_base(tmp_path)
    puppet_bytes, thumb_webp = avatar_creator.slice_and_pack_bcpuppet(
        name="Synth Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["lids"],
        mouth_paths={k: paths[f"mouth_{k}"] for k in ("half", "open", "round", "wide")},
        expression_paths={"smile": paths["smile"]},
    )
    assert thumb_webp[:4] == b"RIFF"
    model = podcast_avatars.validate_bcpuppet_bytes(puppet_bytes)
    assert model["format"] == "baocut-puppet"
    layer_ids = {layer["id"] for layer in model["layers"]}
    for expected in ("back_hair", "body", "face", "eye_L", "eye_R", "eye_L_closed", "eye_R_closed", "mouth", "expr_smile", "side_hair", "front_hair", "brows"):
        assert expected in layer_ids
    mouth_layer = next(layer for layer in model["layers"] if layer["id"] == "mouth")
    assert mouth_layer["visemes"] == ["closed", "half", "open", "round", "wide"]
    layers = {layer["id"]: layer for layer in model["layers"]}
    assert 122 <= layers["brows"]["split_x"] <= 134  # Gap between the two cuts
    assert layers["iris_L"]["range"] == [4.5, 2.4]
    assert list(layers).index("brows") < list(layers).index("expr_smile")
    from PIL import Image
    with zipfile.ZipFile(io.BytesIO(puppet_bytes)) as archive:
        for key, expected in (("face", (242, 206, 182)), ("brows", (40, 30, 30))):
            layer = layers[key]
            texture = Image.open(io.BytesIO(archive.read(layer["texture"])))
            assert texture.getpixel((105 - layer["x"], 99 - layer["y"])) == (*expected, 255)

    # End-to-end 2-step Ideogram 4.6 Dev orchestration with mocked generator + input_dir staging
    from types import SimpleNamespace
    from h3_app.generation.results import GenerationUpdate

    def _upd(output, status):
        return GenerationUpdate(output=output, status=status)

    calls = []
    fake_input_dir = tmp_path / "comfy_input"
    fake_rt = SimpleNamespace(input_dir=fake_input_dir)

    def _fake_ideogram(req, _services, _runtime, *, progress=None):
        calls.append((req.snapback, bool(req.reference_images), req.width, req.height, req.reference_images))
        # Verify any reference image was staged as a relative filename inside runtime.input_dir!
        for ref_name in req.reference_images:
            assert not Path(ref_name).is_absolute()
            assert (fake_input_dir / ref_name).is_file()
        if callable(progress):
            progress((1, 12), desc="Sampling")
        yield _upd(None, "Running mock Ideogram 4.6 Dev…")
        if not req.reference_images:
            yield _upd([str(paths["base"])], "done")
            return
        if "segmentation map" in req.prompt:
            yield _upd([str(paths["partmap"])], "done")
        elif "smooth and bare" in req.prompt:
            yield _upd([str(paths["bald"])], "done")
        elif "blink" in req.prompt:
            yield _upd([str(paths["lids"])], "done")
        else:
            yield _upd([str(paths["mouth_open"])], "done")

    _mock_partmap(monkeypatch, paths)
    monkeypatch.setattr(providers, "generate_ideogram46", _fake_ideogram)
    astore = podcast_avatars.PodcastAvatarStore(tmp_path / "store")
    draft = avatar_creator.generate_base_avatar(
        avatar_root=astore.root,
        user_prompt="friendly host",
        style="anime",
        base_model="ideogram46",
        services=object(),
        runtime=fake_rt,  # type: ignore[arg-type]
    )
    entry = avatar_creator.build_puppet_from_draft(
        avatar_store=astore,
        draft_id=draft["draft_id"],
        name="Mock AI Host",
        expression_preset="none",
        edit_model="ideogram46",
        services=object(),
        runtime=fake_rt,  # type: ignore[arg-type]
    )
    assert entry["id"].startswith("custom-mock-ai-host-")
    quality = astore.read_model_json(entry["id"])["quality"]
    assert list((astore.root / ".small" / entry["id"]).glob("*.webp"))
    assert len(quality["eye_mask_pixels"]) == 2
    assert not any("estimated" in warning for warning in quality["warnings"])
    assert calls[0][:4] == (False, False, 1024, 1536)  # base T2I
    assert all(c[0] is True and c[1] is True for c in calls[1:])  # bald/lids/mouths snapback=True
    assert list(fake_input_dir.glob("h3_av_*")) == []  # staged temp files cleaned up

    # Verify snapback=False disables Snapback on layer edits too
    calls.clear()
    avatar_creator.build_puppet_from_draft(
        avatar_store=astore,
        draft_id=draft["draft_id"],
        name="Mock AI Host NoSnap",
        expression_preset="none",
        edit_model="ideogram46",
        snapback=False,
        services=object(),
        runtime=fake_rt,  # type: ignore[arg-type]
    )
    assert len(calls) == 4 and all(c[0] is False for c in calls)


def test_full_podcast_page_avatar_creator_e2e(tmp_path: Path, monkeypatch):
    """End-to-end integration test through install_podcast_page, Runs, _public_run, and all avatar routes."""
    import time
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from h3_app.config import RuntimeConfig
    from h3_app.generation.results import GenerationUpdate
    from h3_app.jobs import JOBS
    from h3_app.virtual_hosts import creator as avatar_creator
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.podcast import page as podcast_page
    from h3_ui.virtual_hosts import routes as avatar_routes

    paths = _write_synthetic_partmap_and_base(tmp_path)
    ws_dir = tmp_path / "ws"
    ws_store = WorkspaceStore(tmp_path / "ws_store")
    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "input").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setenv("H3_CPU_ONLY", "0")
    monkeypatch.setattr(JOBS, "store", ws_store)
    monkeypatch.setattr(podcast_page, "is_cpu_only", lambda: False)
    monkeypatch.setattr(avatar_routes, "is_cpu_only", lambda: False)
    monkeypatch.setattr(avatar_creator.haru_serving, "evict_haru_server", lambda **_kw: None)

    from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL
    from h3_app.generation.ideogram46 import validate_ideogram46

    def _fake_ideogram(req, _services, runtime, *, progress=None):
        validate_ideogram46(req)  # Run REAL production validator on every Ideogram46Request!
        for ref_name in req.reference_images:
            assert not Path(ref_name).is_absolute()
            assert (runtime.input_dir / ref_name).is_file()
        if callable(progress):
            progress((6, 12), desc="Sampling")
        yield GenerationUpdate(None, "Running Ideogram 4.6 Dev…")
        if "segmentation map" in req.prompt:
            assert req.edit_size == "Match first image size"
            yield GenerationUpdate([str(paths["partmap"])], "done")
        elif "smooth and bare" in req.prompt:
            yield GenerationUpdate([str(paths["bald"])], "done")
        elif "blink" in req.prompt:
            yield GenerationUpdate([str(paths["lids"])], "done")
        elif "Edit ONLY two separate regions" in req.prompt:
            yield GenerationUpdate([str(paths["mouth_open"])], "done")
        elif "Edit ONLY the mouth" in req.prompt:
            yield GenerationUpdate([str(paths["mouth_open"])], "done")
        elif "Edit ONLY the eyebrows, eyelids, and mouth" in req.prompt:
            yield GenerationUpdate([str(paths["smile"])], "done")
        else:
            # Base portrait in I2I mode MUST use QWEN_EDIT_SIZE_MANUAL to respect target 1024x1536 aspect ratio!
            assert req.edit_size == QWEN_EDIT_SIZE_MANUAL
            yield GenerationUpdate([str(paths["base"])], "done")

    _mock_partmap(monkeypatch, paths)
    monkeypatch.setattr(providers, "generate_ideogram46", _fake_ideogram)

    rt = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=comfy_dir,
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "outputs",
    )
    svcs = podcast_page.PodcastPageServices(
        runtime=lambda: rt,
        free_gpu=lambda: None,
        generation_services=lambda: SimpleNamespace(),
    )
    app = FastAPI()
    install_owner_cookie(app, ws_store)
    podcast_page.install_podcast_page(app, services=svcs)
    client = TestClient(app)

    # Create project
    r_proj = client.post("/podcast/api/projects", json={"title": "E2E Avatar Test"})
    assert r_proj.status_code == 200
    pid = r_proj.json()["project"]["project_id"]

    # Check creator config
    r_cfg = client.get("/podcast/api/avatars/create/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["available"] is True
    assert "#00B140" in r_cfg.json()["base_system_prompt"]

    def _poll_run(run_id: str) -> dict:
        for _ in range(80):
            r = client.get(f"/podcast/api/runs/{run_id}")
            assert r.status_code == 200
            run_data = r.json()["run"]
            if not run_data["active"]:
                return run_data
            time.sleep(0.05)
        raise AssertionError(f"Run {run_id} did not finish in time")

    # Step 1: Generate base portrait (I2I with reference image upload, explicit ideogram46)
    r_base = client.post(
        "/podcast/api/avatars/create/base",
        data={"prompt": "friendly tech host", "style": "anime", "base_model": "ideogram46", "project_id": pid},
        files={"reference_image": ("ref.png", paths["base"].read_bytes(), "image/png")},
    )
    assert r_base.status_code == 200
    base_done = _poll_run(r_base.json()["run"]["id"])
    assert base_done["error"] is None, f"Base run failed: {base_done}"
    assert "result" in base_done and base_done["result"]["draft"]["draft_id"]
    draft_id = base_done["result"]["draft"]["draft_id"]
    preview_url = base_done["result"]["preview_url"]

    # Verify draft preview image loads cleanly AND has transparent background (green auto-keyed)
    r_prev = client.get(preview_url)
    assert r_prev.status_code == 200
    assert r_prev.content.startswith(b"\x89PNG")
    from PIL import Image
    prev_im = Image.open(io.BytesIO(r_prev.content))
    assert prev_im.mode == "RGBA"
    assert prev_im.getpixel((0, 0))[3] == 0  # corner green background keyed transparent!

    # Step 2: Auto-generate layers & pack .bcpuppet, bound to host_a
    r_build = client.post(
        "/podcast/api/avatars/create/build",
        json={
            "draft_id": draft_id,
            "name": "E2E Host",
            "expression_preset": "standard",
            "edit_model": "ideogram46",
            "project_id": pid,
            "role": "host_a",
        },
    )
    assert r_build.status_code == 200
    build_done = _poll_run(r_build.json()["run"]["id"])
    assert build_done["error"] is None, f"Build run failed: {build_done}"
    res = build_done["result"]
    aid = res["avatar"]["id"]
    assert res["project"]["speakers"]["host_a"]["avatar"]["avatar_id"] == aid
    assert any(a["id"] == aid for a in res["avatars"])

    # Verify thumbnail, model.json, and texture serving
    r_thumb = client.get(f"/podcast/api/avatars/{aid}/thumb")
    assert r_thumb.status_code == 200 and r_thumb.content[:4] == b"RIFF"

    r_model = client.get(f"/podcast/api/avatars/{aid}/model.json")
    assert r_model.status_code == 200
    model = r_model.json()
    assert model["format"] == "baocut-puppet"
    expr_ids = {e["id"] for e in model["expressions"]}
    assert expr_ids == {"smile", "surprised", "shy", "angry", "sad"}

    r_tex = client.get(f"/podcast/api/avatars/{aid}/tex/textures/face.png")
    assert r_tex.status_code == 200 and r_tex.content.startswith(b"\x89PNG")

    # Ensure no leaked temp files in ComfyUI/input
    assert list((comfy_dir / "input").glob("h3_av_*")) == []


def test_avatar_creator_multi_base_models_with_real_validators(tmp_path: Path, monkeypatch):
    """Verify Qwen Image 2.1, FLUX 3, Fibo 2.0, MOSS-Image, and Ideogram 4.6 all pass real validators."""
    from types import SimpleNamespace
    from h3_app.generation.fibo2 import validate_fibo2
    from h3_app.generation.flux3 import validate_flux3
    from h3_app.generation.ideogram46 import validate_ideogram46
    from h3_app.generation.moss_image import validate_moss_image
    from h3_app.generation.results import GenerationUpdate
    from h3_app.virtual_hosts import creator as avatar_creator

    paths = _write_synthetic_partmap_and_base(tmp_path)
    fake_rt = SimpleNamespace(input_dir=tmp_path / "comfy_input")
    seen: list[tuple[str, str, bool]] = []

    def _mk_gen(tag: str, validator=None):
        def _fn(req, _services, _runtime, *, progress=None):
            if validator is not None:
                validator(req)
            if callable(progress):
                progress((1, 10), desc=f"{tag} sampling")
            seen.append((tag, getattr(req, "mode", ""), bool(getattr(req, "reference_images", ()))))
            yield GenerationUpdate([str(paths["base"])], "done")
        return _fn

    monkeypatch.setattr(providers, "generate_qwen_image21", _mk_gen("qwen_image21"))
    monkeypatch.setattr(providers, "generate_flux3", _mk_gen("flux3", validate_flux3))
    monkeypatch.setattr(providers, "generate_fibo2", _mk_gen("fibo2", validate_fibo2))
    monkeypatch.setattr(providers, "generate_moss_image", _mk_gen("moss_image", validate_moss_image))
    monkeypatch.setattr(providers, "generate_ideogram46", _mk_gen("ideogram46", validate_ideogram46))

    av_root = tmp_path / "avatars"
    # T2I across all 5 models
    for mid in ("qwen_image21", "flux3", "fibo2", "moss_image", "ideogram46"):
        draft = avatar_creator.generate_base_avatar(
            avatar_root=av_root, user_prompt="anime host", style="anime", base_model=mid, services=object(), runtime=fake_rt  # type: ignore[arg-type]
        )
        assert draft["base_model"] == mid

    # I2I across the 4 I2I-capable models
    for mid in ("qwen_image21", "flux3", "fibo2", "ideogram46"):
        draft = avatar_creator.generate_base_avatar(
            avatar_root=av_root, user_prompt="chibi host", style="chibi", base_model=mid, reference_image_path=paths["base"], services=object(), runtime=fake_rt  # type: ignore[arg-type]
        )
        assert draft["has_reference"] is True

    # MOSS-Image cleanly rejects I2I with H3Error
    with pytest.raises(H3Error, match="does not support reference images"):
        avatar_creator.generate_base_avatar(
            avatar_root=av_root, user_prompt="host", style="anime", base_model="moss_image", reference_image_path=paths["base"], services=object(), runtime=fake_rt  # type: ignore[arg-type]
        )
    assert ("qwen_image21", "Text to image", False) in seen
    assert ("qwen_image21", "Image edit", True) in seen


def test_avatar_creator_copy_prompt_and_import_base_routes(tmp_path: Path, monkeypatch):
    """Verify Copy Prompt, direct Upload Base Portrait (opaque + transparent RGBA), and Select from Media."""
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from h3_app.config import RuntimeConfig
    from h3_app.jobs import JOBS
    from h3_app.virtual_hosts import creator as avatar_creator
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.podcast import page as podcast_page

    ws_dir = tmp_path / "ws"
    ws_store = WorkspaceStore(tmp_path / "ws_store")
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setattr(JOBS, "store", ws_store)

    # Create a fake Media library with one raster PNG and one SVG (SVG must be filtered out)
    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    media_png = media_dir / "hero_portrait.png"
    media_svg = media_dir / "vector_logo.svg"
    Image.new("RGB", (512, 512), (0, 177, 64)).save(media_png, "PNG")
    media_svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")

    # Also build a transparent RGBA portrait to verify alpha preservation + #00B140 green composite
    rgba_im = Image.new("RGBA", (400, 600), (0, 0, 0, 0))
    for y in range(120, 560):
        for x in range(100, 300):
            rgba_im.putpixel((x, y), (245, 200, 175, 255))
    rgba_buf = io.BytesIO()
    rgba_im.save(rgba_buf, "PNG")

    class _FakeIndex:
        versions = {"Image": 7}

        def inventory(self, _mode: str, query: str = "", limit: int = 36):
            items = [media_png, media_svg]
            if query:
                items = [p for p in items if query.lower() in p.name.lower()]
            return items[:limit]

    class _FakeLibrary:
        index = _FakeIndex()

        def refresh_page(self, _mode: str, _limit: int, *, paths=()):
            return SimpleNamespace(
                paths=list(paths),
                items=[(p, p.name) for p in paths],
            )

        def validate_path(self, source: str, _mode: str):
            if Path(source).resolve() not in {media_png.resolve(), media_svg.resolve()}:
                raise ValueError("outside media library")

    rt = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=tmp_path / "ComfyUI",
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "out",
    )
    app = FastAPI()
    install_owner_cookie(app, ws_store)
    podcast_page.install_podcast_page(
        app,
        services=podcast_page.PodcastPageServices(
            runtime=lambda: rt,
            free_gpu=lambda: None,
            library=lambda: _FakeLibrary(),
        ),
    )
    client = TestClient(app)

    # 1. Config advertises has_library=True
    cfg = client.get("/podcast/api/avatars/create/config").json()
    assert cfg["has_library"] is True

    # 2. Copy Prompt endpoint returns exact assembled T2I and I2I prompts
    p_t2i = client.post(
        "/podcast/api/avatars/create/prompt",
        json={"prompt": "glasses, green hoodie", "style": "chibi", "has_reference": False},
    )
    assert p_t2i.status_code == 200
    assert "chibi" in p_t2i.json()["prompt"].lower()
    default_prompt = client.post("/podcast/api/avatars/create/prompt", json={"prompt": "glasses, green hoodie"})
    assert default_prompt.json()["prompt"] == p_t2i.json()["prompt"]
    assert "glasses, green hoodie" in p_t2i.json()["prompt"]
    assert "#00B140" in p_t2i.json()["prompt"]

    p_i2i = client.post(
        "/podcast/api/avatars/create/prompt",
        json={"prompt": "", "style": "anime", "has_reference": True},
    )
    assert p_i2i.status_code == 200
    assert "NOT a photograph" in p_i2i.json()["prompt"]

    p_custom = client.post(
        "/podcast/api/avatars/create/prompt",
        json={
            "prompt": "red scarf",
            "style": "custom",
            "custom_style": "1990s cel-shaded OVA anime with warm ink",
            "custom_aspect": "1:1",
            "has_reference": True,
        },
    )
    assert p_custom.status_code == 200
    assert "1990s cel-shaded OVA anime with warm ink" in p_custom.json()["prompt"]
    assert "Vertical 2:3" in p_custom.json()["prompt"]

    # 3. Upload transparent RGBA PNG -> base_preview.png keeps transparency, base.png has #00B140 green
    up = client.post(
        "/podcast/api/avatars/create/import-base",
        data={"style": "anime"},
        files={"file": ("transparent_host.png", rgba_buf.getvalue(), "image/png")},
    )
    assert up.status_code == 200, up.text
    up_data = up.json()
    assert up_data["draft"]["base_model"] == "upload"
    assert up_data["draft"]["width"] == 1024 and up_data["draft"]["height"] == 1536
    prev = client.get(up_data["preview_url"])
    assert prev.status_code == 200
    prev_im = Image.open(io.BytesIO(prev.content)).convert("RGBA")
    assert prev_im.getpixel((4, 4))[3] == 0  # transparent corner preserved
    ddir = avatar_creator._draft_dir(ws_dir / "virtual_hosts", up_data["draft"]["draft_id"])
    base_im = Image.open(ddir / "base.png").convert("RGB")
    assert base_im.getpixel((4, 4)) == (0, 177, 64)  # composited on #00B140 for Ideogram Snapback

    # 4. Media library lists raster PNG only (filters out SVG) and imports cleanly
    mlist = client.get("/podcast/api/avatars/media?query=hero")
    assert mlist.status_code == 200
    items = mlist.json()["items"]
    assert len(items) == 1 and items[0]["path"] == str(media_png)

    med = client.post(
        "/podcast/api/avatars/create/import-base",
        data={"style": "flat", "media_path": str(media_png)},
    )
    assert med.status_code == 200, med.text
    med_data = med.json()
    assert med_data["draft"]["base_model"] == "media"
    assert med_data["draft"]["width"] == 1024 and med_data["draft"]["height"] == 1536
    assert client.get(med_data["preview_url"]).status_code == 200


def test_virtual_host_shared_avatar_page_and_workshop_sync(tmp_path: Path, monkeypatch):
    """Verify legacy migration, /avatar/ Virtual Hosts routes, and cross-server Persistent Workshop sync."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from h3_app.config import RuntimeConfig
    from h3_app.jobs import JOBS
    from h3_app.project_transfer import (
        delete_local_project,
        export_project_archive,
        import_project_archive,
        list_local_projects,
        rename_local_project,
    )
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.avatar import AvatarPageServices, install_avatar_page

    # 1. Server A: test legacy migration from podcast_projects/_avatars -> virtual_hosts
    ws_a = tmp_path / "ws_a"
    ws_store_a = WorkspaceStore(tmp_path / "ws_store_a")
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_a))
    monkeypatch.setattr(JOBS, "store", ws_store_a)

    legacy_store = podcast_avatars.PodcastAvatarStore(ws_a / "podcast_projects" / "_avatars")
    raw_bcp = _make_sample_bcpuppet("Legacy Host")
    legacy_entry = legacy_store.import_custom_bcpuppet("legacy.bcpuppet", raw_bcp, display_name="Legacy Host")

    rt_a = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=tmp_path / "ComfyUI",
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "out_a",
    )
    shared_a = podcast_avatars.VirtualHostStore.for_runtime(rt_a)
    assert shared_a.get_custom_avatar(legacy_entry["id"]) is not None

    # 2. Mount /avatar/ page and test Virtual Host routes (list, upload, rename, prompt, puppet.js, create/base + vh-runs)
    import time
    from types import SimpleNamespace
    from h3_app.generation.results import GenerationUpdate
    from h3_app.virtual_hosts import creator as avatar_creator
    from h3_ui.virtual_hosts import routes as avatar_routes

    paths = _write_synthetic_partmap_and_base(tmp_path)
    (tmp_path / "ComfyUI" / "input").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(avatar_routes, "is_cpu_only", lambda: False)
    monkeypatch.setattr(avatar_creator.haru_serving, "evict_haru_server", lambda **_kw: None)
    monkeypatch.setattr(
        providers,
        "generate_qwen_image21",
        lambda _req, _svcs, _rt, *, progress=None: iter([GenerationUpdate([str(paths["base"])], "done")]),
    )

    app = FastAPI()
    install_owner_cookie(app, ws_store_a)
    install_avatar_page(
        app,
        services=AvatarPageServices(
            runtime=lambda: rt_a,
            free_gpu=lambda: None,
            generation_services=lambda: SimpleNamespace(),
            gpu=True,
        ),
    )
    client = TestClient(app)
    assert client.get("/avatar/puppet.js").status_code == 200
    from PIL import Image

    config = client.get("/avatar/api/avatars/create/config").json()
    assert [aspect["id"] for aspect in config["aspects"]] == ["2:3"]
    assert [style["label"] for style in config["styles"]] == [
        "Soft Anime", "Chibi · Q-Version", "Editorial Ink", "Studio 3D", "Custom Style",
    ]
    for style in config["styles"]:
        if style["id"] == "custom":
            continue
        sample = client.get(f"/avatar/style-{style['id']}.webp")
        assert sample.headers["content-type"] == "image/webp"
        with Image.open(io.BytesIO(sample.content)) as preview:
            assert preview.size == (160, 240)
            assert preview.mode == "RGBA"
    r_list = client.get("/avatar/api/avatars")
    assert r_list.status_code == 200
    assert any(a["id"] == legacy_entry["id"] for a in r_list.json()["avatars"])

    monkeypatch.setattr(podcast_avatars, "urlopen", lambda req, timeout: io.BytesIO(raw_bcp))
    assert 'id="btn-vh-compact"' in client.get("/avatar/").text
    compact = client.post("/avatar/api/avatars/compact")
    assert compact.status_code == 200, compact.text
    compact_id = compact.json()["run"]["id"]
    for _ in range(100):
        batch = client.get(f"/avatar/api/vh-runs/{compact_id}").json()["run"]
        if not batch["active"]:
            break
        time.sleep(0.05)
    assert batch["result"] == {"total": 20, "ready": 20, "generated": 80, "reused": 0, "failures": []}

    r_ren = client.patch(f"/avatar/api/avatars/{legacy_entry['id']}", json={"name": "Migrated Host"})
    assert r_ren.status_code == 200
    assert r_ren.json()["avatar"]["name"] == "Migrated Host"

    # Real POST /avatar/api/avatars/create/base + poll /avatar/api/vh-runs/{run_id}
    r_base = client.post(
        "/avatar/api/avatars/create/base",
        data={"prompt": "friendly anime host", "style": "anime", "base_model": "qwen_image21"},
    )
    assert r_base.status_code == 200, r_base.text
    run_id = r_base.json()["run"]["id"]
    done_run = None
    for _ in range(100):
        poll = client.get(f"/avatar/api/vh-runs/{run_id}")
        assert poll.status_code == 200, poll.text
        done_run = poll.json()["run"]
        if not done_run["active"]:
            break
        time.sleep(0.05)
    assert done_run and not done_run["active"] and not done_run.get("error"), done_run
    assert done_run["result"]["draft"]["draft_id"].startswith("avd_")
    assert client.get(done_run["result"]["preview_url"]).status_code == 200

    # 3. Persistent Workshop Sync: list -> export from Server A -> import into Server B
    local_a = list_local_projects(None, rt_a)
    vh_items = [it for it in local_a if it["kind"] == "virtual_host"]
    assert len(vh_items) == 1
    assert vh_items[0]["id"] == legacy_entry["id"]
    assert vh_items[0]["name"] == "Migrated Host"

    archive_zip = tmp_path / "vh_transfer.zip"
    export_project_archive("virtual_host", legacy_entry["id"], archive_zip, store=None, runtime=rt_a)
    assert archive_zip.is_file()

    # Switch to Server B workspace
    ws_b = tmp_path / "ws_b"
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_b))
    rt_b = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=tmp_path / "ComfyUI",
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "out_b",
    )
    imp = import_project_archive(archive_zip, store=None, runtime=rt_b, conflict="rename")
    assert imp["kind"] == "virtual_host"
    assert imp["status"] == "imported"
    assert imp["target_name"] == "Migrated Host"

    # Verify skip, overwrite, rename conflict modes + System rename/delete on Server B
    imp_skip = import_project_archive(archive_zip, store=None, runtime=rt_b, conflict="skip")
    assert imp_skip["status"] == "skipped"
    imp_ov = import_project_archive(archive_zip, store=None, runtime=rt_b, conflict="overwrite")
    assert imp_ov["status"] == "overwritten"
    imp_ren = import_project_archive(archive_zip, store=None, runtime=rt_b, conflict="rename")
    assert imp_ren["status"] == "renamed"
    assert imp_ren["target_id"] != imp["target_id"]

    renamed = rename_local_project("virtual_host", imp["target_id"], "Workshop Host B", store=None, runtime=rt_b)
    assert renamed["name"] == "Workshop Host B"
    deleted = delete_local_project("virtual_host", imp["target_id"], store=None, runtime=rt_b)
    assert deleted["id"] == imp["target_id"]


def test_chroma_key_removes_dark_green_glow_and_mouth_diff_union_and_hat_grouping(tmp_path: Path):
    """Verify dark-green outer halo is keyed cleanly, mouth box expands to fit wide visemes, and hats attach to head."""
    from PIL import Image
    from h3_app.virtual_hosts import creator as avatar_creator

    # 1. Synthetic red circle surrounded by a 14px dark-green ambient glow on #00B140 green screen,
    #    with a green eye safely inside the black outline.
    h, w = 256, 256
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (0, 177, 64)
    yy, xx = np.ogrid[:h, :w]
    dist_c = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    # Dark green glow ring (radius 64..78): dark green (8, 72, 18)
    rgb[(dist_c >= 64) & (dist_c < 78)] = (8, 72, 18)
    # Black outline (radius 60..64)
    rgb[(dist_c >= 60) & (dist_c < 64)] = (18, 18, 18)
    # Red hat interior (radius < 60)
    rgb[dist_c < 60] = (210, 30, 35)
    # Green eye inside the interior (must NOT be punched out!)
    rgb[(xx - 128) ** 2 + (yy - 128) ** 2 < 10 ** 2] = (30, 170, 75)

    out_rgb, alpha = avatar_creator._chroma_key_rgba(rgb)
    # Glow ring pixel (radius ~71) must be fully transparent!
    assert int(alpha[128, 128 + 71]) == 0
    # Red interior and interior green eye must remain solid opaque!
    assert int(alpha[128, 128 + 30]) == 255
    assert int(alpha[128, 128]) == 255

    # 2. Mouth diff-union expands beyond tiny closed mouth AND hat above neck_y attaches to front_hair
    paths = _write_synthetic_partmap_and_base(tmp_path)
    # Paint a wide mouth in mouth_wide that is wider than partmap's small mouth line
    wide_im = np.asarray(Image.open(paths["mouth_open"]).convert("RGB"), dtype=np.uint8).copy()
    wide_im[146:158, 92:164] = (75, 25, 35)  # 72px wide mouth inside face
    wide_path = tmp_path / "mouth_wide_big.png"
    Image.fromarray(wide_im, mode="RGB").save(wide_path)

    # Paint a hat in partmap as clothes (#808080) above the head
    pm_im = np.asarray(Image.open(paths["partmap"]).convert("RGB"), dtype=np.uint8).copy()
    base_im = np.asarray(Image.open(paths["base"]).convert("RGB"), dtype=np.uint8).copy()
    pm_im[18:48, 86:170] = (128, 128, 128)  # clothes color on top of head
    base_im[18:48, 86:170] = (220, 28, 32)  # red cap pixels
    hat_pm = tmp_path / "partmap_hat.png"
    hat_base = tmp_path / "base_hat.png"
    Image.fromarray(pm_im, mode="RGB").save(hat_pm)
    Image.fromarray(base_im, mode="RGB").save(hat_base)

    bcp, _thumb = avatar_creator.slice_and_pack_bcpuppet(
        name="Hat Host",
        style="chibi",
        base_path=hat_base,
        partmap_path=hat_pm,
        bald_path=paths["bald"],
        lids_path=paths["lids"],
        mouth_paths={"half": paths["mouth_open"], "open": paths["mouth_open"], "round": paths["mouth_open"], "wide": wide_path},
    )
    model = podcast_avatars.validate_bcpuppet_bytes(bcp)
    mouth_layer = next(layer for layer in model["layers"] if layer["id"] == "mouth")
    # Mouth box must enclose the 72px-wide mouth (x=92..164)
    assert mouth_layer["x"] <= 92 and (mouth_layer["x"] + mouth_layer["w"]) >= 164
    # Front hair layer must enclose the top of the red cap (y=18)
    fh_layer = next(layer for layer in model["layers"] if layer["id"] == "front_hair")
    assert fh_layer["y"] <= 20


def test_rest_pose_matches_base_portrait_even_with_bald_temple_artifacts(tmp_path: Path):
    """Invariant #1 (BaoCut rest-diff): at neutral rest, compositing all layers reproduces base.png cleanly."""
    from PIL import Image
    from h3_app.virtual_hosts import creator as avatar_creator

    paths = _write_synthetic_partmap_and_base(tmp_path)
    # Inject ugly black temple stripes into bald.png — they must NEVER bleed onto the head at rest!
    bald_im = np.asarray(Image.open(paths["bald"]).convert("RGB"), dtype=np.uint8).copy()
    bald_im[70:115, 70:186] = (10, 10, 10)
    bad_bald = tmp_path / "bald_striped.png"
    Image.fromarray(bald_im, mode="RGB").save(bad_bald)

    bcp, _thumb = avatar_creator.slice_and_pack_bcpuppet(
        name="Rest Fidelity Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=bad_bald,
        lids_path=paths["lids"],
        mouth_paths={k: paths["mouth_open"] for k in ("half", "open", "round", "wide")},
    )
    model = podcast_avatars.validate_bcpuppet_bytes(bcp)
    cw, ch = model["canvas"]
    comp = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    with zipfile.ZipFile(io.BytesIO(bcp), "r") as zf:
        for layer in model["layers"]:
            role = layer.get("role") or ""
            if role in ("lid_L", "lid_R", "expr", "expr_eye_L", "expr_eye_R"):
                continue
            tex = Image.open(io.BytesIO(zf.read(layer["texture"]))).convert("RGBA")
            comp.alpha_composite(tex, (int(layer["x"]), int(layer["y"])))

    base_rgb, base_a = avatar_creator._chroma_key_rgba(np.asarray(Image.open(paths["base"]).convert("RGB"), dtype=np.uint8))
    comp_arr = np.asarray(comp, dtype=np.uint8)
    # Check interior face/forehead pixels (away from 2px outer silhouette anti-aliasing)
    core_fg = base_a > 240
    diff = np.mean(np.abs(comp_arr[:, :, :3].astype(np.float32) - base_rgb.astype(np.float32)), axis=2)
    bad_ratio = float(np.mean(diff[core_fg] > 18.0))
    assert bad_ratio < 0.02, f"Rest pose diverged from base.png on {bad_ratio:.2%} of foreground pixels"

    # Also verify wide expr_smile mouth corners are blanked in expr_smile_talk.png
    smile_im = np.asarray(Image.open(paths["base"]).convert("RGB"), dtype=np.uint8).copy()
    smile_im[147:155, 88:168] = (90, 30, 35)  # wider upturned smile extending beyond neutral mouth
    wide_smile_p = tmp_path / "expr_wide_smile.png"
    Image.fromarray(smile_im, mode="RGB").save(wide_smile_p)
    bcp2, _ = avatar_creator.slice_and_pack_bcpuppet(
        name="Smile Talk Test",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["lids"],
        mouth_paths={k: paths["mouth_open"] for k in ("half", "open", "round", "wide")},
        expression_paths={"smile": wide_smile_p},
    )
    m2 = podcast_avatars.validate_bcpuppet_bytes(bcp2)
    ex_layer = next(layer for layer in m2["layers"] if layer["id"] == "expr_smile")
    with zipfile.ZipFile(io.BytesIO(bcp2), "r") as zf2:
        talk_im = np.asarray(Image.open(io.BytesIO(zf2.read(ex_layer["talk"]))).convert("RGBA"))
    # Wide smile corner at x=90, y=150 must be blanked (alpha == 0) in expr_smile_talk.png!
    lx, ly = 90 - ex_layer["x"], 150 - ex_layer["y"]
    if 0 <= lx < talk_im.shape[1] and 0 <= ly < talk_im.shape[0]:
        assert int(talk_im[ly, lx, 3]) == 0


def test_avatar_layer_regeneration_and_workshop_sync_sources(tmp_path: Path, monkeypatch):
    """Keep local edits private, export playable hosts and clean up only after review."""
    from types import SimpleNamespace
    import time
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from h3_app.config import RuntimeConfig
    from h3_app.generation.results import GenerationUpdate
    from h3_app.jobs import JOBS
    from h3_app.virtual_hosts import creator as avatar_creator
    from h3_app.project_transfer import export_project_archive, import_project_archive
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.avatar import AvatarPageServices, install_avatar_page
    from h3_ui.virtual_hosts import routes as avatar_routes

    paths = _write_synthetic_partmap_and_base(tmp_path)
    ws_dir = tmp_path / "ws_src"
    ws_store = WorkspaceStore(tmp_path / "ws_store_src")
    comfy_dir = tmp_path / "comfy"
    (comfy_dir / "input").mkdir(parents=True)
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setattr(JOBS, "store", ws_store)
    monkeypatch.setattr(avatar_routes, "is_cpu_only", lambda: False)
    monkeypatch.setattr(avatar_creator.haru_serving, "evict_haru_server", lambda **_kw: None)

    recorded_prompts: list[str] = []

    def _fake_ideogram(req, _services, runtime, *, progress=None):
        recorded_prompts.append(req.prompt)
        yield GenerationUpdate(None, "Running Ideogram 4.6 Dev…")
        if "segmentation map" in req.prompt:
            yield GenerationUpdate([str(paths["partmap"])], "done")
        elif "smooth and bare" in req.prompt:
            yield GenerationUpdate([str(paths["bald"])], "done")
        elif "blink" in req.prompt:
            yield GenerationUpdate([str(paths["lids"])], "done")
        elif "Edit ONLY two separate regions" in req.prompt:
            yield GenerationUpdate([str(paths["mouth_open"])], "done")
        elif "Edit ONLY the mouth" in req.prompt:
            yield GenerationUpdate([str(paths["mouth_open"])], "done")
        elif "Edit ONLY the eyebrows, eyelids, and mouth" in req.prompt:
            yield GenerationUpdate([str(paths["smile"])], "done")
        else:
            yield GenerationUpdate([str(paths["base"])], "done")

    _mock_partmap(monkeypatch, paths)
    monkeypatch.setattr(providers, "generate_ideogram46", _fake_ideogram)

    rt = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=comfy_dir,
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "outputs",
    )
    app = FastAPI()
    install_owner_cookie(app, ws_store)
    install_avatar_page(
        app,
        services=AvatarPageServices(
            runtime=lambda: rt,
            free_gpu=lambda: None,
            generation_services=lambda: SimpleNamespace(),
            library=lambda: None,
        ),
    )

    client = TestClient(app)

    def _poll_vh_run(run_id: str) -> dict:
        for _ in range(80):
            r = client.get(f"/avatar/api/vh-runs/{run_id}").json()["run"]
            if not r["active"]:
                assert not r.get("error"), f"VH run failed: {r.get('error')}"
                return r["result"]
            time.sleep(0.05)
        raise AssertionError("VH run timed out")

    # 1. Import base portrait + build custom avatar (fast preset: no expressions yet)
    imp = client.post(
        "/avatar/api/avatars/create/import-base",
        data={"style": "anime"},
        files={"file": ("base.png", paths["base"].read_bytes(), "image/png")},
    )
    assert imp.status_code == 200
    draft_id = imp.json()["draft"]["draft_id"]

    started = client.post(
        "/avatar/api/avatars/create/build",
        json={"draft_id": draft_id, "name": "Regen Host", "expression_preset": "none", "edit_model": "ideogram46"},
    )
    assert started.status_code == 200
    built = _poll_vh_run(started.json()["run"]["id"])
    aid = built["avatar"]["id"]
    assert built["avatar"]["has_sources"] is True

    # A legacy host upgrades in place without any additional provider calls.
    library = podcast_avatars.VirtualHostStore.for_runtime(rt)
    meta_path = library.sources_dir(aid) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta.pop("rig_version") == podcast_avatars.HOST_RIG_VERSION
    # Recreate the standalone files of a saved Classic host for the legacy edit workflow.
    meta["pipeline"] = "classic"
    for key in ("lids", "mouth_open", "mouth_half"):
        (library.sources_dir(aid) / f"{key}.png").write_bytes(paths["lids" if key == "lids" else "mouth_open"].read_bytes())
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    avatars = client.get("/avatar/api/avatars").json()["avatars"]
    assert next(a for a in avatars if a["id"] == aid)["can_upgrade"]
    recorded_prompts.clear()
    upgrade_url = f"/avatar/api/avatars/{aid}/layers/rebundle?upgrade=true"
    wide = library.sources_dir(aid) / "mouth_wide.png"
    saved = wide.rename(tmp_path / "saved_wide.png")
    original = library.resolve_package_path(aid).read_bytes()
    assert client.post(upgrade_url).status_code == 400
    assert library.resolve_package_path(aid).read_bytes() == original
    saved.rename(wide)
    upgraded = client.post(upgrade_url)
    assert upgraded.status_code == 200, upgraded.text
    assert upgraded.json()["avatar"]["id"] == aid
    assert not next(a for a in upgraded.json()["avatars"] if a["id"] == aid)["can_upgrade"]
    assert not recorded_prompts

    # 2. List editable layers + bundled sliced cuts
    layers_resp = client.get(f"/avatar/api/avatars/{aid}/layers")
    assert layers_resp.status_code == 200
    layers_payload = layers_resp.json()
    assert layers_payload["has_sources"] is True
    assert layers_payload["dirty"] is False
    assert len(layers_payload["cuts"]) >= 5
    assert all(c.get("image_url") and c.get("source_key") for c in layers_payload["cuts"])
    by_key = {item["key"]: item for item in layers_payload["layers"]}
    assert by_key["base"]["editable"] is False and by_key["base"]["exists"] is True and by_key["base"]["rev"]
    assert by_key["mouth_open"]["editable"] is True and by_key["mouth_open"]["exists"] is True and by_key["mouth_open"]["rev"]
    assert by_key["expr_shy"]["editable"] is True and by_key["expr_shy"]["exists"] is False and by_key["expr_shy"]["rev"] == ""
    assert all(c.get("rev") for c in layers_payload["cuts"])
    assert layers_payload["cuts"][0]["rev"] == library.package_revision(library.resolve_package_path(aid))

    img_resp = client.get(f"/avatar/api/avatars/{aid}/layers/mouth_open/image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert "no-cache" in img_resp.headers.get("cache-control", "")

    cached_img_resp = client.get(f"/avatar/api/avatars/{aid}/layers/mouth_open/image?v={by_key['mouth_open']['rev']}")
    assert cached_img_resp.status_code == 200
    assert "immutable" in cached_img_resp.headers.get("cache-control", "")

    first_cut = layers_payload["cuts"][0]
    cached_cut_resp = client.get(f"{first_cut['image_url']}?v={first_cut['rev']}")
    assert cached_cut_resp.status_code == 200
    assert "immutable" in cached_cut_resp.headers.get("cache-control", "")

    recorded_prompts.clear()
    override = client.post(f"/avatar/api/avatars/{aid}/layers/regenerate",
                           json={"layers": ["partmap"], "edit_model": "ideogram46"})
    _poll_vh_run(override.json()["run"]["id"])
    # Partmap always stays on Nano Banana 3 even when another edit_model is selected.
    assert recorded_prompts == []

    # 3. Regenerate ONLY mouth_open + generate expr_shy (deferred rebundle: does NOT repack .bcpuppet yet!)
    recorded_prompts.clear()
    regen_start = client.post(
        f"/avatar/api/avatars/{aid}/layers/regenerate",
        json={"layers": ["mouth_open", "expr_shy"], "edit_model": "ideogram46", "custom_note": "keep mouth neat and centered"},
    )
    assert regen_start.status_code == 200
    regen_res = _poll_vh_run(regen_start.json()["run"]["id"])
    assert regen_res["avatar"]["id"] == aid  # ID preserved in-place!
    assert regen_res["rebundled"] is False
    assert client.post(upgrade_url).status_code == 400
    assert regen_res["layers"]["dirty"] is True
    assert len(recorded_prompts) == 2
    assert all("keep mouth neat and centered" in p for p in recorded_prompts)
    assert any(item["key"] == "expr_shy" and item["exists"] for item in regen_res["layers"]["layers"])

    # Before clicking Rebundle, model.json still has the old bundle (no expr_shy yet)
    model_before_rebundle = client.get(f"/avatar/api/avatars/{aid}/model.json").json()
    assert "expr_shy" not in {layer["id"] for layer in model_before_rebundle["layers"]}

    # 3b. Click Rebundle .bcpuppet (fast pure-Python, clears dirty, updates model.json & cuts)
    rebundle_resp = client.post(f"/avatar/api/avatars/{aid}/layers/rebundle", json={})
    assert rebundle_resp.status_code == 200
    rebundle_data = rebundle_resp.json()
    assert rebundle_data["avatar"]["id"] == aid
    assert rebundle_data["layers"]["dirty"] is False
    assert any(c["id"] == "expr_shy" for c in rebundle_data["layers"]["cuts"])

    model_after = client.get(f"/avatar/api/avatars/{aid}/model.json").json()
    assert model_after["quality"]["mouth_change_pixels"]["open"] > 0
    layer_ids = {layer["id"] for layer in model_after["layers"]}
    assert "expr_shy" in layer_ids

    # 4. Export a playable host even before the user cleans up local sources.
    archive_path = tmp_path / "vh_sync.zip"
    export_project_archive("virtual_host", aid, archive_path, store=None, runtime=rt)
    with zipfile.ZipFile(archive_path) as archive:
        assert not any("sources/" in name for name in archive.namelist())
    assert library.has_editable_sources(aid)
    original = library.resolve_package_path(aid).read_bytes()
    cleanup = client.delete(f"/avatar/api/avatars/{aid}/sources")
    assert cleanup.status_code == 200, cleanup.text
    assert cleanup.json()["removed_draft_id"] == draft_id
    assert not (library.root / "_drafts" / draft_id).exists()
    assert not library.sources_dir(aid).exists()
    assert library.resolve_package_path(aid).read_bytes() == original
    assert library.resolve_thumbnail_path(aid)[0].is_file()
    cuts = client.get(f"/avatar/api/avatars/{aid}/layers").json()
    assert cuts["cuts"] and not cuts["has_sources"]
    assert client.delete(f"/avatar/api/avatars/{aid}/sources").status_code == 200

    ws_dst = tmp_path / "ws_dst"
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_dst))
    import_project_archive(archive_path, store=None, runtime=rt, conflict="overwrite")
    dst_store = podcast_avatars.VirtualHostStore.for_runtime(rt)
    assert not dst_store.has_editable_sources(aid)
    assert dst_store.resolve_package_path(aid).read_bytes() == original

    # 5. A transferred host remains deletable without editable sources.
    assert dst_store.delete_custom_avatar(aid) is True
    assert not dst_store.sources_dir(aid).exists()


def test_host_staging_resolves_for_comfy_but_never_enters_media(tmp_path):
    from h3_app.config import RuntimeConfig
    from h3_app.gallery_store import gallery_image_paths, managed_image_path
    from h3_app.generation.image_jobs import route_image_staging
    from h3_app.media_catalog import MediaCatalog
    from h3_app.outputs import OutputContext, resolve_image_outputs
    from h3_app.provenance import write_snapshot

    runtime = RuntimeConfig(tmp_path, "http://localhost", tmp_path / "comfy", tmp_path / "models", tmp_path / "outputs")
    runtime.output_dir.mkdir(parents=True)
    ordinary = runtime.output_dir / "portrait.png"
    ordinary.write_bytes(b"original")
    prefix = "h3/image_staging/ideogram46_test"
    graph = {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix}}}
    route_image_staging(graph, runtime)
    assert graph["1"]["inputs"]["filename_prefix"] == prefix
    with pytest.raises(H3Error, match="interrupted"):
        with providers.private_image_runtime(runtime) as private:
            route_image_staging(graph, private)
            target = runtime.output_dir / (graph["1"]["inputs"]["filename_prefix"] + "_00001.png")
            assert target.parent == private.output_dir
            target.write_bytes(b"private")
            write_snapshot(target, {"family": "Ideogram"})
            ref = {"filename": target.name, "subfolder": target.parent.relative_to(runtime.output_dir).as_posix()}
            assert resolve_image_outputs({"outputs": [ref]}, 0, 1, context=OutputContext(runtime)) == [target]
            assert MediaCatalog(None, lambda: runtime).prepare(target, {}) is None
            assert gallery_image_paths(runtime=runtime) == [ordinary]
            with pytest.raises(H3Error, match="managed"):
                managed_image_path(target, runtime=runtime)
            raise H3Error("interrupted")
    assert not target.parent.exists()
    assert ordinary.read_bytes() == b"original"


def test_cloud_models_gpt_image_nano_banana_and_mai_image_work_on_cpu(tmp_path: Path, monkeypatch):
    """GPT Image, Nano Banana, and MAI-Image work for both base generation and layer editing even in CPU-only mode."""
    import time
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from h3_app.config import RuntimeConfig
    from h3_app.generation.results import GenerationUpdate
    from h3_app.jobs import JOBS
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.avatar import AvatarPageServices, install_avatar_page
    from h3_ui.virtual_hosts import routes as avatar_routes

    paths = _write_synthetic_partmap_and_base(tmp_path)
    ws_dir = tmp_path / "ws_cloud"
    ws_store = WorkspaceStore(tmp_path / "ws_store_cloud")
    rt = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=tmp_path / "comfy",
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "outputs",
    )
    rt.output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setattr(JOBS, "store", ws_store)
    # Simulate CPU-only Workshop (no local GPU!)
    monkeypatch.setattr(avatar_routes, "is_cpu_only", lambda: True)

    calls: list[tuple[str, tuple[int, int] | str, int]] = []

    def _fake_gpt(req, _rt):
        calls.append(("gpt_image", (req.width, req.height), len(req.reference_images)))
        # Return a 1088x1920 image so we also exercise the exact pad+crop path on edits
        assert ".virtual-hosts" in _rt.output_dir.parts
        out = _rt.output_dir / f"gpt_out_{len(calls)}.png"
        im = Image.new("RGB", (req.width, req.height), (0, 177, 64))
        with Image.open(paths["mouth_open"]) as src:
            im.paste(src.convert("RGB"), ((req.width - src.width) // 2, req.height - src.height))
        im.save(out, "PNG")
        yield GenerationUpdate([str(out)], "done")

    def _fake_hosted(engine, model, resolution, batch_count, prompt, references, _rt, **kw):
        assert ".virtual-hosts" in _rt.output_dir.parts
        calls.append((engine, kw.get("aspect_ratio", ""), len(references)))
        if "segmentation map" in prompt:
            out = paths["partmap"]
        elif "smooth and bare" in prompt:
            out = paths["bald"]
        elif "blink" in prompt:
            out = paths["lids"]
        elif "Edit ONLY the mouth" in prompt:
            out = paths["mouth_open"]
        elif "Edit ONLY the eyebrows, eyelids, and mouth" in prompt:
            out = paths["smile"]
        else:
            out = paths["base"]
        private = _rt.output_dir / "hosted.png"
        private.write_bytes(out.read_bytes())
        yield GenerationUpdate([str(private)], "done")

    monkeypatch.setattr(providers, "generate_gpt_image", _fake_gpt)
    monkeypatch.setattr(providers, "generate_hosted_image", _fake_hosted)

    app = FastAPI()
    install_owner_cookie(app, ws_store)
    install_avatar_page(
        app,
        services=AvatarPageServices(
            runtime=lambda: rt,
            free_gpu=lambda: None,
            generation_services=lambda: None,
            library=lambda: None,
        ),
    )
    client = TestClient(app)

    cfg = client.get("/avatar/api/avatars/create/config").json()
    base_ids = {m["id"] for m in cfg["base_models"]}
    edit_ids = {m["id"] for m in cfg["edit_models"]}
    assert {"gpt_image", "nano_banana", "mai_image"}.issubset(base_ids)
    assert {"ideogram46", "gpt_image", "nano_banana", "mai_image"}.issubset(edit_ids)

    def _poll(run_id: str) -> dict:
        for _ in range(80):
            r = client.get(f"/avatar/api/vh-runs/{run_id}").json()["run"]
            if not r["active"]:
                assert not r.get("error"), f"Run failed: {r.get('error')}"
                return r["result"]
            time.sleep(0.05)
        raise AssertionError("Run timed out")

    # 1. Local GPU model rejected cleanly in CPU-only mode
    bad = client.post("/avatar/api/avatars/create/base", data={"prompt": "test", "base_model": "qwen_image21"})
    assert bad.status_code == 400

    # 2. All 3 cloud models succeed for base generation on CPU
    last_draft_id = ""
    for mid in ("gpt_image", "nano_banana", "mai_image"):
        resp = client.post("/avatar/api/avatars/create/base", data={"prompt": "friendly mascot host", "style": "anime", "base_model": mid})
        assert resp.status_code == 200, resp.text
        res = _poll(resp.json()["run"]["id"])
        last_draft_id = res["draft"]["draft_id"]
        assert last_draft_id.startswith("avd_")

    # 3. Build layers with Nano Banana on CPU
    build_r = client.post(
        "/avatar/api/avatars/create/build",
        json={"draft_id": last_draft_id, "name": "Cloud Host", "expression_preset": "none", "edit_model": "nano_banana"},
    )
    assert build_r.status_code == 200, build_r.text
    built = _poll(build_r.json()["run"]["id"])
    aid = built["avatar"]["id"]

    # 4. Regenerate layers with GPT Image and MAI-Image on CPU
    for em in ("gpt_image", "mai_image"):
        reg_r = client.post(
            f"/avatar/api/avatars/{aid}/layers/regenerate",
            json={"layers": ["mouth_open"], "edit_model": em, "rebundle": False},
        )
        assert reg_r.status_code == 200, reg_r.text
        _poll(reg_r.json()["run"]["id"])

    # Verify GPT Image edit cropped back cleanly to base dimensions (1024x1536)
    store = podcast_avatars.VirtualHostStore.for_runtime(rt)
    with Image.open(store.sources_dir(aid) / "mouth_open.png") as mim:
        assert mim.size == (1024, 1536) or mim.size == (256, 384)
    assert any(c[0] == "gpt_image" and c[2] == 1 for c in calls)
    assert any(c[0] == "nano_banana" and c[2] == 1 for c in calls)
    assert any(c[0] == "mai_image" and c[2] == 1 for c in calls)
    assert not list(rt.output_dir.rglob("*.png"))


def test_draft_preview_resolution_and_legacy_imports(tmp_path):
    from h3_app.podcast import avatar_creator, avatars
    from h3_app.virtual_hosts import creator
    from h3_app.errors import H3Error

    assert avatars.VirtualHostStore is podcast_avatars.VirtualHostStore
    assert avatar_creator.generate_base_avatar is creator.generate_base_avatar
    with pytest.raises(H3Error):
        creator.draft_preview(tmp_path, "../invalid")
    assert creator.draft_preview(tmp_path, "draft") is None
    folder = tmp_path / "_drafts" / "draft"
    folder.mkdir(parents=True)
    (folder / "base.png").touch()
    assert creator.draft_preview(tmp_path, "draft") == folder / "base.png"
    (folder / "base_preview.png").touch()
    assert creator.draft_preview(tmp_path, "draft") == folder / "base_preview.png"


def test_host_pages_follow_runtime_override_and_resolve_token_lazily():
    from types import SimpleNamespace
    from h3_ui.avatar import AvatarPageServices
    from h3_ui.podcast import PodcastPageServices

    runtime = object()
    token = "first"
    deps = SimpleNamespace(runtime_config=lambda: runtime,
                           generation_services=lambda: SimpleNamespace(hf_token=lambda: token))
    app = SimpleNamespace(engine_deps=deps, interrupt=None)
    pages = [page.from_bootstrap(app) for page in (PodcastPageServices, AvatarPageServices)]
    for expected in ("first", "second"):
        runtime = object()
        token = expected
        for page in pages:
            assert page.runtime() is runtime
            assert page.hf_token() == expected


def test_partmap_matches_nearest_palette_including_ties():
    from h3_app.virtual_hosts import slicer

    rng = np.random.default_rng(17)
    rgb = rng.integers(256, size=(261, 97, 3), dtype=np.uint8)
    mask = rng.random(rgb.shape[:2]) > 0.3
    rgb[0, 0] = [64, 0, 0]  # equidistant from lashes and mouth
    mask[0, 0] = True
    palette = np.array([color for _, color in slicer._PART_PALETTE], dtype=np.float32)
    expected = np.sum((rgb[:, :, None, :] - palette) ** 2, axis=-1).argmin(axis=-1)
    parts = slicer._classify_partmap(rgb, mask)
    for index, (name, _) in enumerate(slicer._PART_PALETTE):
        np.testing.assert_array_equal(parts[name], mask & (expected == index))


@pytest.mark.parametrize("change", ["none", "seed", "base", "corrupt"])
def test_interrupted_build_only_reuses_matching_layers(tmp_path, monkeypatch, change):
    from PIL import Image
    from h3_app.virtual_hosts import creator

    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    draft = tmp_path / "_drafts" / "retry"
    draft.mkdir(parents=True)
    (draft / "draft.json").write_text("{}")
    partmap = _write_synthetic_partmap_and_base(tmp_path)["partmap"]
    base = draft / "base.png"
    Image.new("RGB", (16, 24), "red").save(base)
    calls = []

    def edit(**kwargs):
        calls.append(kwargs["prompt"])
        if len(calls) == 3:
            raise H3Error("provider unavailable")
        return partmap if "segmentation map" in kwargs["prompt"] else base

    monkeypatch.setattr(creator, "_run_layer_edit", edit)
    monkeypatch.setattr(creator, "slice_and_pack_bcpuppet", lambda **kw: (_make_sample_bcpuppet(), b"thumb"))
    options = dict(avatar_store=store, draft_id="retry", expression_preset="none",
                   edit_model="ideogram46", name="Test", services=None, runtime=None)
    with pytest.raises(H3Error, match="provider unavailable"):
        creator.build_puppet_from_draft(**options)
    assert not store.list_custom_avatars()
    if change == "seed":
        options["seed"] = 42
    elif change == "base":
        Image.new("RGB", (16, 24), "blue").save(base)
    elif change == "corrupt":
        (draft / "bald.png").write_bytes(b"broken")
    creator.build_puppet_from_draft(**options)
    reused = {"none": 2, "corrupt": 1}.get(change, 0)
    assert len(calls) == 3 + creator.pipeline_step_count("compact", "none") - reused
    assert not (draft / "pending.json").exists()


@pytest.mark.parametrize("failure", ["provider", "invalid", "publish"])
def test_failed_layer_batch_preserves_sources(tmp_path, monkeypatch, failure):
    from PIL import Image
    from h3_app.virtual_hosts import creator

    store = podcast_avatars.PodcastAvatarStore(tmp_path)
    aid = store.import_custom_bcpuppet("test.bcpuppet", _make_sample_bcpuppet())["id"]
    sources = store.sources_dir(aid)
    sources.mkdir()
    Image.new("RGB", (16, 24), "red").save(sources / "base.png")
    (sources / "bald.png").write_bytes(b"old")
    (sources / "meta.json").write_text('{"dirty": false}')
    original = {p.name: p.read_bytes() for p in sources.iterdir()}
    calls = []

    def edit(**kwargs):
        calls.append(kwargs["prompt"])
        if len(calls) == 2:
            if failure == "provider":
                raise H3Error("offline")
            if failure == "invalid":
                return sources / "bald.png"
        return sources / "base.png"

    replace = Path.replace

    def fail_publish(path, target):
        if target == sources / "meta.json":
            raise PermissionError("busy")
        return replace(path, target)

    monkeypatch.setattr(creator, "_run_layer_edit", edit)
    monkeypatch.setattr(Path, "replace", fail_publish)
    with pytest.raises(PermissionError if failure == "publish" else H3Error):
        creator.regenerate_avatar_layers(avatar_store=store, avatar_id=aid, layer_keys=["bald", "lids"],
                                         edit_model="ideogram46", services=None, runtime=None)
    assert len(calls) == 2
    assert {p.name: p.read_bytes() for p in sources.iterdir()} == original


def test_avatar_styles_fixed_portrait_canvas_and_model_defaults():
    from h3_app.virtual_hosts import creator

    assert creator.DEFAULT_BASE_IMAGE_MODEL == "gpt_image"
    assert creator.DEFAULT_EDIT_IMAGE_MODEL == "gpt_image"
    assert creator.DEFAULT_PARTMAP_MODEL == "nano_banana"
    assert creator.resolve_avatar_style()[0] == "chibi"
    assert list(creator.AVATAR_ASPECTS) == ["2:3"]
    assert list(creator.AVATAR_STYLES) == ["anime", "chibi", "editorial", "studio3d", "custom"]
    for style in creator.AVATAR_STYLES:
        for aspect in ("", "2:3", "9:16", "1:1"):
            key, spec = creator.resolve_avatar_style(style, custom_aspect=aspect)
            assert key == style
            assert (spec["width"], spec["height"]) == (1024, 1536)
            assert "2:3" in spec["framing_prompt"]
    assert creator.resolve_avatar_style("flat")[0] == "editorial"
    assert creator.resolve_avatar_style("cartoon3d")[0] == "studio3d"


def test_slicer_ignores_black_coat_outlines_in_partmap(tmp_path: Path):
    """Black ink outlines drawn on the grey clothes in partmap.png must not drag face_core_m into the torso."""
    from PIL import Image, ImageDraw
    from h3_app.virtual_hosts.slicer import slice_and_pack_bcpuppet
    from h3_app.virtual_hosts.store import validate_bcpuppet_bytes

    paths = _write_synthetic_partmap_and_base(tmp_path)
    # Draw black (#000000) outlines from the chin down through the neck and around the grey coat
    with Image.open(paths["partmap"]) as pm_im:
        pm = pm_im.convert("RGB")
        draw = ImageDraw.Draw(pm)
        draw.line([(128, 170), (128, 370)], fill=(0, 0, 0), width=4)
        draw.rectangle([60, 210, 196, 370], outline=(0, 0, 0), width=4)
        pm.save(paths["partmap"], "PNG")

    puppet_bytes, _thumb = slice_and_pack_bcpuppet(
        name="Coat Outline Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["lids"],
        mouth_paths={"open": paths["mouth_open"]},
        expression_paths={"smile": paths["smile"]},
    )
    model = validate_bcpuppet_bytes(puppet_bytes)
    layers = {layer["id"]: layer for layer in model["layers"]}
    assert layers["body"]["h"] >= 140
    assert layers["face"]["y"] + layers["face"]["h"] < 260


def test_cloud_layer_edits_run_in_parallel_after_partmap(tmp_path: Path, monkeypatch):
    """Cloud edit models run partmap first, then fan out remaining layers concurrently."""
    import threading
    from h3_app.virtual_hosts import creator

    paths = _write_synthetic_partmap_and_base(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("GPT_IMAGE_API_URL", "https://primary.example.test/v1")
    monkeypatch.setenv("GPT_IMAGE_API_KEY", "k1")
    monkeypatch.setenv("GPT_IMAGE_API_FAILBACK_URL", "https://failback.example.test/v1")
    monkeypatch.setenv("GPT_IMAGE_API_FAILBACK_KEY", "k2")

    lock = threading.Lock()
    active = 0
    peak = 0
    order: list[str] = []
    barrier = threading.Barrier(3, timeout=5)

    def _fake_edit(*, prompt, **_kw):
        nonlocal active, peak
        if "segmentation map" in prompt:
            order.append("partmap")
            return paths["partmap"]
        with lock:
            active += 1
            peak = max(peak, active)
            order.append("other")
        try:
            barrier.wait()
        finally:
            with lock:
                active -= 1
        return paths["bald"]

    monkeypatch.setattr(creator, "_run_layer_edit", _fake_edit)
    creator._render_layers(
        keys=["partmap", "bald", "lids", "mouth_open"],
        base=paths["base"],
        output=out,
        width=256,
        height=384,
        edit_model="gpt_image",
        snapback=True,
        seed=-1,
        steps=12,
        services=None,
        runtime=None,
        report=lambda _m: None,
        resume=True,
    )
    assert order[0] == "partmap"
    assert peak == 3
    assert creator.layer_edit_concurrency("ideogram46") == 1
    assert creator.layer_edit_concurrency("gpt_image") == 8


def test_chroma_key_preserves_dark_green_coat_touching_bottom_edge():
    """Dark/forest green clothing touching the bottom frame edge must not be keyed out with #00B140 background."""
    import numpy as np
    from h3_app.virtual_hosts.slicer import _chroma_key_rgba

    h, w = 240, 180
    img = np.full((h, w, 3), (0, 177, 64), dtype=np.uint8)
    # Dark green coat touching the bottom border (like forest-green jacket in a bust portrait)
    img[140:, 40:140] = (42, 77, 45)
    # Dark outline separating coat from chroma green sides
    img[140:, 38:40] = (15, 18, 15)
    img[140:, 140:142] = (15, 18, 15)
    img[138:140, 38:142] = (15, 18, 15)

    _rgb, alpha = _chroma_key_rgba(img)
    assert alpha[10, 10] == 0
    assert alpha[220, 10] == 0
    assert (alpha[150:, 50:130] > 200).all()


def test_slicer_handles_glasses_encircling_eyes_in_partmap(tmp_path: Path):
    """Grey glasses frames encircling both eyes and touching the ears must not isolate eyes from face_core_m."""
    from PIL import Image, ImageDraw
    from h3_app.virtual_hosts.slicer import slice_and_pack_bcpuppet
    from h3_app.virtual_hosts.store import validate_bcpuppet_bytes

    paths = _write_synthetic_partmap_and_base(tmp_path)
    # Draw grey (#808080 = clothes) glasses rims around both eyes (at x=104, y=132 and x=152, y=132)
    # plus bridge and temple arms reaching all the way outside the face edges.
    with Image.open(paths["partmap"]) as pm_im:
        pm = pm_im.convert("RGB")
        draw = ImageDraw.Draw(pm)
        draw.rectangle([86, 118, 122, 146], outline=(128, 128, 128), width=4)
        draw.rectangle([134, 118, 170, 146], outline=(128, 128, 128), width=4)
        draw.line([(122, 130), (134, 130)], fill=(128, 128, 128), width=4)
        draw.line([(60, 130), (86, 130)], fill=(128, 128, 128), width=4)
        draw.line([(170, 130), (196, 130)], fill=(128, 128, 128), width=4)
        pm.save(paths["partmap"], "PNG")

    puppet_bytes, _thumb = slice_and_pack_bcpuppet(
        name="Glasses Host",
        style="anime",
        base_path=paths["base"],
        partmap_path=paths["partmap"],
        bald_path=paths["bald"],
        lids_path=paths["lids"],
        mouth_paths={"open": paths["mouth_open"]},
        expression_paths={"smile": paths["smile"]},
    )
    model = validate_bcpuppet_bytes(puppet_bytes)
    layers = {layer["id"]: layer for layer in model["layers"]}
    for lid in ("eye_L", "eye_R", "iris_L", "iris_R", "eye_L_closed", "eye_R_closed"):
        assert lid in layers
    warnings = (model.get("quality") or {}).get("warnings") or []
    assert not any("eye" in w.lower() or "blink" in w.lower() for w in warnings), warnings


def test_concurrent_virtual_host_base_and_build_jobs(tmp_path: Path, monkeypatch):
    """Two virtual host pages can generate base portraits and build rigs concurrently without busy errors."""
    import threading
    import time
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from h3_app.config import RuntimeConfig
    from h3_app.generation.results import GenerationUpdate
    from h3_app.hosted_image import GEMINI_NANO_BANANA_3
    from h3_app.jobs import JOBS, request_requires_gpu
    from h3_app.virtual_hosts import creator, providers
    from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
    from h3_ui.avatar.page import AvatarPageServices, install_avatar_page

    assert request_requires_gpu("gpt_image", []) is False
    assert request_requires_gpu("nano_banana", []) is False
    assert request_requires_gpu("mai_image", []) is False
    assert request_requires_gpu("ideogram4", []) is True

    ws_dir = tmp_path / "ws_conc"
    ws_store = WorkspaceStore(tmp_path / "ws_store_conc")
    rt = RuntimeConfig(
        script_dir=Path.cwd(),
        comfy_url="http://127.0.0.1:8188",
        comfy_dir=tmp_path / "comfy",
        models_config=tmp_path / "models.json",
        outputs_dir=tmp_path / "outputs",
    )
    rt.output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("H3_WORKSPACE_DIR", str(ws_dir))
    monkeypatch.setattr(JOBS, "store", ws_store)

    monkeypatch.setattr(providers, "gpt_image_credentials", lambda *_a, **_kw: type("C", (), {"available": True, "default_endpoints": ("primary",)})())
    monkeypatch.setattr(providers, "gpt_image_max_concurrency", lambda *_a, **_kw: 1)
    monkeypatch.setattr(providers, "hosted_image_endpoint", lambda *_a, **_kw: object())
    monkeypatch.setattr(creator.vh_decision, "available", lambda *_a, **_kw: False)

    synth_dir = tmp_path / "synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    paths = _write_synthetic_partmap_and_base(synth_dir)
    # Keep the concurrency check at the mock provider's native resolution.
    monkeypatch.setitem(creator.AVATAR_STYLES["anime"], "width", 256)
    monkeypatch.setitem(creator.AVATAR_STYLES["anime"], "height", 384)
    base_barrier = threading.Barrier(2, timeout=5.0)
    build_barrier = threading.Barrier(2, timeout=5.0)
    build_entered = threading.Event()
    build_release = threading.Event()
    recorded_calls: list[tuple[str, str, int]] = []
    calls_lock = threading.Lock()
    phase = {"mode": "base"}

    def _fake_gpt(req, _rt):
        with calls_lock:
            recorded_calls.append(("gpt_image", req.prompt, len(req.reference_images)))
        if phase["mode"] == "base":
            base_barrier.wait()
        elif phase["mode"] == "build_same":
            build_entered.set()
            build_release.wait(timeout=5.0)
        p_low = req.prompt.lower()
        if len(req.reference_images) == 0:
            src = paths["base"]
        elif "smooth and bare" in p_low:
            src = paths["bald"]
        elif "mouth" in p_low:
            src = paths["mouth_open"]
        elif "eyelids" in p_low or "blink" in p_low:
            src = paths["lids"]
        else:
            src = paths["base"]
        out = _rt.output_dir / f"gpt_{threading.get_ident()}.png"
        out.write_bytes(src.read_bytes())
        yield GenerationUpdate([str(out)], "done")

    def _fake_hosted(provider_key, model_id, _res, _batch, prompt, refs, _rt, **_kw):
        with calls_lock:
            recorded_calls.append((f"{provider_key}:{model_id}", prompt, len(refs)))
        if phase["mode"] == "build_parallel" and "segmentation map" in prompt.lower():
            build_barrier.wait()
        elif phase["mode"] == "build_same":
            build_entered.set()
            build_release.wait(timeout=5.0)
        out = _rt.output_dir / f"hosted_{threading.get_ident()}.png"
        out.write_bytes(paths["partmap"].read_bytes())
        yield GenerationUpdate([str(out)], "done")

    monkeypatch.setattr(providers, "generate_gpt_image", _fake_gpt)
    monkeypatch.setattr(providers, "generate_hosted_image", _fake_hosted)

    app = FastAPI()
    install_owner_cookie(app, ws_store)
    install_avatar_page(
        app,
        services=AvatarPageServices(
            runtime=lambda: rt,
            free_gpu=lambda: None,
            generation_services=lambda: None,
            library=lambda: None,
        ),
    )
    client = TestClient(app)

    cfg = client.get("/avatar/api/avatars/create/config").json()
    assert cfg["default_base_model"] == "gpt_image"
    assert cfg["default_edit_model"] == "gpt_image"

    def _poll(run_id: str) -> dict:
        for _ in range(120):
            r = client.get(f"/avatar/api/vh-runs/{run_id}").json()["run"]
            if not r["active"]:
                assert not r.get("error"), f"Run failed: {r.get('error')}"
                return r["result"]
            time.sleep(0.03)
        raise AssertionError("Run timed out")

    # 1. Two concurrent Step 1 base portrait generations succeed in parallel
    r1 = client.post("/avatar/api/avatars/create/base", data={"prompt": "Host One", "style": "anime"})
    r2 = client.post("/avatar/api/avatars/create/base", data={"prompt": "Host Two", "style": "anime"})
    assert r1.status_code == 200, r1.text
    assert r2.status_code == 200, r2.text
    d1 = _poll(r1.json()["run"]["id"])["draft"]["draft_id"]
    d2 = _poll(r2.json()["run"]["id"])["draft"]["draft_id"]
    assert d1 != d2

    # 2. Two concurrent Step 2 builds for different drafts succeed in parallel,
    #    using GPT Image by default for edit layers and Nano Banana 3 for partmap.
    phase["mode"] = "build_parallel"
    recorded_calls.clear()
    b1 = client.post("/avatar/api/avatars/create/build", json={"draft_id": d1, "name": "Host One", "expression_preset": "none"})
    b2 = client.post("/avatar/api/avatars/create/build", json={"draft_id": d2, "name": "Host Two", "expression_preset": "none"})
    assert b1.status_code == 200, b1.text
    assert b2.status_code == 200, b2.text
    res1 = _poll(b1.json()["run"]["id"])
    res2 = _poll(b2.json()["run"]["id"])
    assert res1["avatar"]["name"] == "Host One"
    assert res2["avatar"]["name"] == "Host Two"

    partmap_calls = [c for c in recorded_calls if "segmentation map" in c[1].lower()]
    other_calls = [c for c in recorded_calls if "segmentation map" not in c[1].lower()]
    assert len(partmap_calls) == 2
    assert all(c[0] == f"nano_banana:{GEMINI_NANO_BANANA_3}" for c in partmap_calls)
    assert len(other_calls) >= 2
    assert all(c[0] == "gpt_image" for c in other_calls)

    # 3. Duplicate concurrent build for the SAME draft_id is still rejected
    phase["mode"] = "build_same"
    dup1 = client.post("/avatar/api/avatars/create/build", json={"draft_id": d1, "name": "Host One Retry", "expression_preset": "none"})
    assert dup1.status_code == 200, dup1.text
    assert build_entered.wait(timeout=5.0)
    try:
        dup2 = client.post("/avatar/api/avatars/create/build", json={"draft_id": d1, "name": "Host One Retry", "expression_preset": "none"})
        assert dup2.status_code == 400
        assert "already running" in dup2.json()["error"].lower()
    finally:
        build_release.set()
    _poll(dup1.json()["run"]["id"])





