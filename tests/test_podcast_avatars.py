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
from h3_app.podcast import avatars as podcast_avatars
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
    tiny_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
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

    monkeypatch.setattr(avatar_routes, "owner_of", lambda _req: "test-owner")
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

    r_tex = client.get(f"/podcast/api/avatars/{aid}/tex/textures/face.png")
    assert r_tex.status_code == 200
    assert r_tex.content.startswith(b"\x89PNG")

    r_del = client.delete(f"/podcast/api/avatars/{aid}")
    assert r_del.status_code == 200

