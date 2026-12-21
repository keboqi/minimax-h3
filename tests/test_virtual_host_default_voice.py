"""Tests for Virtual Host default voice assignment/generation, transfer, and Soundstage character reuse."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from h3_app.audio import library as voice_library
from h3_app.audio import pcm
from h3_app.project_transfer.archive import _ArchiveSource, _ExportPlan
from h3_app.project_transfer.virtual_host import _export_virtual_host, _import_virtual_host
from h3_app.soundstage.visual_plan import Shot, adapt_character_prompt, character_references
from h3_app.soundstage.visuals import resolve_character_seed_portraits, style_matches_avatar
from h3_app.virtual_hosts import store as vh_store
from h3_ui.page_progress import ProgressRuns
from h3_ui.virtual_hosts import routes as vh_routes


def _make_runtime(tmp_path: Path):
    outputs_dir = tmp_path / "outputs"
    output_dir = outputs_dir / "h3"
    input_dir = tmp_path / "input"
    for d in (outputs_dir, output_dir, input_dir):
        d.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        outputs_dir=outputs_dir,
        output_dir=output_dir,
        input_dir=input_dir,
        gallery_thumbnails_dir=outputs_dir / ".thumbnails",
    )


def _make_bcpuppet_bytes(name: str = "Luna") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    png_buf = io.BytesIO()
    Image.new("RGBA", (64, 64), (120, 180, 240, 255)).save(png_buf, format="PNG")
    model = {
        "format": "baocut-puppet",
        "version": 1,
        "name": name,
        "canvas": [64, 64],
        "profile": {"id": "anime"},
        "layers": [{"id": "face", "texture": "textures/face.png"}],
    }
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("model.json", json.dumps(model))
        zf.writestr("textures/face.png", png_buf.getvalue())
    return buf.getvalue()


def _make_wav(path: Path) -> Path:
    samples = np.zeros(2400, dtype=np.float32)
    pcm.write_wav(samples, 24000, path)
    return path


def test_default_voice_persistence_builtin_and_custom(tmp_path: Path):
    rt = _make_runtime(tmp_path)
    store = vh_store.VirtualHostStore.for_runtime(rt)

    # Builtin host default voice
    assert store.get_default_voice("host-ren") == ""
    updated = store.set_default_voice("host-ren", "Global/Ren")
    assert updated["default_voice_key"] == "Global/Ren"
    assert store.get_default_voice("host-ren") == "Global/Ren"
    presets = {item["id"]: item for item in store.list_presets()}
    assert presets["host-ren"]["default_voice_key"] == "Global/Ren"

    # Clear builtin default voice
    cleared = store.set_default_voice("host-ren", "")
    assert cleared["default_voice_key"] == ""
    assert store.get_default_voice("host-ren") == ""

    # Custom host default voice + portrait resolution
    custom = store.import_custom_bcpuppet("luna.bcpuppet", _make_bcpuppet_bytes("Luna"), display_name="Luna")
    aid = custom["id"]
    assert custom["default_voice_key"] == ""
    updated_custom = store.set_default_voice(aid, "Virtual Hosts/Luna")
    assert updated_custom["default_voice_key"] == "Virtual Hosts/Luna"
    assert store.get_default_voice(aid) == "Virtual Hosts/Luna"

    # Renaming custom host preserves default voice
    renamed = store.rename_custom_avatar(aid, "Luna Star")
    assert renamed["default_voice_key"] == "Virtual Hosts/Luna"
    assert store.get_default_voice(aid) == "Virtual Hosts/Luna"

    # resolve_portrait_image prefers editable base.png over extracted thumbnail
    thumb_path, _ = store.resolve_portrait_image(aid)
    assert thumb_path.is_file()
    src_dir = store.sources_dir(aid)
    src_dir.mkdir(parents=True, exist_ok=True)
    base_png = src_dir / "base.png"
    base_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    portrait_path, mime = store.resolve_portrait_image(aid)
    assert portrait_path == base_png
    assert mime == "image/png"


def test_virtual_host_transfer_roundtrip_bundles_default_voice(tmp_path: Path):
    src_rt = _make_runtime(tmp_path / "src")
    dst_rt = _make_runtime(tmp_path / "dst")
    src_store = vh_store.VirtualHostStore.for_runtime(src_rt)

    wav = _make_wav(tmp_path / "luna.wav")
    saved_voice = voice_library.save_voice(
        "Luna Voice",
        wav,
        "Hello, I am Luna.",
        src_rt,
        description="Young adult female voice. Clean dry studio speech, no music or noise.",
        group="Virtual Hosts",
    )
    custom = src_store.import_custom_bcpuppet("luna.bcpuppet", _make_bcpuppet_bytes("Luna"), display_name="Luna")
    src_store.set_default_voice(custom["id"], saved_voice.key)

    plan = _ExportPlan("virtual_host", custom["id"])
    _export_virtual_host(plan, custom["id"], runtime=src_rt)
    archive_path = tmp_path / "luna_export.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        for planned in plan.files:
            zf.write(planned.source, planned.arc_name)
        for inline in plan.inline:
            zf.writestr(inline.arc_name, inline.data)

    with zipfile.ZipFile(archive_path, "r") as zf:
        archive_src = _ArchiveSource(zf, {})
        res = _import_virtual_host(
            archive_src,
            runtime=dst_rt,
            conflict="overwrite",
            source_id=custom["id"],
            source_name="Luna",
        )

    dst_store = vh_store.VirtualHostStore.for_runtime(dst_rt)
    imported = dst_store.get_avatar(res["target_id"])
    assert imported is not None
    assert imported["default_voice_key"] == saved_voice.key
    restored_voice = voice_library.load_voice(imported["default_voice_key"], dst_rt)
    assert restored_voice.audio.is_file()
    assert restored_voice.transcript == "Hello, I am Luna."


def test_avatar_voice_routes_assign_and_generate(tmp_path: Path, monkeypatch):
    rt = _make_runtime(tmp_path)
    wav = _make_wav(tmp_path / "sample.wav")
    saved = voice_library.save_voice(
        "Ren Default",
        wav,
        "Hi, I'm Ren.",
        rt,
        description="Young adult male voice. Clean dry studio speech, no music or noise.",
        group="Virtual Hosts",
    )

    app = FastAPI()
    recorded_runs = {}

    def _launch_job(*, owner, session, project_id, kind, family, values, status, work_gen, conflict_key=None):
        run = SimpleNamespace(id="run-1", storyboard_id=project_id, active=False, error="", result=None, status=status)
        for msg in work_gen(run):
            run.status = msg
        recorded_runs[run.id] = run
        return run

    services = SimpleNamespace(runtime=lambda: rt, free_gpu=lambda: None, hf_token=lambda: None)
    vh_routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: vh_store.VirtualHostStore.for_runtime(rt),
        services=services,
        launch_job=_launch_job,
        set_run_progress=lambda *_a, **_k: None,
        public_run=lambda run, _pid: {
            "id": run.id,
            "active": run.active,
            "error": run.error,
            "result": run.result,
            "status": run.status,
        },
    )
    client = TestClient(app)

    res = client.get("/avatar/api/avatars/voices")
    assert res.status_code == 200
    body = res.json()
    assert any(v["key"] == saved.key for v in body["voices"])

    audio_res = client.get("/avatar/api/avatars/voices/audio", params={"key": saved.key})
    assert audio_res.status_code == 200
    assert audio_res.content[:4] == b"RIFF"

    assign_res = client.patch("/avatar/api/avatars/host-ren/voice", json={"voice_key": saved.key})
    assert assign_res.status_code == 200
    assert assign_res.json()["avatar"]["default_voice_key"] == saved.key

    # Test voice generation endpoint (mocking GPU check & design_voice_candidates)
    gen_wav = _make_wav(tmp_path / "generated.wav")
    from h3_app.audio import voice_design as shared_vd

    monkeypatch.setattr(vh_routes, "is_cpu_only", lambda: False)
    monkeypatch.setattr(vh_routes, "owner_of", lambda _req: "test-owner")
    monkeypatch.setattr(vh_routes, "session_of", lambda _req: "test-session")
    monkeypatch.setattr(
        shared_vd,
        "design_voice_candidates",
        lambda *args, **kwargs: [
            shared_vd.VoiceDesignCandidate(gen_wav, "Hi, I'm Rin!", 1, shared_vd.ENGINE_QWEN)
        ],
    )
    gen_res = client.post(
        "/avatar/api/avatars/host-rin/voice/generate",
        json={"description": "Young adult female voice. Clean dry studio speech, no music or noise."},
    )
    assert gen_res.status_code == 200
    pub = gen_res.json()["run"]
    assert not pub["active"]
    assert not pub["error"]
    assert pub["result"]["avatar"]["default_voice_key"] == pub["result"]["voice_key"]
    assert vh_store.VirtualHostStore.for_runtime(rt).get_default_voice("host-rin") == pub["result"]["voice_key"]


def test_soundstage_existing_character_visual_conditioning(tmp_path: Path):
    rt = _make_runtime(tmp_path)
    store = vh_store.VirtualHostStore.for_runtime(rt)
    custom = store.import_custom_bcpuppet("luna.bcpuppet", _make_bcpuppet_bytes("Luna"), display_name="Luna")
    aid = custom["id"]

    plan = {
        "characters": {"Luna": "young woman with silver bob hair, wearing a dark detective trench coat"},
        "character_references": {"Luna": {"avatar_id": aid}},
        "shots": [{"start": 0, "beat": "Intro", "prompt": "@Luna stands under a streetlamp"}],
    }
    refs = character_references(plan)
    assert refs["Luna"]["avatar_id"] == aid

    # Cross-style (anime host in Oil painting project) -> adapt_style=True
    assert not style_matches_avatar("anime", "Oil painting")
    assert style_matches_avatar("anime", "Anime")

    seeds_cross = resolve_character_seed_portraits({"plan": plan}, "Oil painting", rt)
    assert "Luna" in seeds_cross
    assert seeds_cross["Luna"]["adapt_style"] is True

    seeds_same = resolve_character_seed_portraits({"plan": plan}, "Anime", rt)
    assert "Luna" in seeds_same
    assert seeds_same["Luna"]["adapt_style"] is False

    # Also test automatic Cast binding resolution without explicit character_references
    plan_auto = {"characters": {"Luna": "young woman with silver bob hair"}, "shots": plan["shots"]}
    project_data = {"shown_slots": 1, "voice_0_save_name": "Luna", "voice_0_avatar_id": aid}
    seeds_auto = resolve_character_seed_portraits({"plan": plan_auto}, "Oil painting", rt, project_data=project_data)
    assert "Luna" in seeds_auto
    assert seeds_auto["Luna"]["avatar_id"] == aid

    prompt = adapt_character_prompt("Luna", "silver bob hair, trench coat", None, "Oil painting")
    assert "Redraw the exact same person" in prompt
    assert "Oil painting" in prompt

    # Verify _illustrate_shots_serial routes Edit vs direct reuse properly
    from h3_ui.soundstage.visuals import _illustrate_shots_serial

    from PIL import Image

    calls = []
    adapted_img = tmp_path / "adapted.png"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(adapted_img, format="PNG")
    shot_img = tmp_path / "shot.png"
    Image.new("RGB", (64, 64), (40, 50, 60)).save(shot_img, format="PNG")

    class FakeController:
        def generate(self, engine, mode, prompt_text, ref_images, values):
            calls.append((mode, list(ref_images), prompt_text))
            out = str(adapted_img if mode == "Image edit" and len(ref_images) == 1 else shot_img)
            yield out, "done"

    shot = Shot(0, 24, False, "Luna stands in rain", "Intro", ("Luna",), "Luna⟦Luna⟧ (silver bob)")

    # 1. Cross-style: should call Image edit on the seed portrait
    calls.clear()
    gen = _illustrate_shots_serial(
        FakeController(), "qwen", [shot], {}, True,
        portraits={"Luna": "base portrait prompt"},
        seed_portraits=seeds_cross,
    )
    list(gen)
    assert calls[0][0] == "Image edit"
    assert len(calls[0][1]) == 1
    assert calls[0][1][0] == str(seeds_cross["Luna"]["path"])

    # 2. Same-style (adapt_style=False): should reuse seed portrait directly without a portrait generation call!
    calls.clear()
    gen2 = _illustrate_shots_serial(
        FakeController(), "qwen", [shot], {}, True,
        portraits={"Luna": "base portrait prompt"},
        seed_portraits=seeds_same,
    )
    list(gen2)
    assert calls[0][0] == "Text to image"  # First call is the shot itself, not a portrait!
    assert calls[1][0] == "Image edit"  # Second call is match_characters using the reused seed portrait
    assert str(seeds_same["Luna"]["path"]) in calls[1][1]


def test_edit_subject_character_reference_and_adapt_style():
    from h3_app.soundstage.visual_plan import edit_subject

    plan = {
        "characters": {"Luna": "young woman with silver bob hair"},
        "shots": [{"start": 0, "beat": "Intro", "prompt": "@Luna waves"}],
    }
    p1 = edit_subject(plan, "characters", "Luna", avatar_id="host-mio")
    assert p1["character_references"]["Luna"] == {"avatar_id": "host-mio"}

    p2 = edit_subject(p1, "characters", "Luna", adapt_style=False)
    assert p2["character_references"]["Luna"] == {"avatar_id": "host-mio", "adapt_style": False}

    p3 = edit_subject(p2, "characters", "Luna", avatar_id="", adapt_style=None)
    assert "character_references" not in p3


def test_creation_source_persists_across_cleanup_transfer_and_route(tmp_path: Path):
    from PIL import Image
    from h3_app.virtual_hosts import creator as vh_creator

    src_rt = _make_runtime(tmp_path / "src")
    dst_rt = _make_runtime(tmp_path / "dst")
    src_store = vh_store.VirtualHostStore.for_runtime(src_rt)

    custom = src_store.import_custom_bcpuppet("luna.bcpuppet", _make_bcpuppet_bytes("Luna"), display_name="Luna")
    aid = custom["id"]
    ref_img = tmp_path / "raw_ref.png"
    Image.new("RGB", (48, 48), (210, 140, 90)).save(ref_img, format="PNG")

    updated = src_store.set_creation_source(
        aid,
        prompt="Silver bob hair, violet eyes, dark academy blazer",
        ref_image_path=ref_img,
    )
    assert updated["source_prompt"] == "Silver bob hair, violet eyes, dark academy blazer"
    assert updated["has_source_ref"] is True
    resolved_ref = src_store.resolve_source_ref_path(aid)
    assert resolved_ref is not None and resolved_ref[0].is_file()

    # Cleaning editable layer sources must NOT remove the durable creation prompt or raw ref image!
    sdir = src_store.sources_dir(aid)
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "base.png").write_bytes(ref_img.read_bytes())
    (sdir / "meta.json").write_text("{}", encoding="utf-8")
    vh_creator.clean_avatar_sources(src_store, aid)
    assert not sdir.exists()
    after_clean = src_store.get_avatar(aid)
    assert after_clean is not None
    assert after_clean["source_prompt"] == "Silver bob hair, violet eyes, dark academy blazer"
    assert after_clean["has_source_ref"] is True
    assert src_store.resolve_source_ref_path(aid) is not None

    # Serve via API route
    app = FastAPI()
    vh_routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: src_store,
        services=SimpleNamespace(runtime=lambda: src_rt),
    )
    client = TestClient(app)
    ref_res = client.get(f"/avatar/api/avatars/{aid}/source-ref")
    assert ref_res.status_code == 200
    assert ref_res.headers["content-type"].startswith("image/png")

    # Round-trip through project transfer
    plan = _ExportPlan("virtual_host", aid)
    _export_virtual_host(plan, aid, runtime=src_rt)
    archive_path = tmp_path / "luna_src_export.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        for planned in plan.files:
            zf.write(planned.source, planned.arc_name)
        for inline in plan.inline:
            zf.writestr(inline.arc_name, inline.data)
    with zipfile.ZipFile(archive_path, "r") as zf:
        res = _import_virtual_host(
            _ArchiveSource(zf, {}),
            runtime=dst_rt,
            conflict="overwrite",
            source_id=aid,
            source_name="Luna",
        )
    dst_store = vh_store.VirtualHostStore.for_runtime(dst_rt)
    imported = dst_store.get_avatar(res["target_id"])
    assert imported is not None
    assert imported["source_prompt"] == "Silver bob hair, violet eyes, dark academy blazer"
    assert imported["has_source_ref"] is True
    assert dst_store.resolve_source_ref_path(res["target_id"]) is not None


def test_soundstage_project_voice_promoted_as_host_default_voice(tmp_path: Path):
    from h3_app.soundstage.results import clips_dir as ss_clips_dir
    from h3_app.workspace_store import WorkspaceStore

    rt = _make_runtime(tmp_path)
    ws = WorkspaceStore(tmp_path / "state")
    cdir = ss_clips_dir(rt.output_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    clip_wav = _make_wav(cdir / "narrator_clip.wav")

    ws.save_soundstage_project("Geometry Mystery", {
        "shown_slots": 1,
        "voice_0_save_name": "narrator",
        "voice_0_audio": clip_wav.name,
        "voice_0_avatar_id": "host-rin",
        "voice_0_description": "Warm mid-thirties Mandarin storyteller. Clean dry studio speech, no music or noise.",
        "voice_0_transcript": "放学后的阳光斜斜地照在创客教室的木桌上。",
    })

    app = FastAPI()
    av_store = vh_store.VirtualHostStore.for_runtime(rt)
    vh_routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: av_store,
        services=SimpleNamespace(runtime=lambda: rt, store=lambda: ws),
    )
    client = TestClient(app)

    list_res = client.get("/avatar/api/avatars/voices")
    assert list_res.status_code == 200
    proj_voices = list_res.json()["project_voices"]
    assert len(proj_voices) == 1
    pv = proj_voices[0]
    assert pv["id"] == "soundstage:Geometry Mystery:0"
    assert pv["name"] == "narrator"
    assert pv["avatar_id"] == "host-rin"

    assign_res = client.patch("/avatar/api/avatars/host-rin/voice", json={"voice_key": pv["id"]})
    assert assign_res.status_code == 200
    assigned_key = assign_res.json()["voice_key"]
    assert av_store.get_default_voice("host-rin") == assigned_key
    saved = voice_library.load_voice(assigned_key, rt)
    assert saved.group == "Virtual Hosts"
    assert saved.name == "narrator"
    assert saved.audio.is_file()
    assert "放学后的阳光" in saved.transcript



