"""Tests for cross-server project export, import, routes, and Workshop/Studio wiring."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import threading
import time
import zipfile
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from h3_app.config import RuntimeConfig
from h3_app.soundstage import sounds as soundstage_sounds, speakers as soundstage_speakers
from h3_app.drama3.serving.takes import takes_root
from h3_app.dubbing import projects as dubbing_projects, results as dub_results, session as dub_sessions
from h3_app.errors import H3Error
from h3_app.media_review import DONE, review_path, save_decision, save_llm
from h3_app.project_transfer import (
    TRANSFER_SCHEMA_VERSION,
    build_auth_headers,
    clear_local_project_history_takes,
    clear_local_projects_history_takes,
    delete_local_project,
    export_project_archive,
    fetch_remote_projects,
    import_project_archive,
    import_remote_projects,
    list_local_projects,
    normalize_server_url,
    project_export_stamp,
    rename_local_project,
)
from h3_app.provenance import read_snapshot, snapshot_path, write_snapshot
from h3_app.remake.project import Projects as RemakeProjects
from h3_app.storyboard import StoryboardService, model as sb_model
from h3_app.workspace_store import WorkspaceStore
from h3_ui.soundstage import visuals as soundstage_visuals
from h3_ui.soundstage.controls import UPLOAD_SOUND, UPLOAD_VOICE
from h3_ui.project_transfer import install_project_transfer_routes
from h3_ui.storyboard.payload import board_payload


def _make_workspace(root: Path) -> tuple[RuntimeConfig, WorkspaceStore]:
    root = root.resolve()
    comfy = root / "ComfyUI"
    input_dir = root / "input"
    output_dir = root / "output"
    outputs_dir = root / "gradio_outputs"
    for directory in (comfy, input_dir, output_dir, outputs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    runtime = replace(
        RuntimeConfig.from_environment(
            Path(__file__).resolve().parents[1],
            {
                "COMFY_DIR": str(comfy),
                "MODELS_CONFIG": str(root / "h3_models.json"),
                "GRADIO_OUTPUT_DIR": str(outputs_dir),
            },
        ),
        input_root=input_dir,
        output_root=output_dir,
    )
    store = WorkspaceStore(outputs_dir / ".h3-workspace")
    return runtime, store


def test_private_workshop_push_and_export(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from h3_app.project_transfer import remote

    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "workshop")
    project_id = "Remote round trip"
    audio = src_runtime.output_dir / "h3" / "result.wav"
    audio.parent.mkdir()
    audio.write_bytes(os.urandom(1 << 20))
    src_store.save_soundstage_project(project_id, {"text": "[Host] Original"})
    src_store.mark_soundstage_generated(project_id, str(audio))
    private_app = FastAPI()
    public_app = FastAPI()
    install_project_transfer_routes(
        private_app, store=dst_store, runtime_config=lambda: dst_runtime, private_workshop=True,
    )
    install_project_transfer_routes(public_app, store=dst_store, runtime_config=lambda: dst_runtime)

    with TestClient(private_app) as private, TestClient(public_app) as public:
        assert public.get("/api/projects/transfer/list").json()["push"] is True
        assert "private_workshop" not in public.get("/api/projects/transfer/list").json()
        assert private.post("/api/projects/transfer/import", json={}).status_code == 404
        assert private.get("/api/projects/transfer/list").json()["private_workshop"] is True
        assert private.get("/api/projects/transfer/list").json()["push"] is True
        client_type = httpx.Client
        uploads = []
        change_target = False
        legacy = False

        def forward(request):
            if request.url.path.endswith("/overwrite") and legacy:
                return httpx.Response(404)
            if request.method == "PUT":
                uploads.append(len(request.content))
                if change_target:
                    with dst_store.edit_soundstage_project(project_id) as payload:
                        payload["text"] = "[Host] Destination edit"
            response = private.request(
                request.method, request.url.raw_path.decode(), headers=request.headers, content=request.content,
            )
            return httpx.Response(response.status_code, json=response.json())

        monkeypatch.setattr(remote.httpx, "Client", lambda **_: client_type(transport=httpx.MockTransport(forward)))

        def push(conflict):
            result, = remote.push_remote_projects(
                "http://100.64.0.1:17680", [("soundstage", project_id)],
                store=src_store, runtime=src_runtime, conflict=conflict, storyboard_takes="all",
                proxy="http://127.0.0.1:1055", progress=lambda _: None,
            )
            return result

        assert push("rename")["status"] == "imported"
        assert uploads[0] >= audio.stat().st_size
        assert dst_store.soundstage_project(project_id)[0]["text"] == "[Host] Original"
        reply = private.get("/api/projects/transfer/export", params={"kind": "soundstage", "id": project_id})
        assert reply.status_code == 200
        assert zipfile.is_zipfile(BytesIO(reply.content))

        with src_store.edit_soundstage_project(project_id) as payload:
            payload["text"] = "[Host] Updated"
        result = push("overwrite")
        assert result["status"] == "overwritten"
        assert result["reused_bytes"] >= audio.stat().st_size
        assert uploads[1] < uploads[0] // 10
        assert dst_store.soundstage_project(project_id)[0]["text"] == "[Host] Updated"
        assert push("overwrite")["status"] == "up_to_date"
        assert len(uploads) == 2

        with src_store.edit_soundstage_project(project_id) as payload:
            payload["text"] = "[Host] Next version"
        change_target = True
        result = push("overwrite")
        assert result["status"] == "failed"
        assert "destination project changed" in result["message"].lower()
        assert dst_store.soundstage_project(project_id)[0]["text"] == "[Host] Destination edit"

        change_target = False
        legacy = True
        assert push("overwrite")["status"] == "overwritten"
        assert uploads[-1] >= audio.stat().st_size

        # URL-based push (without proxy, with Modal auth headers) works against the public app too.
        seen_auth: list[tuple[str | None, str | None]] = []

        def forward_public(request):
            seen_auth.append((request.headers.get("modal-key"), request.headers.get("modal-secret")))
            response = public.request(
                request.method, request.url.raw_path.decode(), headers=request.headers, content=request.content,
            )
            return httpx.Response(response.status_code, json=response.json())

        monkeypatch.setattr(
            remote.httpx,
            "Client",
            lambda **kwargs: client_type(
                headers=kwargs.get("headers"),
                transport=httpx.MockTransport(forward_public),
            ),
        )
        url_result, = remote.push_remote_projects(
            "https://studio.example.modal.run/system/",
            [("soundstage", project_id)],
            store=src_store,
            runtime=src_runtime,
            conflict="overwrite",
            storyboard_takes="all",
            headers={"Modal-Key": "mk-test", "Modal-Secret": "ms-test"},
            progress=lambda _: None,
        )
        assert url_result["status"] == "up_to_date"
        assert seen_auth and all(pair == ("mk-test", "ms-test") for pair in seen_auth)

def test_tailscale_discovery_requires_online_tagged_tailnet_addresses(monkeypatch):
    from h3_app.project_transfer.tailscale import DEFAULT_TAG, Peer, Tailscale

    monkeypatch.delenv("H3_TAILSCALE_WORKSHOP_TAG", raising=False)
    connection = Tailscale.__new__(Tailscale)
    monkeypatch.setattr(connection, "status", lambda: {"Peer": {
        "one": {"Online": True, "Tags": [DEFAULT_TAG], "ID": "one", "HostName": "backup",
                "DNSName": "backup.tail123.ts.net.",
                "TailscaleIPs": ["192.168.1.1", "100.64.0.2"]},
        "two": {"Online": False, "Tags": [DEFAULT_TAG], "ID": "two", "TailscaleIPs": ["100.64.0.3"]},
        "three": {"Online": True, "ID": "three", "TailscaleIPs": ["100.64.0.4"]},
    }})
    assert connection.peers() == [Peer("one", "backup", "http://backup.tail123.ts.net:17680")]


@contextmanager
def _using_workspace_env(runtime: RuntimeConfig):
    previous = os.environ.get("H3_WORKSPACE_DIR")
    os.environ["H3_WORKSPACE_DIR"] = str((runtime.outputs_dir / ".h3-workspace").resolve())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("H3_WORKSPACE_DIR", None)
        else:
            os.environ["H3_WORKSPACE_DIR"] = previous


@contextmanager
def _serve_fastapi(app: FastAPI):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started:
        if time.monotonic() > deadline:
            server.should_exit = True
            raise RuntimeError("Timed out starting test uvicorn server")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_normalize_server_url_and_auth_headers():
    assert normalize_server_url("https://demo.modal.run/") == "https://demo.modal.run"
    assert normalize_server_url("https://demo.modal.run/soundstage/?name=x#top") == "https://demo.modal.run"
    assert normalize_server_url("http://127.0.0.1:7860/dubbing") == "http://127.0.0.1:7860"
    assert normalize_server_url("https://proxy.example.com/prism/storyboard/") == "https://proxy.example.com/prism"
    assert normalize_server_url("http://localhost:7860/remake/") == "http://localhost:7860"

    for invalid in ("", "localhost:7860", "ftp://example.com", "https://"):
        with pytest.raises(H3Error):
            normalize_server_url(invalid)

    assert build_auth_headers() == {}
    assert build_auth_headers(" k1 ", " s1 ") == {"Modal-Key": "k1", "Modal-Secret": "s1"}
    with pytest.raises(H3Error):
        build_auth_headers("k1", "")
    with pytest.raises(H3Error):
        build_auth_headers("", "s1")


def test_soundstage_roundtrip_with_mix_presets_stills_and_takes(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    with _using_workspace_env(src_runtime):
        voice_ref = tmp_path / "alice.wav"
        voice_ref.write_bytes(b"RIFF-alice")
        saved_speaker = soundstage_speakers.save_speaker(
            "Alice", voice_ref, "Hello there.", src_runtime, "Warm alto", "StoryCast"
        )
        sound_ref = tmp_path / "thunder.wav"
        sound_ref.write_bytes(b"RIFF-thunder")
        saved_sound = soundstage_sounds.save_sound("Thunder", sound_ref, "Distant rumble", 4, src_runtime)

        clips_dir = src_runtime.output_dir / "h3" / ".soundstage" / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        (clips_dir / "slot0.wav").write_bytes(b"slot0-audio")
        (clips_dir / "sfx0.wav").write_bytes(b"sfx0-audio")
        (clips_dir / "bgm.mp3").write_bytes(b"bgm-audio")

        h3_dir = src_runtime.output_dir / "h3"
        h3_dir.mkdir(parents=True, exist_ok=True)
        mix_path = h3_dir / "drama3_mix_001.mp3"
        mix_path.write_bytes(b"mix-mp3-bytes")
        take_key = "a" * 32
        write_snapshot(
            mix_path,
            {
                "family": "Drama 3",
                "settings": {
                    "title": "Chapter 1",
                    "chunks": [{"take": take_key, "speaker": 0, "name": "Narrator", "text": "Once."}],
                },
            },
        )
        soundstage_visuals.write_plan(mix_path, "Editorial ink", 6, {"shots": [{"beat": "Opening"}], "script_cues": []})
        stills_folder = soundstage_visuals.stills_dir(mix_path, src_runtime.output_dir)
        stills_folder.mkdir(parents=True, exist_ok=True)
        (stills_folder / "shot1.jpg").write_bytes(b"jpeg-bytes")
        (stills_folder / ".effect-masks").mkdir(parents=True, exist_ok=True)
        (stills_folder / ".effect-masks" / "mask1.png").write_bytes(b"mask-bytes")
        (stills_folder / soundstage_visuals.STILLS_RECORD).write_text(
            json.dumps({"revision": "rev1", "source": mix_path.name, "shots": [{"image": "shot1.jpg"}]}),
            encoding="utf-8",
        )
        src_takes = takes_root(src_runtime)
        src_takes.mkdir(parents=True, exist_ok=True)
        (src_takes / f"{take_key}.wav").write_bytes(b"take-wav-bytes")

        payload = {
            "text": "[Narrator] Hello\n[Alice] Hi",
            "title": "Chapter 1",
            "shown_slots": 2,
            "shown_sound_slots": 2,
            "voice_0_preset": UPLOAD_VOICE,
            "voice_0_audio": "slot0.wav",
            "voice_1_preset": saved_speaker.key,
            "sound_0_preset": UPLOAD_SOUND,
            "sound_0_audio": "sfx0.wav",
            "sound_1_preset": saved_sound.name,
            "background_music": "bgm.mp3",
            "applied_music": {"background_music": "bgm.mp3", "music_enabled": True, "music_volume": 18},
        }
        src_store.save_soundstage_project("Episode 1", payload)
        src_store.mark_soundstage_generated("Episode 1", str(mix_path))

        archive = export_project_archive(
            "soundstage", "Episode 1", tmp_path / "episode1.zip", store=src_store, runtime=src_runtime
        )

    # Pre-seed a local speaker with the same name in target to confirm it is NOT overwritten.
    with _using_workspace_env(dst_runtime):
        existing_voice = tmp_path / "existing_alice.wav"
        existing_voice.write_bytes(b"EXISTING-DO-NOT-OVERWRITE")
        soundstage_speakers.save_speaker(
            "Alice", existing_voice, "Keep me.", dst_runtime, "Existing local voice", "StoryCast"
        )
        result = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert result["status"] == "imported"
        assert result["target_name"] == "Episode 1"

        loaded_payload, loaded_result = dst_store.soundstage_project("Episode 1")
        assert loaded_payload["text"] == payload["text"]
        assert loaded_result is not None
        dst_mix = Path(loaded_result)
        assert dst_mix.is_file() and dst_mix.read_bytes() == b"mix-mp3-bytes"
        assert snapshot_path(dst_mix).is_file()
        assert soundstage_visuals.read_plan(dst_mix)["style"] == "Editorial ink"
        dst_stills = soundstage_visuals.read_stills(dst_mix, dst_runtime.output_dir)
        assert dst_stills is not None and dst_stills["shots"][0]["image"] == "shot1.jpg"
        assert (
            soundstage_visuals.stills_dir(dst_mix, dst_runtime.output_dir) / ".effect-masks" / "mask1.png"
        ).read_bytes() == b"mask-bytes"
        assert (takes_root(dst_runtime) / f"{take_key}.wav").read_bytes() == b"take-wav-bytes"
        assert (dst_runtime.output_dir / "h3" / ".soundstage" / "clips" / "slot0.wav").read_bytes() == b"slot0-audio"
        assert (dst_runtime.output_dir / "h3" / ".soundstage" / "clips" / "bgm.mp3").read_bytes() == b"bgm-audio"
        assert soundstage_sounds.find_sound("Thunder", dst_runtime).audio.read_bytes() == b"RIFF-thunder"
        assert soundstage_speakers.load_speaker(saved_speaker.key, dst_runtime).audio.read_bytes() == b"EXISTING-DO-NOT-OVERWRITE"
        audio_records, audio_total = dst_store.catalog_page(
            kind="Audio", roots=(dst_runtime.output_dir, dst_runtime.outputs_dir)
        )
        assert audio_total == 1
        assert Path(audio_records[0]["path"]).resolve() == dst_mix.resolve()


def test_soundstage_draft_plan_and_conflict_modes(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    with _using_workspace_env(src_runtime):
        src_store.save_soundstage_project("Story", {"text": "Draft line", "shown_slots": 1})
        plan_audio = src_runtime.output_dir / ".soundstage" / "plans" / (
            hashlib.sha256(b"Story").hexdigest() + ".wav"
        )
        plan_audio.parent.mkdir(parents=True, exist_ok=True)
        soundstage_visuals.write_plan(plan_audio, "Clean line", 4, {"shots": [{"beat": "Draft shot"}], "script_cues": []})
        plan_stills = soundstage_visuals.stills_dir(plan_audio, src_runtime.output_dir)
        plan_stills.mkdir(parents=True, exist_ok=True)
        (plan_stills / "draft.jpg").write_bytes(b"draft-still")
        (plan_stills / soundstage_visuals.STILLS_RECORD).write_text(
            json.dumps({"revision": "r1", "source": plan_audio.name, "shots": [{"image": "draft.jpg"}]}),
            encoding="utf-8",
        )
        archive = export_project_archive(
            "soundstage", "Story", tmp_path / "story.zip", store=src_store, runtime=src_runtime
        )

    with _using_workspace_env(dst_runtime):
        # Pre-seed an existing generated project named "Story".
        old_mix = dst_runtime.output_dir / "h3" / "old.mp3"
        old_mix.parent.mkdir(parents=True, exist_ok=True)
        old_mix.write_bytes(b"old-mix")
        dst_store.save_soundstage_project("Story", {"text": "Old local"})
        dst_store.mark_soundstage_generated("Story", str(old_mix))

        skipped = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="skip")
        assert skipped["status"] == "skipped"
        assert dst_store.soundstage_project("Story")[0]["text"] == "Old local"

        renamed = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert renamed["status"] == "renamed"
        assert renamed["target_name"] == "Story (imported)"
        renamed_plan_audio = dst_runtime.output_dir / ".soundstage" / "plans" / (
            hashlib.sha256(b"Story (imported)").hexdigest() + ".wav"
        )
        assert soundstage_visuals.read_plan(renamed_plan_audio)["style"] == "Clean line"
        assert soundstage_visuals.read_stills(renamed_plan_audio, dst_runtime.output_dir) is not None

        overwritten = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="overwrite")
        assert overwritten["status"] == "overwritten"
        loaded_data, loaded_result = dst_store.soundstage_project("Story")
        assert loaded_data["text"] == "Draft line"
        assert loaded_result is None


def test_storyboard_roundtrip_preserves_media_takes_and_done_state(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")
    src_service = StoryboardService(src_store, lambda: src_runtime)
    dst_service = StoryboardService(dst_store, lambda: dst_runtime)

    cast_pic = tmp_path / "hero.png"
    cast_pic.write_bytes(b"hero-png")
    frame_pic = tmp_path / "first.png"
    frame_pic.write_bytes(b"first-png")

    board_id = src_service.create(
        "owner-a",
        "Space Opera",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        cast=[("Hero", cast_pic)],
    )
    board = src_service.load("owner-a", board_id)
    scene_id = board["scenes"][0]["id"]
    src_service.set_mode("owner-a", board_id, scene_id, sb_model.FRAMES)
    src_service.update_scene("owner-a", board_id, scene_id, prompt="Launch")
    src_service.set_scene_media("owner-a", board_id, scene_id, "first_image", frame_pic)
    board = src_service.load("owner-a", board_id)

    take_id = sb_model.new_id()
    prefix = src_service.take_prefix(board_id, scene_id, take_id)
    take_video = src_service.output_path(f"{prefix}.mp4")
    take_video.parent.mkdir(parents=True, exist_ok=True)
    take_video.write_bytes(b"take-video-bytes")
    write_snapshot(take_video, {"family": "MiniMax H3", "settings": {"prompt": "Launch"}})
    save_decision(take_video, {"status": DONE, "score": 91, "scores": {"fit": 91}})
    save_llm(take_video, {"summary": "The take matches the launch prompt."})
    latent_rel = f"{prefix}.safetensors"
    src_service.output_path(latent_rel).write_bytes(b"latent-bytes")
    stage_rel = f"{prefix}_stage.safetensors"
    src_service.output_path(stage_rel).write_bytes(b"stage-bytes")

    inputs = sb_model.scene_inputs(board, 0)
    src_service.record_take(
        "owner-a",
        board_id,
        scene_id,
        take_id,
        video=str(take_video),
        latents={"latent": latent_rel, "stage_latent": stage_rel, "prefix_frames": 0},
        seed=42,
        inputs=inputs,
    )
    assert sb_model.scene_states(src_service.load("owner-a", board_id)) == [sb_model.DONE]

    archive = export_project_archive(
        "storyboard", board_id, tmp_path / "board.zip", store=src_store, runtime=src_runtime
    )

    imported = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert imported["status"] == "imported"
    dst_board = dst_service.load("imported", imported["target_id"])
    assert dst_board["name"] == "Space Opera"
    assert Path(dst_board["cast"][0]["image"]).is_relative_to(dst_store.root)
    assert Path(dst_board["cast"][0]["image"]).read_bytes() == b"hero-png"
    assert Path(dst_board["scenes"][0]["first_image"]).is_relative_to(dst_runtime.output_dir)
    assert Path(dst_board["scenes"][0]["first_image"]).read_bytes() == b"first-png"

    dst_take = dst_board["takes"][take_id]
    assert Path(dst_take["video"]).is_absolute() and Path(dst_take["video"]).is_relative_to(dst_runtime.output_dir)
    assert Path(dst_take["video"]).read_bytes() == b"take-video-bytes"
    assert snapshot_path(dst_take["video"]).is_file()
    assert not Path(dst_take["latent"]).is_absolute()
    assert dst_service.output_path(dst_take["latent"]).read_bytes() == b"latent-bytes"
    assert dst_service.output_path(dst_take["stage_latent"]).read_bytes() == b"stage-bytes"
    assert sb_model.scene_states(dst_board) == [sb_model.DONE]
    shown_take = board_payload(imported["target_id"], dst_board)["scenes"][0]["takes"][0]
    assert shown_take["review"]["status"] == DONE
    assert shown_take["review"]["score"] == 91
    assert shown_take["review"]["scores"] == {"fit": 91}
    assert shown_take["llm_review"]["summary"] == "The take matches the launch prompt."

    # Rename conflict allocates a fresh board id and preserves the original.
    renamed = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert renamed["status"] == "renamed"
    assert renamed["target_id"] != imported["target_id"]
    assert renamed["target_name"] == "Space Opera (imported)"


def test_dubbing_roundtrip_and_rename_conflict(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    with _using_workspace_env(src_runtime):
        source_video = tmp_path / "clip.mp4"
        source_video.write_bytes(b"source-mp4")
        speaker_wav = tmp_path / "ref.wav"
        speaker_wav.write_bytes(b"speaker-wav")
        speaker = soundstage_speakers.save_speaker("Host", speaker_wav, "Welcome", src_runtime)

        session = dub_sessions.create(src_runtime, source_video, video=True)
        dub_out_dir = src_runtime.outputs_dir / "dubbing"
        dub_out_dir.mkdir(parents=True, exist_ok=True)
        dub_mp3 = dub_out_dir / "clip_es.mp3"
        dub_mp4 = dub_out_dir / "clip_es.mp4"
        dub_srt = dub_out_dir / "clip_es.es.srt"
        dub_mp3.write_bytes(b"dub-mp3")
        dub_mp4.write_bytes(b"dub-mp4")
        dub_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHola\n", encoding="utf-8")
        write_snapshot(dub_mp3, {"family": "Dub & Translate", "settings": {"session": session.id}})
        write_snapshot(dub_mp4, {"family": "Dub & Translate", "settings": {"session": session.id}})

        player_dir = dub_results.player_folder(dub_mp4)
        player_dir.mkdir(parents=True, exist_ok=True)
        (player_dir / "original.mp3").write_bytes(b"orig-mp3")
        dub_results.save_player(
            player_dir,
            dub_results.Player(
                video=dub_mp4,
                dub=dub_mp3,
                original=player_dir / "original.mp3",
                music=None,
                duration=2.0,
                lines=[{"source": "Hello", "translation": "Hola", "start": 0.0, "end": 1.0}],
                target_language="Spanish",
                source_language="English",
            ),
        )
        take_key = "b" * 32
        src_takes = takes_root(src_runtime)
        src_takes.mkdir(parents=True, exist_ok=True)
        (src_takes / f"{take_key}.wav").write_bytes(b"dub-take-wav")
        session.segments = [{
            "start": 0.0, "end": 1.0, "speaker": "Host", "source": "Hello", "translation": "Hola",
        }]
        session.data["pipeline"] = "Local: MOSS Transcribe + Diarize + Hy-MT"
        session.data["speaker_settings"] = {"Host": {"voice": speaker.key, "volume": 100.0}}
        session.data["last_output"] = str(dub_mp4)
        session.data["last_take_keys"] = [take_key]
        session.save()

        dubbing_projects.save(
            src_runtime,
            "Trailer Dub",
            session.id,
            source_video,
            {"target_language": "Spanish", "pipeline": session.data["pipeline"]},
        )
        archive = export_project_archive(
            "dubbing", "Trailer Dub", tmp_path / "dub.zip", store=src_store, runtime=src_runtime
        )

    with _using_workspace_env(dst_runtime):
        first = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert first["status"] == "imported"
        loaded_data, loaded_session = dubbing_projects.load(dst_runtime, "Trailer Dub")
        assert loaded_session.id != session.id
        assert loaded_session.path("source").read_bytes() == b"source-mp4"
        assert soundstage_speakers.load_speaker(speaker.key, dst_runtime).audio.read_bytes() == b"speaker-wav"
        assert (takes_root(dst_runtime) / f"{take_key}.wav").read_bytes() == b"dub-take-wav"
        saved_result = dub_results.load_result(loaded_session.data["last_output"])
        assert saved_result is not None and saved_result.video.read_bytes() == b"dub-mp4"
        assert saved_result.player is not None and saved_result.player.dub.read_bytes() == b"dub-mp3"
        roots = (dst_runtime.output_dir, dst_runtime.outputs_dir)
        videos, video_total = dst_store.catalog_page(kind="Video", roots=roots)
        audios, audio_total = dst_store.catalog_page(kind="Audio", roots=roots)
        assert video_total == 1 and Path(videos[0]["path"]).resolve() == saved_result.video.resolve()
        assert audio_total == 1 and Path(audios[0]["path"]).resolve() == saved_result.audio.resolve()

        # Rename conflict creates a new project and avoids clobbering existing dub output files.
        second = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert second["status"] == "renamed"
        assert second["target_name"] == "Trailer Dub (imported)"
        _, renamed_session = dubbing_projects.load(dst_runtime, "Trailer Dub (imported)")
        assert Path(renamed_session.data["last_output"]).name != "clip_es.mp4"
        renamed_result = dub_results.load_result(renamed_session.data["last_output"])
        assert renamed_result is not None and renamed_result.player is not None
        videos, video_total = dst_store.catalog_page(kind="Video", roots=roots)
        audios, audio_total = dst_store.catalog_page(kind="Audio", roots=roots)
        assert video_total == 2
        assert audio_total == 2


def test_remake_roundtrip_and_conflict_modes(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    src_projects = RemakeProjects(src_runtime.output_dir)
    src_video = tmp_path / "dance.mp4"
    src_video.write_bytes(b"dance-mp4")
    pic = tmp_path / "char.png"
    pic.write_bytes(b"char-png")

    key = "a1b2c3d4e5f607080910"
    project = src_projects.create(
        "owner-a",
        key,
        str(src_video),
        {"name": "Dance Clip", "start": 0.0, "frames": 81, "width": 832, "height": 480, "mix": 0},
        [{"render": [0, 81], "own": [0, 81], "hold": 0}],
    )
    stored_pic = Path(project["folder"]) / "pictures" / "char.png"
    stored_pic.write_bytes(b"char-png")
    take_file = Path(project["folder"]) / "w01_take.mp4"
    take_file.write_bytes(b"remake-take")
    write_snapshot(take_file, {"family": "Viggle Remake", "settings": {"mode": "Swap"}})
    src_projects.edit(
        project,
        lambda current: current["windows"][0].update(
            pictures=[str(stored_pic)], pins=[0], prompt="Spin", take=str(take_file), state="done"
        ),
    )

    archive = export_project_archive(
        "remake", key, tmp_path / "remake.zip", store=src_store, runtime=src_runtime
    )

    imported = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert imported["status"] == "imported"
    dst_projects = RemakeProjects(dst_runtime.output_dir)
    loaded = dst_projects.load(None, key)
    assert loaded is not None
    assert Path(loaded["source"]).is_relative_to(Path(loaded["folder"]))
    assert Path(loaded["source"]).read_bytes() == b"dance-mp4"
    assert Path(loaded["windows"][0]["pictures"][0]).read_bytes() == b"char-png"
    assert Path(loaded["windows"][0]["take"]).read_bytes() == b"remake-take"
    assert snapshot_path(loaded["windows"][0]["take"]).is_file()

    renamed = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert renamed["status"] == "renamed"
    assert renamed["target_id"] != key
    assert renamed["target_name"] == "Dance Clip (imported)"


@pytest.mark.parametrize("kind, metadata", [
    ("remake", {"key": "subfolder/key"}),
    ("dubbing", {"last_output_name": "movie.mp4", "last_output_stem": "other"}),
    ("dubbing", {"last_output_name": "subfolder/movie.mp4"}),
])
def test_import_rejects_invalid_project_identifiers(tmp_path, kind, metadata):
    runtime, store = _make_workspace(tmp_path / "target")
    archive = tmp_path / "invalid.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"schema_version": 1, "kind": kind, "id": "test"}))
        zf.writestr("project.json", json.dumps(metadata))
    with pytest.raises(H3Error, match="Invalid|Unsafe|Inconsistent"):
        import_project_archive(archive, store=store, runtime=runtime)


def test_archive_security_rejects_traversal_and_symlinks(tmp_path: Path):
    runtime, store = _make_workspace(tmp_path / "target")

    bad_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(bad_zip, "w") as archive:
        archive.writestr("../escape.txt", b"bad")
    with pytest.raises(H3Error, match="Unsafe archive"):
        import_project_archive(bad_zip, store=store, runtime=runtime)

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as archive:
        info = zipfile.ZipInfo("clips/link.wav")
        info.external_attr = (0o120777 << 16)
        archive.writestr(info, b"/etc/passwd")
    with pytest.raises(H3Error, match="Unsafe archive"):
        import_project_archive(symlink_zip, store=store, runtime=runtime)


def test_end_to_end_http_transfer_with_auth_and_workshop_commit(tmp_path: Path, monkeypatch):
    src_runtime, src_store = _make_workspace(tmp_path / "workshop")
    dst_runtime, dst_store = _make_workspace(tmp_path / "studio")

    with _using_workspace_env(src_runtime):
        src_store.save_soundstage_project("Remote Script", {"text": "[Host] Line one", "title": "Remote"})
        board_service = StoryboardService(src_store, lambda: src_runtime)
        board_id = board_service.create(
            "workshop-owner",
            "Remote Board",
            sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        )

        # Remote Workshop app protected by Modal Proxy Auth headers.
        remote_app = FastAPI()

        @remote_app.middleware("http")
        async def require_modal_auth(request: Request, call_next):
            if request.headers.get("Modal-Key") != "mk" or request.headers.get("Modal-Secret") != "ms":
                return JSONResponse({"detail": "Unauthorized"}, status_code=403)
            return await call_next(request)

        monkeypatch.setenv("H3_CPU_ONLY", "1")
        install_project_transfer_routes(remote_app, store=src_store, runtime_config=lambda: src_runtime)

        # Target Studio app with on_imported callback tracking commit.
        commit_mock = Mock()
        local_app = FastAPI()
        install_project_transfer_routes(
            local_app, store=dst_store, runtime_config=lambda: dst_runtime, on_imported=commit_mock
        )

        with _serve_fastapi(remote_app) as remote_url, _serve_fastapi(local_app) as local_url:
            with pytest.raises(H3Error, match="Authentication failed"):
                fetch_remote_projects(remote_url)

            listing = fetch_remote_projects(
                f"{remote_url}/soundstage/", headers=build_auth_headers("mk", "ms")
            )
            assert listing["app"] == "Prism Workshop"
            assert listing["schema_version"] == TRANSFER_SCHEMA_VERSION
            assert {(p["kind"], p["id"]) for p in listing["projects"]} == {
                ("soundstage", "Remote Script"),
                ("storyboard", board_id),
            }

            with _using_workspace_env(dst_runtime):
                resp = httpx.post(
                    f"{local_url}/api/projects/transfer/import",
                    json={
                        "url": f"{remote_url}/dubbing",
                        "items": [
                            {"kind": "soundstage", "id": "Remote Script"},
                            {"kind": "storyboard", "id": board_id},
                        ],
                        "conflict": "rename",
                        "modal_key": "mk",
                        "modal_secret": "ms",
                    },
                    timeout=30.0,
                )
                assert resp.status_code == 200
                results = resp.json()["results"]
                assert [r["status"] for r in results] == ["imported", "imported"]
                commit_mock.assert_called_once()
                assert dst_store.soundstage_project("Remote Script")[0]["title"] == "Remote"
                assert dst_store.storyboard(None, board_id)["name"] == "Remote Board"


def test_workshop_ui_wires_transfer_routes_and_volume_commit(tmp_path: Path, monkeypatch):
    import h3_workshop as workshop_module
    from h3_app import media_catalog
    from h3_app.jobs import JOBS
    from h3_ui import application as studio_app

    previous_catalog = media_catalog.get_media_catalog()
    previous_store = JOBS.store
    runtime, store = _make_workspace(tmp_path / "ws")
    volume = Mock()
    manager = workshop_module.ModelManager(tmp_path / "ws", volume)
    with monkeypatch.context() as m:
        m.setenv("H3_CPU_ONLY", "1")
        ui = workshop_module.build_ui(manager, (runtime, store))
    try:
        installers = getattr(ui, "h3_routes", ())
        transfer_installer = next(
            fn for fn in installers if getattr(fn, "func", None) is install_project_transfer_routes
        )
        assert transfer_installer.keywords["on_imported"] == volume.commit
        labels = {c.get("props", {}).get("label") for c in ui.get_config_file()["components"]}
        assert "Remote Studio or Workshop URL" in labels
        assert "Local project" in labels
    finally:
        ui.close()
        media_catalog._CATALOG = previous_catalog
        JOBS.store = previous_store
        studio_app.set_runtime_override(None)


def test_gradio_mounted_server_serves_transfer_routes_and_ui_callbacks(tmp_path: Path, monkeypatch):
    import gradio as gr
    from h3_app import media_catalog
    from h3_app.catalog import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, LTX25_WORKFLOWS, VIDEO_EXTENSIONS
    from h3_app.jobs import JOBS
    from h3_app.server import ServerConfig, build_server
    from h3_ui import application as studio_app
    from h3_ui.project_transfer import build_project_import_view

    src_runtime, src_store = _make_workspace(tmp_path / "studio_src")
    dst_runtime, dst_store = _make_workspace(tmp_path / "workshop_dst")

    previous_catalog = media_catalog.get_media_catalog()
    previous_store = JOBS.store
    try:
        with _using_workspace_env(src_runtime):
            src_store.save_soundstage_project("From Studio", {"text": "[Host] Hello from Studio", "title": "Studio"})

            JOBS.configure(src_store)
            with gr.Blocks() as remote_demo:
                gr.Markdown("Studio")
            remote_demo.h3_routes = (
                lambda app: install_project_transfer_routes(
                    app, store=src_store, runtime_config=lambda: src_runtime
                ),
            )
            monkeypatch.delenv("H3_CPU_ONLY", raising=False)
            remote_asgi = build_server(
                remote_demo,
                [str(src_runtime.output_dir), str(src_runtime.outputs_dir)],
                ServerConfig(
                    src_runtime.comfy_url,
                    src_runtime.output_dir,
                    src_runtime.outputs_dir,
                    LTX25_WORKFLOWS,
                    src_runtime.workflow_dir,
                    VIDEO_EXTENSIONS,
                    IMAGE_EXTENSIONS,
                    AUDIO_EXTENSIONS,
                    "",
                ),
            )

            with _serve_fastapi(remote_asgi) as remote_url:
                commit_mock = Mock()
                with gr.Blocks() as local_demo:
                    with gr.Column() as system_col:
                        build_project_import_view(
                            system_col,
                            store=dst_store,
                            runtime_config=lambda: dst_runtime,
                            on_imported=commit_mock,
                        )
                config = local_demo.get_config_file()
                def button_fn(label: str):
                    for dep in config["dependencies"]:
                        for target in dep.get("targets", []):
                            cid = target[0] if isinstance(target, (list, tuple)) else target
                            block = local_demo.blocks.get(cid)
                            if getattr(block, "value", None) == label:
                                return local_demo.fns[dep["id"]].fn
                    raise AssertionError(f"Missing button dependency for {label!r}")

                load_fn = button_fn("Load projects")
                select_all_fn = button_fn("Select all")
                import_fn = button_fn("Import selected projects")

                proj_update, choices, status = load_fn(remote_url, "", "")
                assert "Prism Studio" in status
                assert len(choices) == 1
                selected = select_all_fn(choices)
                assert len(selected) == 1

                with _using_workspace_env(dst_runtime):
                    import_status = import_fn(remote_url, "", "", selected, "rename")
                    assert "1 imported" in import_status
                    commit_mock.assert_called_once()
                    assert dst_store.soundstage_project("From Studio")[0]["title"] == "Studio"
                local_demo.close()
            remote_demo.close()
    finally:
        media_catalog._CATALOG = previous_catalog
        JOBS.store = previous_store
        studio_app.set_runtime_override(None)


def test_soundstage_transfer_preserves_sam_segments_across_drama3_and_legacy_manifest_keys(tmp_path: Path):
    from PIL import Image

    from h3_app.soundstage.visuals import FPS, Shot
    from h3_ui.soundstage import effect_regions, effects_pass

    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    with _using_workspace_env(src_runtime):
        drama3_dir = src_runtime.output_dir / "drama3"
        drama3_dir.mkdir(parents=True, exist_ok=True)
        mix_path = drama3_dir / "sam_story_20261123.mp3"
        mix_path.write_bytes(b"drama3-mix-bytes")
        write_snapshot(
            mix_path,
            {"family": "Drama 3", "settings": {"title": "SAM Story", "duration": 4.0, "chunks": [], "sounds": []}},
        )

        soundstage_visuals.write_plan(
            mix_path,
            soundstage_visuals.STYLE_PRESETS[soundstage_visuals.DEFAULT_STYLE],
            1,
            {
                "characters": {"elena": "Elena, a woman in a navy coat"},
                "shots": [
                    {
                        "id": "shot_1",
                        "start": 0,
                        "transition": "cut",
                        "beat": "Window",
                        "references": ["elena"],
                        "prompt": "Elena stands by the window.",
                        "effects": [],
                    }
                ],
                "script_cues": [],
            },
        )
        still_src = tmp_path / "shot1.png"
        Image.new("RGB", (64, 36), "teal").save(still_src)
        shots = [Shot(0, 4 * FPS, False, "Elena stands by the window.", "Window", id="shot_1")]
        soundstage_visuals.keep_stills(mix_path, src_runtime.output_dir, shots, [still_src], {}, total_frames=4 * FPS)
        stills_folder = soundstage_visuals.stills_dir(mix_path, src_runtime.output_dir)
        image_name = soundstage_visuals.read_stills(mix_path, src_runtime.output_dir)["shots"][0]["image"]

        mask_dir = stills_folder / ".effect-masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_name = f"{image_name}.{'b' * 32}.region_1.png"
        Image.new("RGBA", (64, 36), (255, 255, 255, 200)).save(mask_dir / mask_name)
        legacy_regions = [
            {"id": "region_1", "label": "window", "mask": mask_name, "box": [0.1, 0.1, 0.8, 0.8]},
        ]
        (mask_dir / f"{image_name}.0123456789abcdef.json").write_text(
            json.dumps(legacy_regions), encoding="utf-8"
        )

        subjects = [{"key": "elena", "kind": "characters", "anchor": "Elena, a woman in a navy coat"}]
        rows = [
            {
                "shot_id": "shot_1",
                "index": 0,
                "image_file": image_name,
                "start": 0.0,
                "end": 4.0,
                "beat": "Window",
                "prompt": "Elena stands by the window.",
                "subjects": ["elena"],
                "effects": [],
            }
        ]
        expected_labels = effect_regions.concepts(rows[0], {s["key"]: s for s in subjects})
        canonical_manifest_name = effect_regions.manifest_path(stills_folder, image_name, expected_labels).name

        effect_stack = [{"preset": "rain", "mode": "inside", "region_id": "region_1"}]
        payload = {
            "text": "[Elena] Look at the storm.",
            "title": "SAM Story",
            "shown_slots": 1,
            "video_effect_stacks": {"shot_1": {"image": image_name, "effects": effect_stack}},
        }
        src_store.save_soundstage_project("SAM Story", payload)
        # Store a stale directory prefix to verify export resolves mix files moved into output/drama3.
        src_store.mark_soundstage_generated("SAM Story", str(tmp_path / "relocated" / "drama3" / mix_path.name))

        archive = export_project_archive(
            "soundstage", "SAM Story", tmp_path / "sam_story.zip", store=src_store, runtime=src_runtime
        )
        with zipfile.ZipFile(archive, "r") as zf:
            assert f"stills/.effect-masks/{canonical_manifest_name}" in zf.namelist()

    with _using_workspace_env(dst_runtime):
        result = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert result["status"] == "imported"
        loaded_payload, loaded_result = dst_store.soundstage_project("SAM Story")
        assert loaded_result is not None
        dst_mix = Path(loaded_result)
        assert dst_mix.is_file() and dst_mix.read_bytes() == b"drama3-mix-bytes"
        dst_stills_dir = soundstage_visuals.stills_dir(dst_mix, dst_runtime.output_dir)
        assert (dst_stills_dir / ".effect-masks" / canonical_manifest_name).is_file()

        items = effects_pass.inventory(dst_mix, dst_runtime.output_dir, rows, subjects, loaded_payload)
        assert len(items) == 1
        assert items[0]["regions"] == legacy_regions
        assert items[0]["applied"] == effect_stack

        public = effects_pass.public_pass("SAM Story", items, [], loaded_payload)
        shot = public["shots"][0]
        assert shot["segmented"] is True
        assert [r["id"] for r in shot["regions"]] == ["region_1"]
        assert shot["effects"] == effect_stack

        # Pre-create a conflicting drama3 mix on target to ensure conflict="rename" avoids colliding stems/stills.
        dst_drama3 = dst_runtime.output_dir / "drama3"
        dst_drama3.mkdir(parents=True, exist_ok=True)
        (dst_drama3 / mix_path.name).write_bytes(b"existing-drama3-mix")
        dst_mix.unlink()
        dst_stills = soundstage_visuals.stills_dir(dst_mix, dst_runtime.output_dir)
        assert dst_stills.is_dir()

        renamed = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert renamed["status"] == "renamed"
        _, renamed_result = dst_store.soundstage_project(renamed["target_name"])
        assert Path(renamed_result).name == "sam_story_20261123_imported.mp3"


def test_local_project_rename_and_delete_all_four_kinds(tmp_path: Path):
    from h3_app.project_transfer import _soundstage_plan_audio

    runtime, store = _make_workspace(tmp_path / "workspace")
    with _using_workspace_env(runtime):
        # 1. Soundstage (with draft plan & stills + duplicate guard)
        store.save_soundstage_project("SS One", {"text": "[Host] Hello", "title": "One"})
        store.save_soundstage_project("SS Two", {"text": "[Host] Two", "title": "Two"})
        old_plan_audio = _soundstage_plan_audio(runtime, "SS One")
        old_plan_audio.parent.mkdir(parents=True, exist_ok=True)
        soundstage_visuals.write_plan(old_plan_audio, "Editorial ink", 2, {"shots": [], "script_cues": []})
        old_stills = soundstage_visuals.stills_dir(old_plan_audio, runtime.output_dir)
        old_stills.mkdir(parents=True, exist_ok=True)
        (old_stills / "shot1.jpg").write_bytes(b"jpg-bytes")
        (old_stills / soundstage_visuals.STILLS_RECORD).write_text(
            json.dumps({"revision": "rev1", "source": old_plan_audio.name, "shots": [{"image": "shot1.jpg"}]}),
            encoding="utf-8",
        )

        with pytest.raises(H3Error, match="already exists"):
            rename_local_project("soundstage", "SS One", "SS Two", store=store, runtime=runtime)
        with pytest.raises(H3Error, match="Enter a project name"):
            rename_local_project("soundstage", "SS One", "   ", store=store, runtime=runtime)

        ss_ren = rename_local_project("soundstage", "SS One", "SS Renamed", store=store, runtime=runtime)
        assert ss_ren["id"] == "SS Renamed"
        new_plan_audio = _soundstage_plan_audio(runtime, "SS Renamed")
        assert soundstage_visuals.plan_path(new_plan_audio).is_file()
        assert not soundstage_visuals.plan_path(old_plan_audio).exists()
        assert not old_stills.exists()
        stills_rec = json.loads(
            (soundstage_visuals.stills_dir(new_plan_audio, runtime.output_dir) / soundstage_visuals.STILLS_RECORD).read_text(
                encoding="utf-8"
            )
        )
        assert stills_rec["source"] == new_plan_audio.name

        delete_local_project("soundstage", "SS Renamed", store=store, runtime=runtime)
        with pytest.raises(ValueError):
            store.soundstage_project("SS Renamed")
        assert not soundstage_visuals.plan_path(new_plan_audio).exists()
        assert not soundstage_visuals.stills_dir(new_plan_audio, runtime.output_dir).exists()

        # 2. Storyboard
        board_service = StoryboardService(store, lambda: runtime)
        board_id = board_service.create(
            "owner-1",
            "Board One",
            sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        )
        cast_dir = store.root / "storyboards" / board_id / "cast"
        cast_dir.mkdir(parents=True, exist_ok=True)
        (cast_dir / "hero.png").write_bytes(b"png")

        sb_ren = rename_local_project("storyboard", board_id, "Board Renamed", store=store, runtime=runtime)
        assert sb_ren["name"] == "Board Renamed"
        assert store.storyboard(None, board_id)["name"] == "Board Renamed"

        delete_local_project("storyboard", board_id, store=store, runtime=runtime)
        assert not (store.root / "storyboards" / board_id).exists()
        with pytest.raises(ValueError):
            store.storyboard(None, board_id)

        # 3. Dubbing (with revision dir + duplicate guard)
        dub_src = tmp_path / "dub.wav"
        dub_src.write_bytes(b"RIFF-dub")
        sess = dubbing_projects.save(runtime, "Dub One", None, str(dub_src), {"target_language": "English"})
        dubbing_projects.save(runtime, "Dub Two", None, str(dub_src), {"target_language": "Japanese"})
        dub_path = dubbing_projects._path(runtime, "Dub One")
        rev_dir = dub_path.with_suffix("")
        rev_dir.mkdir(parents=True, exist_ok=True)
        (rev_dir / "rev.json").write_text("{}", encoding="utf-8")

        with pytest.raises(H3Error, match="already exists"):
            rename_local_project("dubbing", "Dub One", "Dub Two", store=store, runtime=runtime)

        dub_ren = rename_local_project("dubbing", "Dub One", "Dub Renamed", store=store, runtime=runtime)
        assert dub_ren["id"] == "Dub Renamed"
        assert not dub_path.exists()
        assert not rev_dir.exists()
        new_dub_path = dubbing_projects._path(runtime, "Dub Renamed")
        assert (new_dub_path.with_suffix("") / "rev.json").is_file()
        assert dubbing_projects.load(runtime, "Dub Renamed")[1].id == sess.id

        delete_local_project("dubbing", "Dub Renamed", store=store, runtime=runtime)
        assert "Dub Renamed" not in dubbing_projects.names(runtime)
        assert not new_dub_path.exists()
        assert not new_dub_path.with_suffix("").exists()

        # 4. Remake
        remake_src = tmp_path / "clip.mp4"
        remake_src.write_bytes(b"mp4-source")
        remake_projects = RemakeProjects(runtime.output_dir)
        created = remake_projects.create(
            "owner-1",
            "remake_key_1",
            str(remake_src),
            {"name": "Remake One"},
            [{"render": (0, 24)}],
        )
        rm_ren = rename_local_project("remake", "remake_key_1", "Remake Renamed", store=store, runtime=runtime)
        assert rm_ren["name"] == "Remake Renamed"
        assert remake_projects.load(None, "remake_key_1")["name"] == "Remake Renamed"

        delete_local_project("remake", "remake_key_1", store=store, runtime=runtime)
        assert remake_projects.load(None, "remake_key_1") is None
        assert not Path(created["folder"]).exists()


def test_local_project_manage_routes_and_ui_callbacks(tmp_path: Path):
    import gradio as gr
    from fastapi.testclient import TestClient

    from h3_ui.project_transfer import build_project_manage_view

    runtime, store = _make_workspace(tmp_path / "manage_ws")
    with _using_workspace_env(runtime):
        store.save_soundstage_project("Alpha Stage", {"text": "[Host] Hi", "title": "Alpha"})
        board_id = StoryboardService(store, lambda: runtime).create(
            "owner-1",
            "Beta Board",
            sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        )
        dub_src = tmp_path / "dub.wav"
        dub_src.write_bytes(b"RIFF-dub")
        dubbing_projects.save(runtime, "Gamma Dub", None, str(dub_src), {"target_language": "English"})

        changed_mock = Mock()
        app = FastAPI()
        install_project_transfer_routes(
            app, store=store, runtime_config=lambda: runtime, on_imported=changed_mock
        )
        client = TestClient(app)

        resp = client.post(
            "/api/projects/manage/rename",
            json={"kind": "storyboard", "id": board_id, "name": "Beta Board Renamed"},
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "Beta Board Renamed"
        assert store.storyboard(None, board_id)["name"] == "Beta Board Renamed"
        assert changed_mock.call_count == 1

        resp = client.post(
            "/api/projects/manage/delete",
            json={"kind": "storyboard", "id": board_id},
        )
        assert resp.status_code == 200
        assert changed_mock.call_count == 2

        missing = client.post(
            "/api/projects/manage/delete",
            json={"kind": "storyboard", "id": board_id},
        )
        assert missing.status_code == 404

        with gr.Blocks() as demo:
            with gr.Column() as system_col:
                build_project_manage_view(
                    system_col,
                    store=store,
                    runtime_config=lambda: runtime,
                    on_changed=changed_mock,
                )
        config = demo.get_config_file()

        def callback_for(*, label: str | None = None, value: str | None = None):
            for dep in config["dependencies"]:
                for target in dep.get("targets", []):
                    cid = target[0] if isinstance(target, (list, tuple)) else target
                    block = demo.blocks.get(cid)
                    if label is not None and getattr(block, "label", None) == label:
                        return demo.fns[dep["id"]].fn
                    if value is not None and getattr(block, "value", None) == value:
                        return demo.fns[dep["id"]].fn
            raise AssertionError(f"Missing callback for label={label!r}, value={value!r}")

        filter_fn = callback_for(label="Project type")
        select_fn = callback_for(label="Local project")
        refresh_fn = callback_for(value="Refresh list")
        rename_fn = callback_for(value="Rename project")
        delete_fn = callback_for(value="Remove project")

        drop_u, dub_name, names_map, msg = filter_fn("dubbing", None)
        assert dub_name == "Gamma Dub"
        assert "Showing 1 project" in msg
        dub_key = drop_u["value"]
        assert select_fn(dub_key, names_map) == "Gamma Dub"

        drop_u, renamed_name, names_map, msg = rename_fn("dubbing", dub_key, "Gamma Dub v2", names_map)
        assert renamed_name == "Gamma Dub v2"
        assert 'Renamed Dubbing "Gamma Dub" to "Gamma Dub v2"' in msg
        assert changed_mock.call_count == 3

        drop_u, after_del_name, names_map, msg = delete_fn("dubbing", drop_u["value"], names_map)
        assert drop_u["value"] is None
        assert after_del_name == ""
        assert 'Removed Dubbing "Gamma Dub v2"' in msg
        assert changed_mock.call_count == 4

        drop_u, rem_name, names_map, msg = refresh_fn("all", None)
        assert rem_name == "Alpha Stage"
        assert len(list_local_projects(store, runtime)) == 1
        demo.close()


def test_dubbing_transfer_preserves_lipsync_plan_overrides_and_takes(tmp_path: Path, monkeypatch):
    from h3_app.dubbing.lip_sync import (
        PLAN_FILE,
        REPORT_FILE,
        TAKES_DIR,
        WINDOW_CACHE_DIR,
        build_lip_sync_plan_payload,
        lip_sync_take_preview_path,
        load_lip_sync_plan,
        load_lip_sync_takes,
        load_manual_overrides,
        save_lip_sync_takes,
        save_manual_overrides,
    )
    from h3_app.dubbing.lip_sync_match import (
        FaceTrack,
        Shot,
        ShotSpeakerAssignment,
        SourceScan,
        TrackObservation,
        video_fingerprint,
    )

    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    with _using_workspace_env(src_runtime):
        source_video = tmp_path / "talk.mp4"
        source_video.write_bytes(b"source-talk-mp4")
        session = dub_sessions.create(src_runtime, source_video, video=True)
        (session.root / "vocals.wav").write_bytes(b"RIFF-vocals-wav")
        (session.root / "takes").mkdir(parents=True, exist_ok=True)
        (session.root / "takes" / "0.wav").write_bytes(b"RIFF-take-wav")
        # Regenerable caches and transient intermediates must not bloat transfers.
        (session.root / "timed").mkdir(parents=True, exist_ok=True)
        (session.root / "timed" / "0.wav").write_bytes(b"RIFF-timed-cache")
        (session.root / "speech-16k.wav").write_bytes(b"RIFF-temp-16k")
        (session.root / "speech.wav").write_bytes(b"RIFF-temp-speech")
        (session.root / "mix.wav").write_bytes(b"RIFF-temp-mix")

        dub_out_dir = src_runtime.outputs_dir / "dubbing"
        dub_out_dir.mkdir(parents=True, exist_ok=True)
        dub_mp3 = dub_out_dir / "talk_zh.mp3"
        dub_mp4 = dub_out_dir / "talk_zh.mp4"
        dub_lipsync = dub_out_dir / "talk_zh.lipsync.mp4"
        dub_mp3.write_bytes(b"dub-mp3-bytes")
        dub_mp4.write_bytes(b"dub-mp4-video-bytes-for-fingerprint")
        dub_lipsync.write_bytes(b"dub-lipsync-video-bytes")
        for media_file in (dub_mp3, dub_mp4, dub_lipsync):
            write_snapshot(media_file, {"family": "Dub & Translate", "settings": {"session": session.id}})

        player_dir = dub_results.player_folder(dub_mp4)
        player_dir.mkdir(parents=True, exist_ok=True)
        (player_dir / "original.mp3").write_bytes(b"orig-mp3")
        lines = [{"speaker": "Host", "start": 0.0, "end": 1.2, "source": "Hello", "translation": "你好"}]
        spoken = {"0": [0.0, 1.2]}
        (player_dir / "alignment.json").write_text(json.dumps({"lines": lines, "spoken": spoken}), encoding="utf-8")
        (player_dir / "alignment.npz").write_bytes(b"npz-clips")
        dub_results.save_player(
            player_dir,
            dub_results.Player(
                video=dub_mp4,
                dub=dub_mp3,
                original=player_dir / "original.mp3",
                music=None,
                duration=2.0,
                lines=[{"source": "Hello", "translation": "你好", "start": 0.0, "end": 1.2}],
                target_language="Chinese",
                source_language="English",
            ),
        )
        track = FaceTrack(7, 0, 0.0, 1.2, (TrackObservation(0.6, (0.2, 0.2, 0.3, 0.4), 0.9),))
        scan = SourceScan("src-fp", 2.0, 640, 360, 24.0, (), (Shot(0, 0.0, 2.0, (track,)),), "yolo-mediapipe")
        assignments = {(0, "Host"): ShotSpeakerAssignment(0, "Host", "manual", 7, (0.35, 0.4), 0.6, "manual", 1.0)}
        plan = build_lip_sync_plan_payload(
            dub=dub_mp4, scan=scan, lines=lines, spoken=spoken, assignments=assignments, windows=[]
        )
        (player_dir / PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
        save_manual_overrides(dub_mp4, {(0, "Host"): 7})
        (player_dir / REPORT_FILE).write_text(
            json.dumps({"output": dub_lipsync.name, "total_windows": 1, "backend": "yolo-mediapipe"}),
            encoding="utf-8",
        )
        (player_dir / WINDOW_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        (player_dir / WINDOW_CACHE_DIR / "win_cached.mp4").write_bytes(b"cached-window-mp4")

        session.segments = lines
        session.data["last_output"] = str(dub_mp4)
        session.save()
        dubbing_projects.save(src_runtime, "Talk Dub", session.id, source_video, {"target_language": "Chinese"})
        stamp_before_takes = project_export_stamp("dubbing", "Talk Dub", store=src_store, runtime=src_runtime)
        (player_dir / TAKES_DIR).mkdir()
        takes = []
        for number in (1, 2):
            cache_name = f"win_take_{number}.mp4"
            preview_name = f"preview_{number}.mp4"
            (player_dir / WINDOW_CACHE_DIR / cache_name).write_bytes(f"rendered window {number}".encode())
            (player_dir / TAKES_DIR / preview_name).write_bytes(f"rendered preview {number}".encode())
            takes.append({
                "id": f"t{number}", "number": number, "preview_file": preview_name,
                "windows": [{"cache_file": cache_name}],
            })
        save_lip_sync_takes(dub_mp4, {
            "dub": dub_mp4.name,
            "dub_fingerprint": video_fingerprint(dub_mp4),
            "shots": {"0:Host": {"active_take_id": "t2", "takes": takes}},
            "assembled": {"output": dub_lipsync.name, "shot_takes": {"0:Host": "t2"}},
        })
        assert project_export_stamp("dubbing", "Talk Dub", store=src_store, runtime=src_runtime) != stamp_before_takes
        archive = export_project_archive("dubbing", "Talk Dub", tmp_path / "talk_dub.zip", store=src_store, runtime=src_runtime)

    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        assert f"result/{dub_lipsync.name}" in names
        assert f"result_player/{PLAN_FILE}" in names
        assert f"result_player/{REPORT_FILE}" in names
        assert f"result_player/{WINDOW_CACHE_DIR}/win_cached.mp4" not in names
        for number in (1, 2):
            assert f"result_player/{WINDOW_CACHE_DIR}/win_take_{number}.mp4" in names
        assert "session/vocals.wav" in names
        assert "session/takes/0.wav" in names
        assert "session/timed/0.wav" not in names
        assert "session/speech-16k.wav" not in names
        assert "session/speech.wav" not in names
        assert "session/mix.wav" not in names
        assert zf.getinfo("session/vocals.wav").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("session/takes/0.wav").compress_type == zipfile.ZIP_STORED

    with _using_workspace_env(dst_runtime):
        first = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert first["status"] == "imported"
        _, imported_session = dubbing_projects.load(dst_runtime, "Talk Dub")
        imported_dub = Path(imported_session.data["last_output"])
        assert imported_dub.read_bytes() == dub_mp4.read_bytes()
        assert imported_dub.with_name(dub_lipsync.name).read_bytes() == dub_lipsync.read_bytes()
        # Simulate mtime drift on destination filesystem; fingerprint still matches.
        orig_stat = imported_dub.stat()
        os.utime(imported_dub, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 5_000_000_000))
        loaded_plan = load_lip_sync_plan(imported_dub)
        assert loaded_plan is not None
        assert loaded_plan["video"] == imported_dub.name
        assert loaded_plan["video_fingerprint"] == video_fingerprint(imported_dub)
        assert loaded_plan["assignments"][0]["track_id"] == 7
        assert load_manual_overrides(imported_dub) == {(0, "Host"): 7}
        imported_takes = load_lip_sync_takes(imported_dub)
        assert imported_takes["shots"]["0:Host"]["active_take_id"] == "t2"
        assert imported_takes["shots"]["0:Host"]["takes"] == takes
        assert lip_sync_take_preview_path(imported_dub, "0:Host", "t1").read_bytes() == b"rendered preview 1"

        roots = (dst_runtime.output_dir, dst_runtime.outputs_dir)
        videos, video_total = dst_store.catalog_page(kind="Video", roots=roots)
        audios, audio_total = dst_store.catalog_page(kind="Audio", roots=roots)
        assert video_total == 2 and audio_total == 1
        assert {Path(row["path"]).name for row in videos} == {imported_dub.name, f"{imported_dub.stem}.lipsync.mp4"}

        # Conflict rename updates plan video target and report output filename.
        unrelated_assembly = imported_dub.with_name(f"{imported_dub.stem}_imported.lipsync.mp4")
        unrelated_assembly.write_bytes(b"other project's assembled video")
        second = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert second["status"] == "renamed"
        _, renamed_session = dubbing_projects.load(dst_runtime, second["target_name"])
        renamed_dub = Path(renamed_session.data["last_output"])
        assert renamed_dub.name != imported_dub.name
        assert unrelated_assembly.read_bytes() == b"other project's assembled video"
        assert renamed_dub.read_bytes() == dub_mp4.read_bytes()
        assert renamed_dub.with_name(f"{renamed_dub.stem}.lipsync.mp4").read_bytes() == dub_lipsync.read_bytes()
        renamed_plan = load_lip_sync_plan(renamed_dub)
        assert renamed_plan is not None and renamed_plan["video"] == renamed_dub.name
        renamed_report = json.loads((dub_results.player_folder(renamed_dub) / REPORT_FILE).read_text(encoding="utf-8"))
        assert renamed_report["output"] == f"{renamed_dub.stem}.lipsync.mp4"
        renamed_takes = load_lip_sync_takes(renamed_dub)
        assert renamed_takes["shots"]["0:Host"] == imported_takes["shots"]["0:Host"]
        assert renamed_takes["assembled"]["output"] == f"{renamed_dub.stem}.lipsync.mp4"
        assert lip_sync_take_preview_path(renamed_dub, "0:Host", "t2").read_bytes() == b"rendered preview 2"

    with _using_workspace_env(src_runtime):
        dub_mp4.write_bytes(b"replacement video with a different fingerprint")
        export_project_archive("dubbing", "Talk Dub", archive, store=src_store, runtime=src_runtime)
    with _using_workspace_env(dst_runtime):
        stale_subtitle = imported_dub.with_suffix(".obsolete.srt")
        stale_subtitle.touch()
        cached_audio = imported_session.root / "timed" / "0.wav"
        cached_audio.parent.mkdir(exist_ok=True)
        cached_audio.write_bytes(b"stretched take")
        import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="overwrite")
        assert load_lip_sync_plan(imported_dub) is None
        assert load_lip_sync_takes(imported_dub)["shots"] == {}
        assert cached_audio.read_bytes() == b"stretched take"
        assert not stale_subtitle.exists()

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_app.jobs import JOBS
    from h3_app.workspace_store import install_owner_cookie
    from h3_ui.dubbing.handlers import DubbingHandlers, DubbingServices
    from h3_ui.dubbing.page import install_dubbing_page

    with _using_workspace_env(src_runtime):
        dub_mp3.unlink()
        dub_mp4.unlink()
        dub_lipsync.write_bytes(b"standalone assembled video")
        archive = export_project_archive("dubbing", "Talk Dub", archive, store=src_store, runtime=src_runtime)
        with zipfile.ZipFile(archive) as zf:
            assert zf.read(f"result/{dub_lipsync.name}") == b"standalone assembled video"
            assert f"result/{dub_mp4.name}" not in zf.namelist()

    with _using_workspace_env(dst_runtime):
        import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="overwrite")
        assert imported_dub.with_name(dub_lipsync.name).read_bytes() == b"standalone assembled video"

        standalone = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        monkeypatch.setattr(JOBS, "store", dst_store)
        app = FastAPI()
        install_owner_cookie(app, dst_store)
        install_dubbing_page(app, DubbingHandlers(DubbingServices(lambda: dst_runtime, None, lambda _mode: [], gpu=False)))
        client = TestClient(app)
        payload = client.post("/dubbing/api/project/load", json={"name": standalone["target_name"]}).json()
        assert "session" in payload, payload
        result = payload["session"]["result"]
        assert result["lip_sync"]["video"] is None
        assert not result["has_video_player"]
        lip_sync = result["lip_sync"]["output"]
        assert client.get(lip_sync["inline_url"]).content == b"standalone assembled video"
        assert client.get(lip_sync["url"]).content == b"standalone assembled video"


def test_storyboard_references_cast_and_media_scenes_stay_done_after_transfer(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")
    src_service = StoryboardService(src_store, lambda: src_runtime)
    dst_service = StoryboardService(dst_store, lambda: dst_runtime)

    cast_pic = tmp_path / "hero.png"
    cast_pic.write_bytes(b"hero-cast-png")
    media_clip = tmp_path / "intro_clip.mp4"
    media_clip.write_bytes(b"intro-clip-mp4")

    board_id = src_service.create(
        "owner-a",
        "Cast & Media Board",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        cast=[("Hero", cast_pic)],
    )
    board = src_service.load("owner-a", board_id)
    scene0_id = board["scenes"][0]["id"]
    # Scene 0 uses REFERENCES mode with Cast (records [name, filename] in take inputs).
    src_service.set_mode("owner-a", board_id, scene0_id, sb_model.REFERENCES)
    src_service.update_scene("owner-a", board_id, scene0_id, prompt="Hero walks in", cast=["Hero"])

    # Scene 1 is a VIDEO_FROM_MEDIA scene (records video basename in take inputs).
    stored_clip = src_service.media_dir(board_id) / "intro_clip.mp4"
    stored_clip.parent.mkdir(parents=True, exist_ok=True)
    stored_clip.write_bytes(b"intro-clip-mp4")
    media_scene = {
        **sb_model.new_media_scene("Intro Cut"),
        "video": str(stored_clip),
        "video_info": {"seconds": 4.0, "fps": 24.0, "width": 1280, "height": 720},
        "video_in": 0.0,
        "video_out": 4.0,
    }
    src_service.change("owner-a", board_id, lambda b: b["scenes"].append(media_scene))
    board = src_service.load("owner-a", board_id)
    scene1_id = board["scenes"][1]["id"]

    for idx, sc_id in enumerate((scene0_id, scene1_id)):
        take_id = sb_model.new_id()
        prefix = src_service.take_prefix(board_id, sc_id, take_id)
        take_video = src_service.output_path(f"{prefix}.mp4")
        take_video.parent.mkdir(parents=True, exist_ok=True)
        take_video.write_bytes(f"video-{idx}".encode())
        board = src_service.load("owner-a", board_id)
        src_service.record_take(
            "owner-a",
            board_id,
            sc_id,
            take_id,
            video=str(take_video),
            latents={"latent": None},
            seed=10 + idx,
            inputs=sb_model.scene_inputs(board, idx),
        )

    assert sb_model.scene_states(src_service.load("owner-a", board_id)) == [sb_model.DONE, sb_model.DONE]
    archive = export_project_archive(
        "storyboard", board_id, tmp_path / "cast_media_board.zip", store=src_store, runtime=src_runtime
    )
    imported = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    dst_board = dst_service.load("imported", imported["target_id"])
    assert sb_model.scene_states(dst_board) == [sb_model.DONE, sb_model.DONE]

    def replace_inputs(board):
        board["takes"][board["scenes"][0]["in_use"]]["inputs"]["cast"][0][1] = "original.png"
        board["takes"][board["scenes"][1]["in_use"]]["inputs"]["video"] = "original.mp4"

    src_service.change("owner-a", board_id, replace_inputs)
    export_project_archive("storyboard", board_id, archive, store=src_store, runtime=src_runtime)
    import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="overwrite")
    assert sb_model.scene_states(dst_service.load("imported", board_id)) == [sb_model.OUTDATED, sb_model.OUTDATED]


def test_soundstage_clip_collision_isolation_illustrated_video_and_pre1980_mtime(tmp_path: Path):
    from h3_ui.soundstage.stage_video import ILLUSTRATED_FAMILY, latest_export

    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    with _using_workspace_env(src_runtime):
        clips_dir = src_runtime.output_dir / "h3" / ".soundstage" / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        clip_path = clips_dir / "shared.wav"
        clip_path.write_bytes(b"REMOTE-VOICE-BYTES")
        (clips_dir / "alternate.wav").write_bytes(b"OTHER-TAKE")
        # Set pre-1980 mtime (epoch 1970) to ensure zip export never fails strict_timestamps.
        os.utime(clip_path, (0, 0))

        h3_dir = src_runtime.output_dir / "h3"
        h3_dir.mkdir(parents=True, exist_ok=True)
        mix_path = h3_dir / "ep_mix.mp3"
        mix_path.write_bytes(b"ep-mix-mp3")
        write_snapshot(mix_path, {"family": "Drama 3", "settings": {"title": "Ep", "chunks": []}})
        illus_video = h3_dir / "ep_mix_illustrated_1234abcd.mp4"
        illus_video.write_bytes(b"illustrated-mp4-bytes")
        write_snapshot(
            illus_video,
            {"family": ILLUSTRATED_FAMILY, "settings": {"source": mix_path.name, "subtitles": 100}},
        )

        src_store.save_soundstage_project(
            "Ep",
            {"text": "[Host] Hi", "voice_0_preset": UPLOAD_VOICE, "voice_0_audio": "shared.wav",
             "voice_0_auditions": [{"audio": "shared.wav"}, {"audio": "alternate.wav"}],
             "shown_sound_slots": 53, "sound_52_audio": "shared.wav"},
        )
        src_store.mark_soundstage_generated("Ep", str(mix_path))
        archive = export_project_archive(
            "soundstage", "Ep", tmp_path / "ep.zip", store=src_store, runtime=src_runtime
        )

    with _using_workspace_env(dst_runtime):
        dst_clips = dst_runtime.output_dir / "h3" / ".soundstage" / "clips"
        dst_clips.mkdir(parents=True, exist_ok=True)
        (dst_clips / "shared.wav").write_bytes(b"LOCAL-OTHER-PROJECT-VOICE")
        dst_store.save_soundstage_project(
            "Other Local",
            {"text": "[Other] Keep my voice", "voice_0_preset": UPLOAD_VOICE, "voice_0_audio": "shared.wav"},
        )

        first = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert first["status"] == "imported"
        # Unrelated local project's clip is untouched; imported project got an isolated clip name.
        assert (dst_clips / "shared.wav").read_bytes() == b"LOCAL-OTHER-PROJECT-VOICE"
        ep_payload, ep_result = dst_store.soundstage_project("Ep")
        assert ep_payload["voice_0_audio"] == "shared_imported.wav"
        assert ep_payload["sound_52_audio"] == "shared_imported.wav"
        assert ep_payload["voice_0_auditions"][0]["audio"] == "shared_imported.wav"
        assert (dst_clips / ep_payload["voice_0_auditions"][1]["audio"]).read_bytes() == b"OTHER-TAKE"
        assert (dst_clips / "shared_imported.wav").read_bytes() == b"REMOTE-VOICE-BYTES"
        exported_vid = latest_export(Path(ep_result))
        assert exported_vid is not None and exported_vid.read_bytes() == b"illustrated-mp4-bytes"

        # Importing again as a copy deduplicates the matching clip and renames both mix and illustrated video.
        second = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
        assert second["status"] == "renamed"
        ep2_payload, ep2_result = dst_store.soundstage_project(second["target_name"])
        assert (dst_clips / ep2_payload["voice_0_audio"]).read_bytes() == b"REMOTE-VOICE-BYTES"
        renamed_vid = latest_export(Path(ep2_result))
        assert renamed_vid is not None and renamed_vid.name != exported_vid.name
        assert read_snapshot(renamed_vid)["settings"]["source"] == Path(ep2_result).name
        obsolete = exported_vid.with_name(f"{Path(ep_result).stem}_illustrated_obsolete.mp4")
        obsolete.write_bytes(b"older illustration")
        write_snapshot(obsolete, {"family": ILLUSTRATED_FAMILY})
        import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="overwrite")
        assert not obsolete.exists() and not snapshot_path(obsolete).exists()
        assert exported_vid.is_file() and renamed_vid.is_file()


def test_corrupt_archive_rollback_preserves_existing_projects_and_leaves_no_orphans(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")

    def corrupt_zip_entry(src_zip: Path, dst_zip: Path, target_suffix: str) -> Path:
        raw = bytearray(src_zip.read_bytes())
        with zipfile.ZipFile(src_zip, "r") as zf:
            info = next(i for i in zf.infolist() if i.filename.endswith(target_suffix) and i.file_size >= 8)
            # Flip bytes in the member payload so CRC verification fails mid-extraction.
            local_sig_offset = info.header_offset
            name_len = int.from_bytes(raw[local_sig_offset + 26 : local_sig_offset + 28], "little")
            extra_len = int.from_bytes(raw[local_sig_offset + 28 : local_sig_offset + 30], "little")
            data_offset = local_sig_offset + 30 + name_len + extra_len
            raw[data_offset] ^= 0xFF
            raw[data_offset + 1] ^= 0xFF
        dst_zip.write_bytes(bytes(raw))
        return dst_zip

    # 1. Remake overwrite rollback on corrupt archive
    src_remakes = RemakeProjects(src_runtime.output_dir)
    dst_remakes = RemakeProjects(dst_runtime.output_dir)
    vid = tmp_path / "src.mp4"
    vid.write_bytes(b"valid-remake-source-bytes-1234567890")
    src_remakes.create("owner-a", "rk1", str(vid), {"name": "Remake Safe"}, [{"render": [0, 24]}])
    good_remake_zip = export_project_archive(
        "remake", "rk1", tmp_path / "remake_good.zip", store=src_store, runtime=src_runtime
    )
    bad_remake_zip = corrupt_zip_entry(good_remake_zip, tmp_path / "remake_bad.zip", ".mp4")

    local_vid = tmp_path / "local.mp4"
    local_vid.write_bytes(b"EXISTING-LOCAL-REMAKE-MUST-SURVIVE")
    dst_proj = dst_remakes.create("owner-b", "rk1", str(local_vid), {"name": "Remake Safe"}, [{"render": [0, 24]}])

    with pytest.raises(zipfile.BadZipFile):
        import_project_archive(bad_remake_zip, store=dst_store, runtime=dst_runtime, conflict="overwrite")

    surviving = dst_remakes.load(None, "rk1")
    assert surviving is not None
    assert Path(surviving["source"]).read_bytes() == b"EXISTING-LOCAL-REMAKE-MUST-SURVIVE"
    owner_parent = Path(dst_proj["folder"]).parent
    assert not [p for p in owner_parent.iterdir() if p.name.startswith((".importing-", ".replacing-"))]

    # 2. Dubbing failed import cleans up new session_root without leaking orphan folders
    with _using_workspace_env(src_runtime):
        dub_src = tmp_path / "talk.mp4"
        dub_src.write_bytes(b"dub-source-bytes-1234567890")
        sess = dub_sessions.create(src_runtime, dub_src, video=True)
        dub_out = src_runtime.outputs_dir / "dubbing"
        dub_out.mkdir(parents=True, exist_ok=True)
        dub_mp4 = dub_out / "talk_fr.mp4"
        dub_mp4.write_bytes(b"dub-result-video-bytes-1234567890")
        dub_mp3 = dub_out / "talk_fr.mp3"
        dub_mp3.write_bytes(b"dub-result-audio-bytes-1234567890")
        sess.data["last_output"] = str(dub_mp4)
        sess.save()
        dubbing_projects.save(src_runtime, "Safe Dub", sess.id, dub_src, {"target_language": "French"})
        good_dub_zip = export_project_archive(
            "dubbing", "Safe Dub", tmp_path / "dub_good.zip", store=src_store, runtime=src_runtime
        )
    bad_dub_zip = corrupt_zip_entry(good_dub_zip, tmp_path / "dub_bad.zip", "talk_fr.mp4")

    with _using_workspace_env(dst_runtime):
        sessions_before = set(dub_sessions.sessions_dir(dst_runtime).glob("*"))
        with pytest.raises(zipfile.BadZipFile):
            import_project_archive(bad_dub_zip, store=dst_store, runtime=dst_runtime, conflict="rename")
        sessions_after = set(dub_sessions.sessions_dir(dst_runtime).glob("*"))
        assert sessions_after == sessions_before
        assert "Safe Dub" not in dubbing_projects.names(dst_runtime)

        # Overwriting Dubbing when a local .lipsync.mp4 is obsolete deletes it and forgets its catalog row.
        import_project_archive(good_dub_zip, store=dst_store, runtime=dst_runtime, conflict="rename")
        dst_lipsync = dst_runtime.outputs_dir / "dubbing" / "talk_fr.lipsync.mp4"
        dst_lipsync.write_bytes(b"obsolete-lipsync-bytes")
        dst_store.index_asset(dst_lipsync, "video", {"_media": {}, "family": "Dubbing lip sync"})
        assert any(Path(r["path"]).resolve() == dst_lipsync.resolve() for r in dst_store.search_assets(kind="video"))
        import_project_archive(good_dub_zip, store=dst_store, runtime=dst_runtime, conflict="overwrite")
        assert not dst_lipsync.exists()
        assert not any(Path(r["path"]).resolve() == dst_lipsync.resolve() for r in dst_store.search_assets(kind="video"))

    # 3. Soundstage failed overwrite rolls back staged clips without clobbering existing local clips
    with _using_workspace_env(src_runtime):
        ss_clips = src_runtime.output_dir / "h3" / ".soundstage" / "clips"
        ss_clips.mkdir(parents=True, exist_ok=True)
        (ss_clips / "host.wav").write_bytes(b"NEW-REMOTE-CLIP-BYTES-1234567890")
        ss_h3 = src_runtime.output_dir / "h3"
        ss_h3.mkdir(parents=True, exist_ok=True)
        ss_mix = ss_h3 / "safe_stage.mp3"
        ss_mix.write_bytes(b"NEW-REMOTE-MIX-BYTES-1234567890")
        src_store.save_soundstage_project(
            "Safe Stage",
            {"text": "[Host] Remote", "voice_0_preset": UPLOAD_VOICE, "voice_0_audio": "host.wav"},
        )
        src_store.mark_soundstage_generated("Safe Stage", str(ss_mix))
        good_ss_zip = export_project_archive(
            "soundstage", "Safe Stage", tmp_path / "ss_good.zip", store=src_store, runtime=src_runtime
        )
    bad_ss_zip = corrupt_zip_entry(good_ss_zip, tmp_path / "ss_bad.zip", "safe_stage.mp3")

    with _using_workspace_env(dst_runtime):
        dst_clips = dst_runtime.output_dir / "h3" / ".soundstage" / "clips"
        dst_clips.mkdir(parents=True, exist_ok=True)
        (dst_clips / "host.wav").write_bytes(b"ORIGINAL-LOCAL-CLIP-MUST-SURVIVE")
        dst_store.save_soundstage_project(
            "Safe Stage",
            {"text": "[Host] Local", "voice_0_preset": UPLOAD_VOICE, "voice_0_audio": "host.wav"},
        )
        with pytest.raises(zipfile.BadZipFile):
            import_project_archive(bad_ss_zip, store=dst_store, runtime=dst_runtime, conflict="overwrite")
        assert (dst_clips / "host.wav").read_bytes() == b"ORIGINAL-LOCAL-CLIP-MUST-SURVIVE"
        assert dst_store.soundstage_project("Safe Stage")[0]["text"] == "[Host] Local"


def test_http_retry_range_resume_skip_fastpath_and_parallel_ordering(tmp_path: Path, monkeypatch):
    from fastapi.responses import PlainTextResponse, StreamingResponse

    from h3_app import project_transfer as pt_mod
    from h3_app.project_transfer import import_remote_projects

    monkeypatch.setattr(pt_mod, "_retry_sleep_seconds", lambda *_args, **_kwargs: 0.01)

    src_runtime, src_store = _make_workspace(tmp_path / "remote")
    dst_runtime, dst_store = _make_workspace(tmp_path / "local")

    with _using_workspace_env(src_runtime):
        for i in range(4):
            src_store.save_soundstage_project(f"Stage {i}", {"text": f"[Host] Line {i}", "title": f"T{i}"})
        sb_service = StoryboardService(src_store, lambda: src_runtime)
        sb_id = sb_service.create(
            "owner-r",
            "Existing Board Name",
            sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        )

    export_builds: list[tuple[str, str]] = []
    real_export = pt_mod.export_project_archive

    def counting_export(kind: str, project_id: str, destination: Path, **kwargs) -> Path:
        export_builds.append((kind, project_id))
        return real_export(kind, project_id, destination, **kwargs)

    monkeypatch.setattr("h3_ui.project_transfer.export_project_archive", counting_export)

    list_calls = 0
    export_requests: list[tuple[str, str, str | None]] = []
    dropped_once: set[str] = set()

    remote_app = FastAPI()

    @remote_app.middleware("http")
    async def inject_transient_faults(request: Request, call_next):
        nonlocal list_calls
        if request.url.path == "/api/projects/transfer/list":
            list_calls += 1
            if list_calls == 1:
                return PlainTextResponse("Bad Gateway", status_code=502)
        if request.url.path == "/api/projects/transfer/export":
            kind = request.query_params.get("kind", "")
            pid = request.query_params.get("id", "")
            rng = request.headers.get("range")
            export_requests.append((kind, pid, rng))
            if pid == "Stage 0" and pid not in dropped_once:
                dropped_once.add(pid)
                full_resp = await call_next(request)
                body = b"".join([chunk async for chunk in full_resp.body_iterator])
                half = max(1, len(body) // 2)
                headers = {
                    k: v
                    for k, v in full_resp.headers.items()
                    if k.lower() in {"content-length", "etag", "last-modified", "accept-ranges"}
                }

                async def truncated_stream():
                    import asyncio

                    yield body[:half]
                    await asyncio.sleep(0.01)
                    raise ConnectionResetError("Simulated mid-stream tunnel drop")

                return StreamingResponse(
                    truncated_stream(),
                    status_code=200,
                    headers=headers,
                    media_type="application/zip",
                )
            if pid == "Stage 1" and pid not in dropped_once:
                dropped_once.add(pid)
                return PlainTextResponse("Service Unavailable", status_code=503)
        return await call_next(request)

    install_project_transfer_routes(remote_app, store=src_store, runtime_config=lambda: src_runtime)

    with _serve_fastapi(remote_app) as remote_url, _using_workspace_env(dst_runtime):
        # 1. fetch_remote_projects recovers from initial HTTP 502.
        listing = fetch_remote_projects(remote_url)
        assert list_calls == 2
        assert len(listing["projects"]) == 5

        # 2. Pre-seed Stage 3 and Storyboard (with different local ID, matching name) to verify 0-download skip.
        dst_store.save_soundstage_project("Stage 3", {"text": "Local keep"})
        local_sb_service = StoryboardService(dst_store, lambda: dst_runtime)
        local_sb_service.create(
            "owner-l",
            "Existing Board Name",
            sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        )

        commit_mock = Mock()
        selections = [
            ("soundstage", "Stage 0", "Stage 0"),
            ("soundstage", "Stage 1", "Stage 1"),
            ("soundstage", "Stage 2", "Stage 2"),
            ("soundstage", "Stage 3", "Stage 3"),
            ("storyboard", sb_id, "Existing Board Name"),
        ]
        results = import_remote_projects(
            remote_url,
            selections,
            store=dst_store,
            runtime=dst_runtime,
            conflict="skip",
            on_imported=commit_mock,
        )
        # Exact selection order preserved despite parallel workers and retries.
        assert [(r["kind"], r["source_id"], r["status"]) for r in results] == [
            ("soundstage", "Stage 0", "imported"),
            ("soundstage", "Stage 1", "imported"),
            ("soundstage", "Stage 2", "imported"),
            ("soundstage", "Stage 3", "skipped"),
            ("storyboard", sb_id, "skipped"),
        ]
        commit_mock.assert_called_once()

        # Skipped items never hit /api/projects/transfer/export at all.
        requested_ids = {pid for _k, pid, _rng in export_requests}
        assert "Stage 3" not in requested_ids
        assert sb_id not in requested_ids

        # Stage 0 resumed via Range header, and _EXPORT_CACHE built Stage 0's archive only ONCE.
        stage0_ranges = [rng for _k, pid, rng in export_requests if pid == "Stage 0"]
        assert stage0_ranges[0] == "bytes=0-2097151"
        assert stage0_ranges[1] is not None and stage0_ranges[1].endswith("-")
        assert export_builds.count(("soundstage", "Stage 0")) == 1

        # Editing Stage 0 invalidates the export cache stamp and builds a fresh archive.
        src_store.save_soundstage_project("Stage 0", {"text": "[Host] Updated line", "title": "T0-v2"})
        overwrite_res = import_remote_projects(
            remote_url,
            [("soundstage", "Stage 0")],
            store=dst_store,
            runtime=dst_runtime,
            conflict="overwrite",
        )
        assert overwrite_res[0]["status"] == "overwritten"
        assert dst_store.soundstage_project("Stage 0")[0]["title"] == "T0-v2"
        assert export_builds.count(("soundstage", "Stage 0")) == 2


def test_workshop_to_gpu_studio_and_back_incremental_sync_all_four_kinds(tmp_path: Path, monkeypatch):
    from h3_app.project_transfer import import_remote_projects

    monkeypatch.delenv("H3_WORKSPACE_DIR", raising=False)
    ws_runtime, ws_store = _make_workspace(tmp_path / "workshop")
    gpu_runtime, gpu_store = _make_workspace(tmp_path / "gpu_studio")

    heavy_cast = os.urandom(160_000)
    heavy_sb_take0 = os.urandom(220_000)
    heavy_sb_latent0 = os.urandom(180_000)
    heavy_dub_source = os.urandom(260_000)
    heavy_dub_vocals = os.urandom(200_000)
    heavy_dub_take0 = os.urandom(120_000)
    heavy_ss_clip = os.urandom(140_000)
    heavy_ss_take0 = os.urandom(130_000)
    heavy_ss_still1 = os.urandom(110_000)
    heavy_remake_src = os.urandom(240_000)
    heavy_remake_pic = os.urandom(90_000)

    # 1. Seed all 4 project kinds on Workshop with sizable binary assets.
    ws_sb = StoryboardService(ws_store, lambda: ws_runtime)
    cast_file = tmp_path / "hero_big.png"
    cast_file.write_bytes(heavy_cast)
    board_id = ws_sb.create(
        "ws-owner",
        "Big Storyboard",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        cast=[("Hero", cast_file)],
    )
    ws_sb.add_scene("ws-owner", board_id)
    board = ws_sb.load("ws-owner", board_id)
    sc0_id = board["scenes"][0]["id"]
    sc1_id = board["scenes"][1]["id"]
    tk0_id = sb_model.new_id()
    tk0_prefix = ws_sb.take_prefix(board_id, sc0_id, tk0_id)
    tk0_video = ws_sb.output_path(f"{tk0_prefix}.mp4")
    tk0_video.parent.mkdir(parents=True, exist_ok=True)
    tk0_video.write_bytes(heavy_sb_take0)
    write_snapshot(tk0_video, {"family": "MiniMax H3", "settings": {"prompt": "Scene 0"}})
    tk0_latent_rel = f"{tk0_prefix}.safetensors"
    ws_sb.output_path(tk0_latent_rel).write_bytes(heavy_sb_latent0)
    ws_sb.record_take(
        "ws-owner",
        board_id,
        sc0_id,
        tk0_id,
        video=str(tk0_video),
        latents={"latent": tk0_latent_rel, "stage_latent": None, "prefix_frames": 0},
        seed=7,
        inputs=sb_model.scene_inputs(ws_sb.load("ws-owner", board_id), 0),
    )

    # Dubbing
    dub_src_file = tmp_path / "movie_big.mp4"
    dub_src_file.write_bytes(heavy_dub_source)
    ws_dub_sess = dub_sessions.create(ws_runtime, dub_src_file, video=True)
    (ws_dub_sess.root / "vocals.wav").write_bytes(heavy_dub_vocals)
    ws_dub_sess.set_file("vocals", ws_dub_sess.root / "vocals.wav")
    (ws_dub_sess.root / "takes").mkdir(parents=True, exist_ok=True)
    (ws_dub_sess.root / "takes" / "0.wav").write_bytes(heavy_dub_take0)
    (ws_dub_sess.root / "takes" / "1.wav").write_bytes(b"old-line1-take")
    ws_dub_sess.segments = [
        {"start": 0.0, "end": 1.5, "speaker": "A", "source": "One", "translation": "Uno"},
        {"start": 1.5, "end": 3.0, "speaker": "A", "source": "Two", "translation": "Dos"},
    ]
    ws_dub_sess.save()
    dubbing_projects.save(ws_runtime, "Big Dub", ws_dub_sess.id, dub_src_file, {"target_language": "Spanish"})

    # Soundstage
    ss_clips = ws_runtime.output_dir / "h3" / ".soundstage" / "clips"
    ss_clips.mkdir(parents=True, exist_ok=True)
    (ss_clips / "narrator.wav").write_bytes(heavy_ss_clip)
    ss_h3 = ws_runtime.output_dir / "h3"
    ss_h3.mkdir(parents=True, exist_ok=True)
    ss_mix = ss_h3 / "big_drama.mp3"
    ss_mix.write_bytes(b"initial-mix-bytes")
    take0_key = "1" * 32
    write_snapshot(
        ss_mix,
        {"family": "Drama 3", "settings": {"title": "Big Drama", "chunks": [{"take": take0_key}]}},
    )
    ss_takes = takes_root(ws_runtime)
    ss_takes.mkdir(parents=True, exist_ok=True)
    (ss_takes / f"{take0_key}.wav").write_bytes(heavy_ss_take0)
    ss_stills = soundstage_visuals.stills_dir(ss_mix, ws_runtime.output_dir)
    ss_stills.mkdir(parents=True, exist_ok=True)
    (ss_stills / "shot1.jpg").write_bytes(heavy_ss_still1)
    (ss_stills / "obsolete_shot.jpg").write_bytes(b"remove-me-on-sync")
    (ss_stills / soundstage_visuals.STILLS_RECORD).write_text(
        json.dumps(
            {
                "revision": "r1",
                "source": ss_mix.name,
                "shots": [{"image": "shot1.jpg"}, {"image": "obsolete_shot.jpg"}],
            }
        ),
        encoding="utf-8",
    )
    ws_store.save_soundstage_project(
        "Big Stage",
        {
            "text": "[Host] Part 1",
            "title": "Big Drama",
            "voice_0_preset": UPLOAD_VOICE,
            "voice_0_audio": "narrator.wav",
        },
    )
    ws_store.mark_soundstage_generated("Big Stage", str(ss_mix))

    # Remake
    ws_remakes = RemakeProjects(ws_runtime.output_dir)
    remake_vid = tmp_path / "remake_big.mp4"
    remake_vid.write_bytes(heavy_remake_src)
    remake_key = "rk_big_sync_0001"
    rm_proj = ws_remakes.create(
        "ws-owner",
        remake_key,
        str(remake_vid),
        {"name": "Big Remake", "start": 0.0, "frames": 162, "width": 832, "height": 480, "mix": 0},
        [{"render": [0, 81], "own": [0, 81], "hold": 0}, {"render": [81, 162], "own": [81, 162], "hold": 0}],
    )
    rm_pic = Path(rm_proj["folder"]) / "pictures" / "actor.png"
    rm_pic.write_bytes(heavy_remake_pic)
    rm_w0_old = Path(rm_proj["folder"]) / "w0_old.mp4"
    rm_w0_old.write_bytes(b"old-window0-take")
    ws_remakes.edit(
        rm_proj,
        lambda cur: cur["windows"][0].update(
            pictures=[str(rm_pic)], pins=[0], prompt="Walk", take=str(rm_w0_old), state="done"
        ),
    )

    ws_app = FastAPI()
    ws_commits = Mock()
    install_project_transfer_routes(ws_app, store=ws_store, runtime_config=lambda: ws_runtime, on_imported=ws_commits)

    gpu_app = FastAPI()
    delta_wire_bytes: list[tuple[str, int]] = []

    @gpu_app.middleware("http")
    async def measure_gpu_transfer_bytes(request: Request, call_next):
        resp = await call_next(request)
        if request.url.path in {"/api/projects/transfer/delta", "/api/projects/transfer/export"}:
            chunks = [chunk async for chunk in resp.body_iterator]
            raw = b"".join(chunks)
            delta_wire_bytes.append((request.url.path, len(raw)))
            from starlette.responses import Response

            return Response(
                content=raw,
                status_code=resp.status_code,
                headers=dict(resp.headers),
                media_type=resp.media_type,
            )
        return resp

    install_project_transfer_routes(gpu_app, store=gpu_store, runtime_config=lambda: gpu_runtime)

    all_selections = [
        ("storyboard", board_id, "Big Storyboard"),
        ("dubbing", "Big Dub", "Big Dub"),
        ("soundstage", "Big Stage", "Big Stage"),
        ("remake", remake_key, "Big Remake"),
    ]

    with _serve_fastapi(ws_app) as ws_url, _serve_fastapi(gpu_app) as gpu_url:
        # 2. Temp GPU Studio imports all 4 projects from Workshop initially.
        initial = import_remote_projects(
            ws_url, all_selections, store=gpu_store, runtime=gpu_runtime, conflict="rename"
        )
        assert [r["status"] for r in initial] == ["imported", "imported", "imported", "imported"]

        # 3. Syncing back to Workshop BEFORE any GPU edits detects 100% up_to_date statelesly (0 zip bytes, 0 commits).
        delta_wire_bytes.clear()
        noop_sync = import_remote_projects(
            gpu_url,
            all_selections,
            store=ws_store,
            runtime=ws_runtime,
            conflict="overwrite",
            on_imported=ws_commits,
        )
        assert [r["status"] for r in noop_sync] == ["up_to_date", "up_to_date", "up_to_date", "up_to_date"]
        assert ws_commits.call_count == 0
        assert all(path == "/api/projects/transfer/delta" and size < 1024 for path, size in delta_wire_bytes)

        # Record Workshop mtimes & session IDs of unchanged local files BEFORE partial GPU updates.
        ws_dub_before_id = dubbing_projects.load(ws_runtime, "Big Dub")[1].id
        ws_sessions_count_before = len(list(dub_sessions.sessions_dir(ws_runtime).iterdir()))
        ws_dub_src_mtime = (dub_sessions.sessions_dir(ws_runtime) / ws_dub_before_id / "source.mp4").stat().st_mtime_ns
        ws_sb_tk0_mtime = tk0_video.stat().st_mtime_ns
        ws_remake_src_path = Path(RemakeProjects(ws_runtime.output_dir).load(None, remake_key)["source"])
        ws_remake_src_mtime = ws_remake_src_path.stat().st_mtime_ns

        # 4. Perform small GPU updates on Temp GPU Studio across all 4 projects.
        gpu_sb = StoryboardService(gpu_store, lambda: gpu_runtime)
        tk1_id = sb_model.new_id()
        tk1_prefix = gpu_sb.take_prefix(board_id, sc1_id, tk1_id)
        tk1_video = gpu_sb.output_path(f"{tk1_prefix}.mp4")
        tk1_video.parent.mkdir(parents=True, exist_ok=True)
        tk1_video.write_bytes(b"gpu-generated-scene1-video")
        gpu_sb.record_take(
            "gpu-owner",
            board_id,
            sc1_id,
            tk1_id,
            video=str(tk1_video),
            latents={"latent": None},
            seed=99,
            inputs=sb_model.scene_inputs(gpu_sb.load("gpu-owner", board_id), 1),
        )

        # Dubbing: regenerate take 1 + output mp3/mp4 while keeping 260 KB source + 200 KB vocals + 120 KB take 0.
        _, gpu_dub_sess = dubbing_projects.load(gpu_runtime, "Big Dub")
        (gpu_dub_sess.root / "takes" / "1.wav").write_bytes(b"gpu-regenerated-line1-wav")
        gpu_dub_out = gpu_runtime.outputs_dir / "dubbing"
        gpu_dub_out.mkdir(parents=True, exist_ok=True)
        (gpu_dub_out / "big_es.mp3").write_bytes(b"gpu-dub-mp3")
        (gpu_dub_out / "big_es.mp4").write_bytes(b"gpu-dub-mp4")
        gpu_dub_sess.data["last_output"] = str(gpu_dub_out / "big_es.mp4")
        gpu_dub_sess.save()

        # Soundstage: add take1 + shot2.jpg, drop obsolete_shot.jpg, keep clip + take0 + shot1.jpg.
        take1_key = "2" * 32
        (takes_root(gpu_runtime) / f"{take1_key}.wav").write_bytes(b"gpu-new-take1-wav")
        _, gpu_ss_res = gpu_store.soundstage_project("Big Stage")
        gpu_mix = Path(gpu_ss_res)
        gpu_mix.write_bytes(b"gpu-updated-mix-mp3")
        write_snapshot(
            gpu_mix,
            {
                "family": "Drama 3",
                "settings": {"title": "Big Drama", "chunks": [{"take": take0_key}, {"take": take1_key}]},
            },
        )
        gpu_stills = soundstage_visuals.stills_dir(gpu_mix, gpu_runtime.output_dir)
        (gpu_stills / "obsolete_shot.jpg").unlink()
        (gpu_stills / "shot2.jpg").write_bytes(b"gpu-new-shot2-jpg")
        (gpu_stills / soundstage_visuals.STILLS_RECORD).write_text(
            json.dumps(
                {
                    "revision": "r2",
                    "source": gpu_mix.name,
                    "shots": [{"image": "shot1.jpg"}, {"image": "shot2.jpg"}],
                }
            ),
            encoding="utf-8",
        )
        gpu_store.save_soundstage_project(
            "Big Stage",
            {
                "text": "[Host] Part 1\n[Host] Part 2",
                "title": "Big Drama",
                "voice_0_preset": UPLOAD_VOICE,
                "voice_0_audio": "narrator.wav",
            },
        )
        gpu_store.mark_soundstage_generated("Big Stage", str(gpu_mix))

        # Remake: render window 1 and replace window 0 take (removing old w0 take).
        gpu_remakes = RemakeProjects(gpu_runtime.output_dir)
        gpu_rm = gpu_remakes.load(None, remake_key)
        Path(gpu_rm["windows"][0]["take"]).unlink()
        w0_new = Path(gpu_rm["folder"]) / "w0_gpu.mp4"
        w0_new.write_bytes(b"gpu-w0-rendered")
        w1_new = Path(gpu_rm["folder"]) / "w1_gpu.mp4"
        w1_new.write_bytes(b"gpu-w1-rendered")
        gpu_remakes.edit(
            gpu_rm,
            lambda cur: (
                cur["windows"][0].update(take=str(w0_new), state="done"),
                cur["windows"][1].update(take=str(w1_new), state="done"),
            ),
        )

        # 5. Workshop syncs back from GPU Studio with conflict="overwrite": only deltas transfer!
        delta_wire_bytes.clear()
        synced = import_remote_projects(
            gpu_url,
            all_selections,
            store=ws_store,
            runtime=ws_runtime,
            conflict="overwrite",
            on_imported=ws_commits,
        )
        assert [r["status"] for r in synced] == ["overwritten", "overwritten", "overwritten", "overwritten"]
        assert ws_commits.call_count == 1
        for res in synced:
            assert res["incremental"] is True
            assert res["reused_files"] >= 2
            assert "reused" in res["message"]

        # Unchanged assets totalled >1.6 MB; total delta wire transfer across ALL 4 projects is tiny (<50 KB)!
        total_wire = sum(size for _path, size in delta_wire_bytes)
        assert all(path == "/api/projects/transfer/delta" for path, _ in delta_wire_bytes)
        assert total_wire < 50_000

        # Verify unchanged local files stayed untouched in place (exact mtime preserved) & updates landed:
        ws_sb_loaded = ws_store.storyboard(None, board_id)
        assert tk1_id in ws_sb_loaded["takes"]
        assert Path(ws_sb_loaded["takes"][tk1_id]["video"]).read_bytes() == b"gpu-generated-scene1-video"
        assert tk0_video.stat().st_mtime_ns == ws_sb_tk0_mtime

        _, ws_dub_after = dubbing_projects.load(ws_runtime, "Big Dub")
        assert ws_dub_after.id == ws_dub_before_id
        assert len(list(dub_sessions.sessions_dir(ws_runtime).iterdir())) == ws_sessions_count_before
        assert (ws_dub_after.root / "source.mp4").stat().st_mtime_ns == ws_dub_src_mtime
        assert (ws_dub_after.root / "takes" / "0.wav").read_bytes() == heavy_dub_take0
        assert (ws_dub_after.root / "takes" / "1.wav").read_bytes() == b"gpu-regenerated-line1-wav"
        assert Path(ws_dub_after.data["last_output"]).read_bytes() == b"gpu-dub-mp4"

        _, ws_ss_res = ws_store.soundstage_project("Big Stage")
        ws_ss_mix = Path(ws_ss_res)
        assert ws_ss_mix.read_bytes() == b"gpu-updated-mix-mp3"
        assert (takes_root(ws_runtime) / f"{take1_key}.wav").read_bytes() == b"gpu-new-take1-wav"
        ws_ss_stills = soundstage_visuals.stills_dir(ws_ss_mix, ws_runtime.output_dir)
        assert (ws_ss_stills / "shot1.jpg").read_bytes() == heavy_ss_still1
        assert (ws_ss_stills / "shot2.jpg").read_bytes() == b"gpu-new-shot2-jpg"
        assert not (ws_ss_stills / "obsolete_shot.jpg").exists()

        ws_rm_after = RemakeProjects(ws_runtime.output_dir).load(None, remake_key)
        assert Path(ws_rm_after["source"]).stat().st_mtime_ns == ws_remake_src_mtime
        assert Path(ws_rm_after["windows"][0]["take"]).read_bytes() == b"gpu-w0-rendered"
        assert Path(ws_rm_after["windows"][1]["take"]).read_bytes() == b"gpu-w1-rendered"
        assert not [p for p in (Path(ws_rm_after["folder"]) / "takes").iterdir() if "w0_old" in p.name]

        # 6. Running backup sync again immediately reports all 4 projects as up_to_date.
        delta_wire_bytes.clear()
        second_sync = import_remote_projects(
            gpu_url,
            all_selections,
            store=ws_store,
            runtime=ws_runtime,
            conflict="overwrite",
            on_imported=ws_commits,
        )
        assert [r["status"] for r in second_sync] == ["up_to_date", "up_to_date", "up_to_date", "up_to_date"]
        assert ws_commits.call_count == 1  # Unchanged: no extra volume commit!

        # 7. Local edit on Workshop is detected and cleanly reverted when overwriting from GPU Studio.
        ws_sb.update_scene("ws-owner", board_id, sc0_id, prompt="Accidental local edit")
        revert_sync = import_remote_projects(
            gpu_url,
            [("storyboard", board_id, "Big Storyboard")],
            store=ws_store,
            runtime=ws_runtime,
            conflict="overwrite",
            on_imported=ws_commits,
        )
        assert revert_sync[0]["status"] == "overwritten"
        assert revert_sync[0]["transferred_files"] == 0
        assert revert_sync[0]["reused_files"] >= 3
        assert ws_store.storyboard(None, board_id)["scenes"][0]["prompt"] != "Accidental local edit"


@pytest.mark.parametrize("kind", ["soundstage", "storyboard", "dubbing", "remake"])
@pytest.mark.parametrize("reject_range", [False, True])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_archive_parallel_ranges(tmp_path: Path, monkeypatch, kind, reject_range, method):
    from h3_app import project_transfer as transfer

    monkeypatch.setattr(transfer, "_ARCHIVE_FIRST_RANGE_BYTES", 1024)
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("session/audio.wav", os.urandom(8192))
    data = buffer.getvalue()
    workers = threading.Barrier(3, timeout=5)
    resumes = []

    def serve(request):
        assert request.method == method
        if method == "GET":
            assert request.url.path == "/api/projects/transfer/export"
            expected = {"kind": kind, "id": "test"}
            if kind == "storyboard":
                expected["storyboard_takes"] = "none"
            assert dict(request.url.params) == expected
        assert request.headers["accept-encoding"] == "identity"
        start, end = request.headers["range"].removeprefix("bytes=").split("-")
        first = int(start)
        last = int(end) if end else len(data) - 1
        if first:
            assert request.headers["if-range"] == '"archive"'
            if end:
                workers.wait()
                if reject_range and first == 1024:
                    return httpx.Response(200, content=data)
            else:
                resumes.append(first)
        return httpx.Response(206, content=data[first:last + 1], headers={
            "etag": '"archive"', "content-range": f"bytes {first}-{last}/{len(data)}",
        })

    path = tmp_path / "transfer.zip"
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        if method == "GET":
            assert transfer._download_project_archive(
                client, "http://source", kind, "test", path, storyboard_takes="none",
            ) == path
        else:
            assert transfer._stream_archive_with_resume(
                client, "http://source", method=method, endpoint="/delta", kind=kind,
                project_id="test", archive_path=path, allow_delta_responses=True,
            ) == ("archive", path)
    assert path.read_bytes() == data
    assert resumes == ([1024] if reject_range else [])


def test_interrupted_parallel_range_only_retries_missing_bytes(tmp_path: Path, monkeypatch):
    from h3_app import project_transfer as transfer

    chunk_size = 256 << 10
    monkeypatch.setattr(transfer, "_ARCHIVE_FIRST_RANGE_BYTES", chunk_size)
    monkeypatch.setattr(transfer, "_retry_sleep_seconds", lambda *_: 0)
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("audio.wav", os.urandom(7 * chunk_size))
    data = buffer.getvalue()
    requests = []
    received = []

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield data[chunk_size:2 * chunk_size]
            raise httpx.ReadError("link dropped")

    def serve(request):
        first, last = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        requests.append((first, last))
        headers = {"etag": '"archive"', "content-range": f"bytes {first}-{last}/{len(data)}"}
        if first == chunk_size:
            return httpx.Response(206, headers=headers, stream=Interrupted())
        if first:
            assert request.headers["if-range"] == '"archive"'
        return httpx.Response(206, headers=headers, content=data[first:last + 1])

    path = tmp_path / "transfer.zip"
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        transfer._download_project_archive(client, "http://source", "soundstage", "test", path,
                                           on_bytes=lambda done, total: received.append(done))
    assert path.read_bytes() == data
    assert len(requests) == 5  # Prefix, three parallel ranges, one partial retry.
    interrupted_end = next(last for first, last in requests if first == chunk_size)
    assert (2 * chunk_size, interrupted_end) in requests
    assert received == sorted(received)
    assert received[-1] == len(data)


def test_delta_range_resume_legacy_server_fallback_and_missing_donor_recovery(tmp_path: Path, monkeypatch):
    from fastapi.responses import PlainTextResponse, StreamingResponse

    from h3_app import project_transfer as pt_mod
    from h3_app.project_transfer import import_remote_projects

    monkeypatch.setattr(pt_mod, "_retry_sleep_seconds", lambda *_args, **_kwargs: 0.01)

    src_runtime, src_store = _make_workspace(tmp_path / "src")
    dst_runtime, dst_store = _make_workspace(tmp_path / "dst")

    src_remakes = RemakeProjects(src_runtime.output_dir)
    vid = tmp_path / "source.mp4"
    vid.write_bytes(os.urandom(120_000))
    rkey = "rk_resilience_1"
    proj = src_remakes.create(
        "owner-s",
        rkey,
        str(vid),
        {"name": "Resilient Remake", "start": 0.0, "frames": 81, "width": 832, "height": 480, "mix": 0},
        [{"render": [0, 81], "own": [0, 81], "hold": 0}],
    )

    remote_app = FastAPI()
    legacy_mode = False
    from h3_ui import project_transfer as transfer_routes
    monkeypatch.setattr(transfer_routes, "_EXPORT_CACHE_MAX_BYTES", 1)
    drop_delta_once = True
    delta_ranges: list[str | None] = []
    resumed_responses = []
    export_hits = 0

    @remote_app.middleware("http")
    async def fault_middleware(request: Request, call_next):
        nonlocal drop_delta_once, export_hits
        if request.url.path == "/api/projects/transfer/export":
            export_hits += 1
        if request.url.path == "/api/projects/transfer/delta":
            if legacy_mode:
                # Simulate an older server that has no /delta route (no X-Prism-Transfer header).
                return PlainTextResponse('{"detail":"Not Found"}', status_code=404, media_type="application/json")
            delta_ranges.append(request.headers.get("range"))
            if drop_delta_once:
                drop_delta_once = False
                full_resp = await call_next(request)
                body = b"".join([chunk async for chunk in full_resp.body_iterator])
                half = max(1, len(body) // 2)
                headers = {
                    k: v
                    for k, v in full_resp.headers.items()
                    if k.lower() in {"content-length", "etag", "last-modified", "accept-ranges", "x-prism-transfer"}
                }

                async def truncated_delta():
                    import asyncio

                    yield body[:half]
                    await asyncio.sleep(0.01)
                    raise ConnectionResetError("Simulated delta mid-stream drop")

                return StreamingResponse(
                    truncated_delta(),
                    status_code=200,
                    headers=headers,
                    media_type="application/zip",
                )
        response = await call_next(request)
        request_range = request.headers.get("range")
        if request.url.path.endswith("/delta") and request_range and request_range.endswith("-"):
            resumed_responses.append(response.status_code)
        return response

    install_project_transfer_routes(remote_app, store=src_store, runtime_config=lambda: src_runtime)

    with _serve_fastapi(remote_app) as remote_url:
        # Initial import
        res0 = import_remote_projects(remote_url, [("remake", rkey)], store=dst_store, runtime=dst_runtime)
        assert res0[0]["status"] == "imported"
        assert export_hits == 1

        # Add a take on source and test mid-stream HTTP Range resume on /delta
        take_file = Path(proj["folder"]) / "w0_new.mp4"
        take_file.write_bytes(os.urandom(60_000))
        src_remakes.edit(proj, lambda cur: cur["windows"][0].update(take=str(take_file), state="done"))

        res1 = import_remote_projects(
            remote_url, [("remake", rkey)], store=dst_store, runtime=dst_runtime, conflict="overwrite"
        )
        assert res1[0]["status"] == "overwritten"
        assert res1[0]["incremental"] is True
        assert delta_ranges[0] == "bytes=0-2097151"
        assert delta_ranges[1] is not None and delta_ranges[1].endswith("-")
        assert export_hits == 1  # Never fell back to full /export

        assert resumed_responses == [206]

        # Simulate legacy remote server (404 without X-Prism-Transfer) -> falls back to /export cleanly
        legacy_mode = True
        src_remakes.edit(proj, lambda cur: cur["windows"][0].update(prompt="Legacy server prompt"))
        dst_src_before = Path(RemakeProjects(dst_runtime.output_dir).load(None, rkey)["source"]).stat().st_mtime_ns
        res2 = import_remote_projects(
            remote_url, [("remake", rkey)], store=dst_store, runtime=dst_runtime, conflict="overwrite"
        )
        assert res2[0]["status"] == "overwritten"
        assert export_hits == 2
        dst_loaded = RemakeProjects(dst_runtime.output_dir).load(None, rkey)
        assert dst_loaded["windows"][0]["prompt"] == "Legacy server prompt"
        # Even on legacy full-zip fallback, unchanged local source.mp4 was preserved in place!
        assert Path(dst_loaded["source"]).stat().st_mtime_ns == dst_src_before

        # Missing project on upgraded server returns 404 WITH X-Prism-Transfer -> fails fast without hitting /export
        legacy_mode = False
        missing_res = import_remote_projects(
            remote_url, [("remake", "nonexistent_rk")], store=dst_store, runtime=dst_runtime, conflict="overwrite"
        )
        assert missing_res[0]["status"] == "failed"

        # Mid-flight donor mutation triggers automatic full-export fallback recovery
        orig_inspect = pt_mod.inspect_local_project_for_delta

        def poisoned_inspect(*args, **kwargs):
            state = orig_inspect(*args, **kwargs)
            assert state is not None
            # Mutate the local donor after inspection and point sha256 to a vanished path so
            # _ArchiveSource raises _MissingReusedFileError and triggers full-export recovery.
            for paths in state.files_by_sha256.values():
                for p in paths:
                    p.unlink(missing_ok=True)
            state.files_by_sha256 = {sha: [tmp_path / "vanished.bin"] for sha in state.files_by_sha256}
            state.portable_digest = "0" * 64
            return state

        monkeypatch.setattr(pt_mod, "inspect_local_project_for_delta", poisoned_inspect)
        src_remakes.edit(proj, lambda cur: cur["windows"][0].update(prompt="Recovered via fallback"))
        res3 = import_remote_projects(
            remote_url, [("remake", rkey)], store=dst_store, runtime=dst_runtime, conflict="overwrite"
        )
        assert res3[0]["status"] == "overwritten"
        assert export_hits == 3
        assert RemakeProjects(dst_runtime.output_dir).load(None, rkey)["windows"][0]["prompt"] == "Recovered via fallback"


def test_storyboard_transfer_preserves_video_posters_for_ffmpegless_workshop(tmp_path: Path, monkeypatch):
    from io import BytesIO
    import shutil as std_shutil

    import gradio as gr
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from PIL import Image

    from h3_app import gallery_store
    from h3_app.catalog import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
    from h3_app.project_transfer import import_remote_projects
    from h3_app.server import ServerConfig, build_server
    from h3_ui.project_transfer import install_project_transfer_routes

    def jpeg_bytes(color: tuple[int, int, int]) -> bytes:
        buf = BytesIO()
        Image.new("RGB", (64, 36), color).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    src_runtime, src_store = _make_workspace(tmp_path / "studio")
    dst_runtime, dst_store = _make_workspace(tmp_path / "workshop")
    src_service = StoryboardService(src_store, lambda: src_runtime)
    dst_service = StoryboardService(dst_store, lambda: dst_runtime)

    board_id = src_service.create(
        "owner-a",
        "Fox Mystery",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
    )
    board = src_service.load("owner-a", board_id)
    scene0_id = board["scenes"][0]["id"]
    src_service.set_mode("owner-a", board_id, scene0_id, sb_model.REFERENCES)
    src_service.update_scene("owner-a", board_id, scene0_id, prompt="Opening shot")

    ref_video_src = tmp_path / "ref_clip.mp4"
    ref_video_src.write_bytes(b"R" * 16_000)
    src_service.set_scene_media("owner-a", board_id, scene0_id, "ref_videos", [ref_video_src])
    stored_ref_video = Path(src_service.load("owner-a", board_id)["scenes"][0]["ref_videos"][0])

    # Scene 1: Media scene with a clip video.
    stored_clip = src_service.media_dir(board_id) / "intro_clip.mp4"
    stored_clip.parent.mkdir(parents=True, exist_ok=True)
    stored_clip.write_bytes(b"C" * 16_000)
    media_scene = {
        **sb_model.new_media_scene("Intro Clip"),
        "video": str(stored_clip),
        "video_info": {"seconds": 4.0, "fps": 24.0, "width": 1280, "height": 720},
        "video_in": 0.0,
        "video_out": 4.0,
    }
    src_service.change("owner-a", board_id, lambda b: b["scenes"].append(media_scene))

    board = src_service.load("owner-a", board_id)
    inputs0 = sb_model.scene_inputs(board, 0)
    tk0_id = sb_model.new_id()
    tk0_video = src_service.output_path(f"{src_service.take_prefix(board_id, scene0_id, tk0_id)}.mp4")
    tk0_video.parent.mkdir(parents=True, exist_ok=True)
    tk0_video.write_bytes(b"0" * 32_000)
    src_service.record_take(
        "owner-a", board_id, scene0_id, tk0_id,
        video=str(tk0_video), latents={"latent": None}, seed=11, inputs=inputs0,
    )

    tk1_id = sb_model.new_id()
    tk1_video = src_service.output_path(f"{src_service.take_prefix(board_id, scene0_id, tk1_id)}.mp4")
    tk1_video.write_bytes(b"1" * 32_000)
    src_service.record_take(
        "owner-a", board_id, scene0_id, tk1_id,
        video=str(tk1_video), latents={"latent": None}, seed=22, inputs=inputs0,
    )

    # Pre-cache posters for tk0, ref_video, and intro_clip on Studio; leave tk1 uncached to verify
    # export generates missing posters via gallery_thumbnail when FFmpeg is available on Studio.
    expected_posters = {
        tk0_video.resolve(): jpeg_bytes((200, 40, 40)),
        tk1_video.resolve(): jpeg_bytes((40, 200, 40)),
        stored_ref_video.resolve(): jpeg_bytes((40, 40, 200)),
        stored_clip.resolve(): jpeg_bytes((200, 200, 40)),
    }
    src_runtime.gallery_thumbnails_dir.mkdir(parents=True, exist_ok=True)
    for video_path in (tk0_video, stored_ref_video, stored_clip):
        poster = gallery_store.gallery_thumbnail_path(video_path, runtime=src_runtime)
        poster.write_bytes(expected_posters[video_path.resolve()])

    real_gallery_thumbnail = gallery_store.gallery_thumbnail

    def studio_gallery_thumbnail(video: Path, *, runtime):
        resolved = Path(video).resolve()
        if resolved in expected_posters and Path(runtime.gallery_thumbnails_dir).resolve() == src_runtime.gallery_thumbnails_dir.resolve():
            poster = gallery_store.gallery_thumbnail_path(resolved, runtime=runtime)
            poster.parent.mkdir(parents=True, exist_ok=True)
            poster.write_bytes(expected_posters[resolved])
            return poster
        return real_gallery_thumbnail(video, runtime=runtime)

    with monkeypatch.context() as studio_mp:
        studio_mp.setattr(gallery_store, "gallery_thumbnail", studio_gallery_thumbnail)
        archive = export_project_archive(
            "storyboard", board_id, tmp_path / "fox_mystery.zip", store=src_store, runtime=src_runtime
        )

    with zipfile.ZipFile(archive, "r") as zf:
        poster_entries = sorted(name for name in zf.namelist() if name.startswith("posters/"))
    assert len(poster_entries) == 4
    assert any(name.startswith("posters/takes/") and name.endswith(".jpg") for name in poster_entries)
    assert any(name.startswith("posters/media/") and name.endswith(".jpg") for name in poster_entries)

    # Import into a minimal Workshop without FFmpeg (matching modal_workshop.py).
    real_which = std_shutil.which
    monkeypatch.setattr(std_shutil, "which", lambda cmd, *a, **kw: None if cmd == "ffmpeg" else real_which(cmd, *a, **kw))

    with gr.Blocks() as demo:
        gr.Markdown()
    ws_server_cfg = ServerConfig(
        comfy_url="http://127.0.0.1:9",
        output_dir=dst_runtime.output_dir,
        outputs_dir=dst_runtime.outputs_dir,
        workflows={},
        workflow_dir=tmp_path,
        video_extensions=VIDEO_EXTENSIONS,
        image_extensions=IMAGE_EXTENSIONS,
        audio_extensions=AUDIO_EXTENSIONS,
        css="",
        thumbnail_dir=dst_runtime.gallery_thumbnails_dir,
    )
    ws_client = TestClient(build_server(demo, [str(dst_runtime.output_dir)], ws_server_cfg))

    def assert_all_posters_served(imported_board: dict[str, Any]) -> None:
        checks = [
            (imported_board["takes"][tk0_id]["video"], expected_posters[tk0_video.resolve()]),
            (imported_board["takes"][tk1_id]["video"], expected_posters[tk1_video.resolve()]),
            (imported_board["scenes"][0]["ref_videos"][0], expected_posters[stored_ref_video.resolve()]),
            (imported_board["scenes"][1]["video"], expected_posters[stored_clip.resolve()]),
        ]
        for video_str, expected_jpg in checks:
            resp = ws_client.get("/video-posters", params={"path": video_str})
            assert resp.status_code == 200, f"missing poster for {video_str}"
            assert resp.headers["content-type"] == "image/jpeg"
            assert resp.content == expected_jpg

    imported = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert imported["status"] == "imported"
    dst_board = dst_service.load("imported", imported["target_id"])
    assert_all_posters_served(dst_board)

    # Importing a renamed copy allocates a new target_id and maps posters to the new video paths.
    renamed = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert renamed["status"] == "renamed"
    assert renamed["target_id"] != imported["target_id"]
    renamed_board = dst_service.load("imported", renamed["target_id"])
    assert_all_posters_served(renamed_board)

    # Simulate an older Workshop import missing cached posters: incremental overwrite sync backfills
    # only the posters while reusing the local MP4s, then reports up_to_date on the next sync.
    for poster_file in dst_runtime.gallery_thumbnails_dir.glob("*.jpg"):
        poster_file.unlink()
    assert ws_client.get("/video-posters", params={"path": dst_board["takes"][tk0_id]["video"]}).status_code == 404

    studio_app = FastAPI()
    install_project_transfer_routes(studio_app, store=src_store, runtime_config=lambda: src_runtime)
    with _serve_fastapi(studio_app) as studio_url:
        backfill = import_remote_projects(
            studio_url,
            [("storyboard", board_id, "Fox Mystery")],
            store=dst_store,
            runtime=dst_runtime,
            conflict="overwrite",
        )
        assert backfill[0]["status"] == "overwritten"
        assert backfill[0]["incremental"] is True
        assert backfill[0]["reused_files"] >= 4
        assert_all_posters_served(dst_service.load("imported", imported["target_id"]))

        second = import_remote_projects(
            studio_url,
            [("storyboard", board_id, "Fox Mystery")],
            store=dst_store,
            runtime=dst_runtime,
            conflict="overwrite",
        )
        assert second[0]["status"] == "up_to_date"


def test_storyboard_takes_in_use_roundtrip_and_merge_back(tmp_path: Path):
    ws_runtime, ws_store = _make_workspace(tmp_path / "workshop")
    gpu_runtime, gpu_store = _make_workspace(tmp_path / "gpu")
    ws_sb = StoryboardService(ws_store, lambda: ws_runtime)
    gpu_sb = StoryboardService(gpu_store, lambda: gpu_runtime)

    board_id = ws_sb.create(
        "ws-owner",
        "In Use Board",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
    )
    ws_sb.add_scene("ws-owner", board_id)
    board = ws_sb.load("ws-owner", board_id)
    sc0_id = board["scenes"][0]["id"]
    sc1_id = board["scenes"][1]["id"]
    ws_sb.update_scene("ws-owner", board_id, sc0_id, prompt="Scene zero")
    ws_sb.update_scene("ws-owner", board_id, sc1_id, prompt="Scene one", link=sb_model.CUT)

    ver_pic = tmp_path / "ver_only.png"
    ver_pic.write_bytes(b"version-only-pic")
    ws_sb.set_scene_media("ws-owner", board_id, sc0_id, "first_image", ver_pic)
    ws_sb.save_version("ws-owner", board_id, "Version 1")
    ws_sb.set_scene_media("ws-owner", board_id, sc0_id, "first_image", None)

    def make_take(service: StoryboardService, bid: str, sid: str, tid: str, video_bytes: bytes, idx: int) -> Path:
        prefix = service.take_prefix(bid, sid, tid)
        vid = service.output_path(f"{prefix}.mp4")
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(video_bytes)
        write_snapshot(vid, {"family": "MiniMax H3", "settings": {"seed": idx}})
        lat = f"{prefix}.safetensors"
        service.output_path(lat).write_bytes(f"latent-{tid}".encode())
        b = service.load("ws-owner", bid)
        s_idx = service.scene_index(b, sid)
        service.record_take(
            "ws-owner",
            bid,
            sid,
            tid,
            video=str(vid),
            latents={"latent": lat, "stage_latent": None, "prefix_frames": 0},
            seed=idx,
            inputs=sb_model.scene_inputs(b, s_idx),
        )
        return vid

    t0a, t0b, t1a, t1b = "t0a_old", "t0b_cur", "t1a_old", "t1b_cur"
    v0a = make_take(ws_sb, board_id, sc0_id, t0a, b"unused-take-0a", 1)
    v0b = make_take(ws_sb, board_id, sc0_id, t0b, b"active-take-0b", 2)
    ws_sb.use_take("ws-owner", board_id, sc0_id, t0b)
    v1a = make_take(ws_sb, board_id, sc1_id, t1a, b"unused-take-1a", 3)
    v1b = make_take(ws_sb, board_id, sc1_id, t1b, b"active-take-1b", 4)
    ws_sb.use_take("ws-owner", board_id, sc1_id, t1b)

    v0a_mtime = v0a.stat().st_mtime_ns
    v1a_mtime = v1a.stat().st_mtime_ns

    archive = export_project_archive(
        "storyboard",
        board_id,
        tmp_path / "in_use.zip",
        store=ws_store,
        runtime=ws_runtime,
        storyboard_takes="in_use",
    )
    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["storyboard_takes"] == "in_use"
    assert any(v0b.name in n for n in names)
    assert any(v1b.name in n for n in names)
    assert not any(v0a.name in n for n in names)
    assert not any(v1a.name in n for n in names)
    assert not any(n.startswith("media/") for n in names)

    ws_app = FastAPI()
    install_project_transfer_routes(ws_app, store=ws_store, runtime_config=lambda: ws_runtime)
    gpu_app = FastAPI()
    install_project_transfer_routes(gpu_app, store=gpu_store, runtime_config=lambda: gpu_runtime)

    with _serve_fastapi(ws_app) as ws_url, _serve_fastapi(gpu_app) as gpu_url:
        res_gpu = import_remote_projects(
            ws_url,
            [("storyboard", board_id, "In Use Board")],
            store=gpu_store,
            runtime=gpu_runtime,
            conflict="rename",
            storyboard_takes="in_use",
        )
        assert res_gpu[0]["status"] == "imported"
        assert res_gpu[0]["storyboard_takes"] == "in_use"
        gpu_board = gpu_sb.load("imported", board_id)
        assert set(gpu_board["takes"]) == {t0b, t1b}
        assert gpu_board["scenes"][0]["takes"] == [t0b]
        assert gpu_board["scenes"][1]["takes"] == [t1b]
        assert gpu_board["versions"] == []
        assert sb_model.scene_states(gpu_board) == [sb_model.DONE, sb_model.DONE]

        # Generate a new alternate take on GPU for Scene 1 and merge back into Workshop.
        t1c = "t1c_gpu"
        make_take(gpu_sb, board_id, sc1_id, t1c, b"gpu-new-take-1c", 5)
        gpu_sb.use_take("imported", board_id, sc1_id, t1c)

        res_ws = import_remote_projects(
            gpu_url,
            [("storyboard", board_id, "In Use Board")],
            store=ws_store,
            runtime=ws_runtime,
            conflict="overwrite",
        )
        assert res_ws[0]["status"] == "overwritten"
        assert res_ws[0]["preserved_local_takes"] == 2
        merged = ws_sb.load("ws-owner", board_id)
        assert "_partial_takes" not in merged
        assert set(merged["takes"]) == {t0a, t0b, t1a, t1b, t1c}
        assert merged["scenes"][0]["takes"] == [t0a, t0b]
        assert merged["scenes"][1]["takes"] == [t1a, t1b, t1c]
        assert merged["scenes"][1]["in_use"] == t1c
        assert len(merged["versions"]) == 1
        assert v0a.is_file() and v0a.stat().st_mtime_ns == v0a_mtime
        assert v1a.is_file() and v1a.stat().st_mtime_ns == v1a_mtime


def test_storyboard_takes_none_workshop_gpu_roundtrip(tmp_path: Path):
    ws_runtime, ws_store = _make_workspace(tmp_path / "workshop")
    gpu_runtime, gpu_store = _make_workspace(tmp_path / "gpu")
    ws_sb = StoryboardService(ws_store, lambda: ws_runtime)
    gpu_sb = StoryboardService(gpu_store, lambda: gpu_runtime)

    cast_pic = tmp_path / "actor.png"
    cast_pic.write_bytes(b"actor-png")
    board_id = ws_sb.create(
        "ws-owner",
        "Remote Render Board",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        cast=[("Actor", cast_pic)],
    )
    for _ in range(4):
        ws_sb.add_scene("ws-owner", board_id)

    board = ws_sb.load("ws-owner", board_id)
    sc1_id, sc2_id, sc3_id, sc4_id, sc5_id = [s["id"] for s in board["scenes"]]
    ws_sb.update_scene("ws-owner", board_id, sc1_id, prompt="Shot 1", link=sb_model.CUT)
    ws_sb.update_scene("ws-owner", board_id, sc2_id, prompt="Shot 2 original", link=sb_model.CUT)
    ws_sb.update_scene("ws-owner", board_id, sc3_id, prompt="Shot 3", link=sb_model.CUT)
    ws_sb.update_scene("ws-owner", board_id, sc4_id, prompt="Shot 4 original", link=sb_model.FLOW)
    ws_sb.update_scene("ws-owner", board_id, sc5_id, prompt="Shot 5 new draft", link=sb_model.CUT)

    heavy_vid_payload = os.urandom(120_000)
    t3_latent_bytes = os.urandom(8_000)
    t3_stage_bytes = os.urandom(6_000)

    def seed_take(
        service: StoryboardService,
        sid: str,
        tid: str,
        *,
        video_bytes: bytes,
        latent_bytes: bytes | None = None,
        stage_bytes: bytes | None = None,
        seed: int = 1,
        add_review: bool = False,
    ) -> Path:
        prefix = service.take_prefix(board_id, sid, tid)
        vid = service.output_path(f"{prefix}.mp4")
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(video_bytes)
        write_snapshot(vid, {"family": "MiniMax H3", "settings": {"seed": seed}})
        if add_review:
            review_path(vid).write_text(json.dumps({"decision": {"score": 9}}), encoding="utf-8")
        lat_rel = None
        if latent_bytes is not None:
            lat_rel = f"{prefix}.safetensors"
            service.output_path(lat_rel).write_bytes(latent_bytes)
        stage_rel = None
        if stage_bytes is not None:
            stage_rel = f"{prefix}_stage.safetensors"
            service.output_path(stage_rel).write_bytes(stage_bytes)
        b = service.load("ws-owner", board_id)
        s_idx = service.scene_index(b, sid)
        service.record_take(
            "ws-owner",
            board_id,
            sid,
            tid,
            video=str(vid),
            latents={"latent": lat_rel, "stage_latent": stage_rel, "prefix_frames": 0},
            seed=seed,
            inputs=sb_model.scene_inputs(b, s_idx),
        )
        return vid

    t1a_vid = seed_take(ws_sb, sc1_id, "t1a_alt", video_bytes=heavy_vid_payload, latent_bytes=b"t1a-lat", seed=1)
    t1b_vid = seed_take(
        ws_sb, sc1_id, "t1b_use", video_bytes=heavy_vid_payload, latent_bytes=b"t1b-lat", seed=2, add_review=True
    )
    ws_sb.use_take("ws-owner", board_id, sc1_id, "t1b_use")
    t2a_vid = seed_take(ws_sb, sc2_id, "t2a_old", video_bytes=heavy_vid_payload, latent_bytes=b"t2a-lat", seed=3)
    t3a_vid = seed_take(
        ws_sb,
        sc3_id,
        "t3a_use",
        video_bytes=heavy_vid_payload,
        latent_bytes=t3_latent_bytes,
        stage_bytes=t3_stage_bytes,
        seed=4,
    )
    t4a_vid = seed_take(ws_sb, sc4_id, "t4a_old", video_bytes=heavy_vid_payload, latent_bytes=b"t4a-lat", seed=5)

    ws_sb.save_version("ws-owner", board_id, "Saved Cut")

    # User edits Shot 2 and Shot 4 prompts in Workshop, making them OUTDATED.
    ws_sb.update_scene("ws-owner", board_id, sc2_id, prompt="Shot 2 edited")
    ws_sb.update_scene("ws-owner", board_id, sc4_id, prompt="Shot 4 edited")
    assert sb_model.scene_states(ws_sb.load("ws-owner", board_id)) == [
        sb_model.DONE,
        sb_model.OUTDATED,
        sb_model.DONE,
        sb_model.OUTDATED,
        sb_model.DRAFT,
    ]

    t1a_mtime = t1a_vid.stat().st_mtime_ns
    t1b_mtime = t1b_vid.stat().st_mtime_ns
    t1b_rev_mtime = review_path(t1b_vid).stat().st_mtime_ns
    t3a_mtime = t3a_vid.stat().st_mtime_ns

    ws_app = FastAPI()
    ws_wire_bytes: list[tuple[str, int]] = []

    @ws_app.middleware("http")
    async def measure_ws_bytes(request: Request, call_next):
        resp = await call_next(request)
        if request.url.path in {"/api/projects/transfer/export", "/api/projects/transfer/delta"}:
            chunks = [chunk async for chunk in resp.body_iterator]
            raw = b"".join(chunks)
            ws_wire_bytes.append((request.url.path, len(raw)))
            from starlette.responses import Response

            return Response(
                content=raw,
                status_code=resp.status_code,
                headers=dict(resp.headers),
                media_type=resp.media_type,
            )
        return resp

    install_project_transfer_routes(ws_app, store=ws_store, runtime_config=lambda: ws_runtime)
    gpu_app = FastAPI()
    gpu_wire_bytes: list[tuple[str, int]] = []

    @gpu_app.middleware("http")
    async def measure_gpu_bytes(request: Request, call_next):
        resp = await call_next(request)
        if request.url.path in {"/api/projects/transfer/export", "/api/projects/transfer/delta"}:
            chunks = [chunk async for chunk in resp.body_iterator]
            raw = b"".join(chunks)
            gpu_wire_bytes.append((request.url.path, len(raw)))
            from starlette.responses import Response

            return Response(
                content=raw,
                status_code=resp.status_code,
                headers=dict(resp.headers),
                media_type=resp.media_type,
            )
        return resp

    install_project_transfer_routes(gpu_app, store=gpu_store, runtime_config=lambda: gpu_runtime)

    with _serve_fastapi(ws_app) as ws_url, _serve_fastapi(gpu_app) as gpu_url:
        # 1. Temp GPU Studio imports storyboard without takes (only Scene 3 continuation latents transfer).
        gpu_import = import_remote_projects(
            ws_url,
            [("storyboard", board_id, "Remote Render Board")],
            store=gpu_store,
            runtime=gpu_runtime,
            conflict="rename",
            storyboard_takes="none",
        )
        assert gpu_import[0]["status"] == "imported"
        assert gpu_import[0]["storyboard_takes"] == "none"
        # 5 scenes x 120KB = 600KB of MP4 videos skipped; only ~14KB of Scene 3 continuation latents sent.
        assert ws_wire_bytes and ws_wire_bytes[0][1] < 30_000

        gpu_board = gpu_sb.load("imported", board_id)
        assert sb_model.scene_states(gpu_board) == [
            sb_model.DONE,
            sb_model.OUTDATED,
            sb_model.DONE,
            sb_model.OUTDATED,
            sb_model.DRAFT,
        ]
        assert sb_model.pending_scenes(gpu_board) == [1, 3, 4]
        assert gpu_board["takes"]["t1b_use"]["omitted"] is True
        assert gpu_board["takes"]["t1b_use"]["video"] is None
        assert gpu_board["takes"]["t1b_use"]["latent"] is None
        assert gpu_board["takes"]["t3a_use"]["omitted"] is True
        assert gpu_board["takes"]["t3a_use"]["video"] is None
        assert gpu_sb.output_path(gpu_board["takes"]["t3a_use"]["latent"]).read_bytes() == t3_latent_bytes
        assert gpu_sb.output_path(gpu_board["takes"]["t3a_use"]["stage_latent"]).read_bytes() == t3_stage_bytes

        # UI payload & clips safeguard check
        ui_payload = board_payload(board_id, gpu_board)
        assert ui_payload["scenes"][0]["takes"][0]["omitted"] is True
        assert ui_payload["scenes"][0]["takes"][0]["missing"] is True
        assert ui_payload["scenes"][0]["takes"][0]["video"] is None
        with pytest.raises(H3Error, match="wasn't transferred"):
            gpu_sb.clips(gpu_board)

        # If user switches Scene 2 to flow from Scene 1 (whose latent wasn't transferred), scene_issues flags it.
        board_flow_check = copy.deepcopy(gpu_board)
        board_flow_check["scenes"][1]["link"] = sb_model.FLOW
        assert any("wasn't transferred" in issue for issue in sb_model.scene_issues(board_flow_check, 1))

        # Re-importing unchanged storyboard with overwrite + storyboard_takes="none" detects up_to_date.
        noop_gpu = import_remote_projects(
            ws_url,
            [("storyboard", board_id, "Remote Render Board")],
            store=gpu_store,
            runtime=gpu_runtime,
            conflict="overwrite",
            storyboard_takes="none",
        )
        assert noop_gpu[0]["status"] == "up_to_date"

        # 2. Temp GPU Studio generates new takes for outdated/draft scenes (Scenes 2, 4, 5).
        def gpu_generate(sid: str, tid: str, video_bytes: bytes, seed: int) -> None:
            prefix = gpu_sb.take_prefix(board_id, sid, tid)
            vid = gpu_sb.output_path(f"{prefix}.mp4")
            vid.parent.mkdir(parents=True, exist_ok=True)
            vid.write_bytes(video_bytes)
            lat_rel = f"{prefix}.safetensors"
            gpu_sb.output_path(lat_rel).write_bytes(f"gpu-lat-{tid}".encode())
            b = gpu_sb.load("imported", board_id)
            s_idx = gpu_sb.scene_index(b, sid)
            gpu_sb.record_take(
                "imported",
                board_id,
                sid,
                tid,
                video=str(vid),
                latents={"latent": lat_rel, "stage_latent": None, "prefix_frames": 0},
                seed=seed,
                inputs=sb_model.scene_inputs(b, s_idx),
            )

        gpu_generate(sc2_id, "t2_new", b"gpu-rendered-scene2", 20)
        gpu_generate(sc4_id, "t4_new", b"gpu-rendered-scene4", 40)
        gpu_generate(sc5_id, "t5_new", b"gpu-rendered-scene5", 50)
        assert sb_model.scene_states(gpu_sb.load("imported", board_id)) == [sb_model.DONE] * 5

        # Partial->partial overwrite preserves omitted_versions=True when target also has no versions.
        gpu2_runtime, gpu2_store = _make_workspace(tmp_path / "gpu2")
        gpu2_sb = StoryboardService(gpu2_store, lambda: gpu2_runtime)
        import_remote_projects(
            ws_url,
            [("storyboard", board_id, "Remote Render Board")],
            store=gpu2_store,
            runtime=gpu2_runtime,
            conflict="rename",
            storyboard_takes="none",
        )
        import_remote_projects(
            gpu_url,
            [("storyboard", board_id, "Remote Render Board")],
            store=gpu2_store,
            runtime=gpu2_runtime,
            conflict="overwrite",
        )
        gpu2_board = gpu2_sb.load("imported", board_id)
        assert gpu2_board["_partial_takes"]["omitted_versions"] is True

        # 3. Workshop imports back with conflict="overwrite": merges new takes & preserves all local takes!
        gpu_wire_bytes.clear()
        ws_sync = import_remote_projects(
            gpu_url,
            [("storyboard", board_id, "Remote Render Board")],
            store=ws_store,
            runtime=ws_runtime,
            conflict="overwrite",
        )
        assert ws_sync[0]["status"] == "overwritten"
        assert ws_sync[0]["preserved_local_takes"] == 5
        assert ") (" not in ws_sync[0]["message"]
        assert "kept 5 local takes" in ws_sync[0]["message"]
        assert gpu_wire_bytes and gpu_wire_bytes[0][0] == "/api/projects/transfer/delta"
        assert gpu_wire_bytes[0][1] < 40_000

        final_ws = ws_sb.load("ws-owner", board_id)
        assert "_partial_takes" not in final_ws
        assert sb_model.scene_states(final_ws) == [sb_model.DONE] * 5
        assert set(final_ws["takes"]) == {
            "t1a_alt",
            "t1b_use",
            "t2a_old",
            "t2_new",
            "t3a_use",
            "t4a_old",
            "t4_new",
            "t5_new",
        }
        assert final_ws["scenes"][0]["takes"] == ["t1a_alt", "t1b_use"]
        assert final_ws["scenes"][0]["in_use"] == "t1b_use"
        assert final_ws["scenes"][1]["takes"] == ["t2a_old", "t2_new"]
        assert final_ws["scenes"][1]["in_use"] == "t2_new"
        assert final_ws["scenes"][3]["takes"] == ["t4a_old", "t4_new"]
        assert final_ws["scenes"][3]["in_use"] == "t4_new"
        assert final_ws["scenes"][4]["takes"] == ["t5_new"]
        assert final_ws["scenes"][4]["in_use"] == "t5_new"
        assert len(final_ws["versions"]) == 1
        assert t1a_vid.is_file() and t1a_vid.stat().st_mtime_ns == t1a_mtime
        assert t1b_vid.is_file() and t1b_vid.stat().st_mtime_ns == t1b_mtime
        assert review_path(t1b_vid).is_file() and review_path(t1b_vid).stat().st_mtime_ns == t1b_rev_mtime
        assert t3a_vid.is_file() and t3a_vid.stat().st_mtime_ns == t3a_mtime
        assert Path(final_ws["takes"]["t2_new"]["video"]).read_bytes() == b"gpu-rendered-scene2"
        assert Path(final_ws["takes"]["t4_new"]["video"]).read_bytes() == b"gpu-rendered-scene4"
        assert Path(final_ws["takes"]["t5_new"]["video"]).read_bytes() == b"gpu-rendered-scene5"


def test_export_archive_cache_isolates_storyboard_takes_modes_and_validates(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "src")
    src_sb = StoryboardService(src_store, lambda: src_runtime)
    board_id = src_sb.create(
        "owner-a",
        "Cache Modes",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
    )
    board = src_sb.load("owner-a", board_id)
    sc0_id = board["scenes"][0]["id"]
    src_sb.update_scene("owner-a", board_id, sc0_id, prompt="Shot")
    videos = {}
    for tid in ("tk_old", "tk_cur"):
        vid = src_sb.output_path(f"{src_sb.take_prefix(board_id, sc0_id, tid)}.mp4")
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(f"vid-{tid}".encode())
        videos[tid] = vid
        b = src_sb.load("owner-a", board_id)
        src_sb.record_take(
            "owner-a", board_id, sc0_id, tid, video=str(vid), latents={"latent": None}, seed=1,
            inputs=sb_model.scene_inputs(b, 0),
        )
    src_sb.use_take("owner-a", board_id, sc0_id, "tk_cur")

    app = FastAPI()
    install_project_transfer_routes(app, store=src_store, runtime_config=lambda: src_runtime)
    with _serve_fastapi(app) as base_url:
        r_all = httpx.get(f"{base_url}/api/projects/transfer/export", params={"kind": "storyboard", "id": board_id})
        r_use = httpx.get(
            f"{base_url}/api/projects/transfer/export",
            params={"kind": "storyboard", "id": board_id, "storyboard_takes": "in_use"},
        )
        r_none = httpx.get(
            f"{base_url}/api/projects/transfer/export",
            params={"kind": "storyboard", "id": board_id, "storyboard_takes": "none"},
        )
        assert r_all.status_code == 200 and r_use.status_code == 200 and r_none.status_code == 200
        assert len(r_all.content) > len(r_use.content) > len(r_none.content)

        # Saving scores changes the review files without updating the storyboard row.
        for tid, score in (("tk_old", 75), ("tk_cur", 92)):
            save_decision(videos[tid], {"status": DONE, "score": score})
        old_review = f"takes/{review_path(videos['tk_old']).name}"
        current_review = f"takes/{review_path(videos['tk_cur']).name}"
        for mode, expected in (
            ("all", {old_review: 75, current_review: 92}),
            ("in_use", {current_review: 92}),
            ("none", {}),
        ):
            response = httpx.get(
                f"{base_url}/api/projects/transfer/export",
                params={"kind": "storyboard", "id": board_id, "storyboard_takes": mode},
            )
            assert response.status_code == 200
            with zipfile.ZipFile(BytesIO(response.content)) as archive:
                scores = {
                    name: json.loads(archive.read(name))["score"]
                    for name in archive.namelist()
                    if name in {old_review, current_review}
                }
            assert scores == expected

        bad_export = httpx.get(
            f"{base_url}/api/projects/transfer/export",
            params={"kind": "storyboard", "id": board_id, "storyboard_takes": "invalid"},
        )
        assert bad_export.status_code == 400
        bad_delta = httpx.post(
            f"{base_url}/api/projects/transfer/delta",
            json={"kind": "storyboard", "id": board_id, "storyboard_takes": "invalid"},
        )
        assert bad_delta.status_code == 400
        bad_import = httpx.post(
            f"{base_url}/api/projects/transfer/import",
            json={"url": base_url, "items": [{"kind": "storyboard", "id": board_id}], "storyboard_takes": "invalid"},
        )
        assert bad_import.status_code == 400


def test_clear_history_takes_across_all_four_project_kinds_and_batch_route(tmp_path: Path):
    from h3_app.dubbing import lip_sync as dub_ls

    runtime, store = _make_workspace(tmp_path / "ws")

    # 1. Soundstage project + published Media mp3/mp4 + stale drama3 take
    takes_dir = takes_root(runtime)
    takes_dir.mkdir(parents=True, exist_ok=True)
    key_active = "a" * 32
    key_dub_shared = "b" * 32
    key_stale = "c" * 32
    for key in (key_active, key_dub_shared, key_stale):
        (takes_dir / f"{key}.wav").write_bytes(f"wav-{key}".encode())

    ss_dir = runtime.outputs_dir / "drama3"
    ss_dir.mkdir(parents=True, exist_ok=True)
    ss_mix = ss_dir / "story_mix.mp3"
    ss_mix.write_bytes(b"mix-mp3")
    write_snapshot(ss_mix, {"family": "Drama 3", "settings": {"chunks": [{"take": key_active}]}})
    ss_media_vid = runtime.outputs_dir / "h3" / "story_illustrated_00001.mp4"
    ss_media_vid.parent.mkdir(parents=True, exist_ok=True)
    ss_media_vid.write_bytes(b"media-video")
    store.save_soundstage_project("Stage One", {"text": "Mia: Hi"})
    store.mark_soundstage_generated("Stage One", str(ss_mix))

    # 2. Storyboard project + unused take + branched board sharing a file
    sb_service = StoryboardService(store, lambda: runtime)
    board_id = sb_service.create(
        "owner-a",
        "Board One",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
    )
    sc0_id = sb_service.load("owner-a", board_id)["scenes"][0]["id"]
    sb_service.update_scene("owner-a", board_id, sc0_id, prompt="Scene")
    sb_vids = {}
    for tid in ("t_old", "t_keep"):
        vid = sb_service.output_path(f"{sb_service.take_prefix(board_id, sc0_id, tid)}.mp4")
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(f"sb-{tid}".encode())
        write_snapshot(vid, {"tid": tid})
        board_cur = sb_service.load("owner-a", board_id)
        sb_service.record_take(
            "owner-a", board_id, sc0_id, tid, video=str(vid), latents={"latent": None}, seed=1,
            inputs=sb_model.scene_inputs(board_cur, 0),
        )
        sb_vids[tid] = vid
    sb_service.use_take("owner-a", board_id, sc0_id, "t_keep")
    sb_media_export = runtime.output_dir / "h3" / "Board_One_exported.mp4"
    sb_media_export.parent.mkdir(parents=True, exist_ok=True)
    sb_media_export.write_bytes(b"sb-media-export")

    # 3. Dubbing project + lip-sync shot takes + dubbing output + shared drama3 take key
    with _using_workspace_env(runtime):
        src_video = tmp_path / "dub_src.mp4"
        src_video.write_bytes(b"src-mp4")
        dub_session = dub_sessions.create(runtime, src_video, video=True)
        dub_dir = runtime.outputs_dir / "dubbing"
        dub_dir.mkdir(parents=True, exist_ok=True)
        dub_mp4 = dub_dir / "dub_out.mp4"
        dub_mp4.write_bytes(b"dub-mp4")
        dub_session.data["last_output"] = str(dub_mp4)
        dub_session.data["last_take_keys"] = [key_dub_shared]
        dub_session.save()
        dubbing_projects.save(runtime, "Dub One", dub_session.id, src_video, {"target_language": "Spanish"})

        folder = dub_results.player_folder(dub_mp4)
        folder.mkdir(parents=True, exist_ok=True)
        takes_ls_dir = folder / "lip_sync_takes"
        cache_ls_dir = folder / "lip_sync_cache"
        takes_ls_dir.mkdir(parents=True, exist_ok=True)
        cache_ls_dir.mkdir(parents=True, exist_ok=True)
        (takes_ls_dir / "old_prev.mp4").write_bytes(b"old-prev")
        (takes_ls_dir / "keep_prev.mp4").write_bytes(b"keep-prev")
        (cache_ls_dir / "old_cache.mp4").write_bytes(b"old-cache")
        (cache_ls_dir / "keep_cache.mp4").write_bytes(b"keep-cache")
        dub_ls.save_lip_sync_takes(dub_mp4, {
            "version": 1,
            "dub": dub_mp4.name,
            "shots": {
                "0:speaker1": {
                    "active_take_id": "take-2",
                    "takes": [
                        {"id": "take-1", "number": 1, "preview_file": "old_prev.mp4",
                         "windows": [{"cache_file": "old_cache.mp4"}]},
                        {"id": "take-2", "number": 2, "preview_file": "keep_prev.mp4",
                         "windows": [{"cache_file": "keep_cache.mp4"}]},
                    ],
                },
            },
        })

    # 4. Remake project + active/old takes + Media export
    remake_src = tmp_path / "remake_src.mp4"
    remake_src.write_bytes(b"remake-src")
    remake_mgr = RemakeProjects(runtime.output_dir)
    remake_proj = remake_mgr.create(
        "owner-a",
        "remake-key-1",
        str(remake_src),
        {"name": "Remake One", "start": 0.0, "frames": 24, "width": 832, "height": 480, "mix": 0},
        [{"own": [0, 24], "render": [0, 24], "hold": 0, "kind": "start"}],
    )
    remake_folder = Path(remake_proj["folder"])
    rem_old = remake_folder / "win0_old.mp4"
    rem_keep = remake_folder / "win0_keep.mp4"
    for p in (rem_old, rem_keep):
        p.write_bytes(b"rem-vid")
        write_snapshot(p, {"win": 0})
    remake_mgr.edit(remake_proj, lambda cur: cur.update(windows=[{"index": 0, "take": str(rem_keep)}]))
    rem_media = runtime.output_dir / "h3" / "remake_final.mp4"
    rem_media.write_bytes(b"remake-media")

    app = FastAPI()
    install_project_transfer_routes(app, store=store, runtime_config=lambda: runtime)
    with _serve_fastapi(app) as base_url:
        # Clear single Storyboard via manage endpoint
        single_resp = httpx.post(
            f"{base_url}/api/projects/manage/clear-takes",
            json={"kind": "storyboard", "id": board_id},
        )
        assert single_resp.status_code == 200, single_resp.text
        assert single_resp.json()["removed_takes"] == 1
        assert not sb_vids["t_old"].exists()
        assert sb_vids["t_keep"].is_file()
        assert sb_media_export.is_file()

        # Batch clear remaining 3 kinds via manage endpoint
        batch_resp = httpx.post(
            f"{base_url}/api/projects/manage/clear-takes",
            json={
                "items": [
                    {"kind": "soundstage", "id": "Stage One"},
                    {"kind": "dubbing", "id": "Dub One"},
                    {"kind": "remake", "id": remake_proj["key"]},
                ],
            },
        )
        assert batch_resp.status_code == 200, batch_resp.text
        outcome = batch_resp.json()
        assert outcome["cleared_projects"] == 3
        assert outcome["failed_projects"] == 0

    # Verify Soundstage preserved active + dub-shared take and Media files, removed stale take
    assert (takes_dir / f"{key_active}.wav").is_file()
    assert (takes_dir / f"{key_dub_shared}.wav").is_file()
    assert not (takes_dir / f"{key_stale}.wav").exists()
    assert ss_mix.is_file() and ss_media_vid.is_file()

    # Verify Dubbing preserved active lip-sync take and dub output
    assert dub_mp4.is_file()
    assert not (takes_ls_dir / "old_prev.mp4").exists()
    assert (takes_ls_dir / "keep_prev.mp4").is_file()
    assert not (cache_ls_dir / "old_cache.mp4").exists()
    assert (cache_ls_dir / "keep_cache.mp4").is_file()

    # Verify Remake preserved active take and Media export
    assert not rem_old.exists()
    assert not snapshot_path(rem_old).exists()
    assert rem_keep.is_file()
    assert snapshot_path(rem_keep).is_file()
    assert rem_media.is_file()


def test_clear_history_takes_protects_legacy_unnamed_and_line_key_dubbing_sessions(tmp_path: Path):
    from h3_app.drama3.serving import generate as d3_generate, takes as take_store
    from h3_app.dubbing import pipeline as dub_pipeline, text as dub_text

    runtime, store = _make_workspace(tmp_path / "ws")
    takes_dir = takes_root(runtime)
    takes_dir.mkdir(parents=True, exist_ok=True)

    with _using_workspace_env(runtime):
        # 1. Pre-aa76daa named Dubbing project with segments + references/clip_*.wav, but no last_take_keys
        legacy_src = tmp_path / "legacy_src.mp4"
        legacy_src.write_bytes(b"legacy-mp4")
        legacy_session = dub_sessions.create(runtime, legacy_src, video=True)
        legacy_seg = {
            "start": 0.0,
            "end": 3.5,
            "speaker": "SPEAKER_00",
            "source": "Hello world",
            "translation": "Hola mundo",
            "dub": True,
        }
        legacy_session.data["segments"] = [legacy_seg]
        legacy_session.data["pipeline"] = "Local: Qwen3-ASR + aligner + Hy-MT"
        legacy_session.save()
        legacy_clip = legacy_session.root / "references" / "clip_0.000_3.500.wav"
        legacy_clip.parent.mkdir(parents=True, exist_ok=True)
        legacy_clip.write_bytes(b"RIFF-legacy-ref")
        legacy_digest = d3_generate._reference_digest(legacy_clip)
        t, p, k = dub_pipeline.VOICE_PRESETS["Balance"]
        legacy_key = take_store.take_key(
            speaker="dub:SPEAKER_00",
            text="Hola mundo",
            reference=legacy_digest,
            transcript="Hello world",
            sampling={"temperature": t, "top_p": p, "top_k": k},
            max_new_tokens=d3_generate.frame_budget("Hola mundo", d3_generate.MAX_FRAMES),
        )
        (takes_dir / f"{legacy_key}.wav").write_bytes(b"RIFF-legacy-take")
        dubbing_projects.save(runtime, "Legacy Dub", legacy_session.id, legacy_src, {"target_language": "Spanish"})

        # 2. Unnamed recent session in sessions_dir (e.g. from Preview before saving as a named project)
        unnamed_src = tmp_path / "unnamed_src.mp4"
        unnamed_src.write_bytes(b"unnamed-mp4")
        unnamed_session = dub_sessions.create(runtime, unnamed_src, video=True)
        unnamed_seg = {
            "start": 1.0,
            "end": 4.0,
            "speaker": "SPEAKER_01",
            "source": "Good morning",
            "translation": "Buenos dias",
            "dub": True,
        }
        unnamed_session.data["segments"] = [unnamed_seg]
        unnamed_session.save()
        unnamed_key = "d" * 32
        (takes_dir / f"{unnamed_key}.wav").write_bytes(b"RIFF-unnamed-take")
        dub_pipeline._record_line_take_keys(
            unnamed_session,
            [dub_pipeline._Line(0, unnamed_seg, unnamed_src, "Good morning", key=unnamed_key, take=[1.0])],
        )
        # Ensure _record_line_take_keys also cleared no stale marks and persisted line_take_keys
        reloaded_unnamed = dub_sessions.load(runtime, unnamed_session.id)
        assert reloaded_unnamed.data[dub_text.LINE_TAKE_KEYS][0]["reason"] == unnamed_key

        # 3. Orphaned take not referenced by any project or recent session
        orphan_key = "e" * 32
        (takes_dir / f"{orphan_key}.wav").write_bytes(b"RIFF-orphan")

        outcome = clear_local_project_history_takes("dubbing", "Legacy Dub", store=store, runtime=runtime)
        assert outcome["kept_takes"] == 1
        assert outcome["removed_takes"] == 1
        assert (takes_dir / f"{legacy_key}.wav").is_file()
        assert (takes_dir / f"{unnamed_key}.wav").is_file()
        assert not (takes_dir / f"{orphan_key}.wav").exists()


def test_clear_history_takes_refuses_active_jobs_and_batches_around_busy_projects(tmp_path: Path):
    from h3_app.jobs import JOBS, Job

    runtime, store = _make_workspace(tmp_path / "ws")
    sb_service = StoryboardService(store, lambda: runtime)
    board_id = sb_service.create(
        "owner-a",
        "Busy Board",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
    )

    remake_src = tmp_path / "remake_src.mp4"
    remake_src.write_bytes(b"remake-src")
    remake_mgr = RemakeProjects(runtime.output_dir)
    remake_proj = remake_mgr.create(
        "owner-a",
        "remake-idle-1",
        str(remake_src),
        {"name": "Idle Remake", "start": 0.0, "frames": 24, "width": 832, "height": 480, "mix": 0},
        [{"own": [0, 24], "render": [0, 24], "hold": 0, "kind": "start"}],
    )
    stale_take = Path(remake_proj["folder"]) / "w01_stale.mp4"
    stale_take.write_bytes(b"stale-remake")

    active_job = Job("owner-a", "storyboard")
    active_job.snapshot_json = json.dumps(["scene", board_id, None, None])
    with JOBS.lock:
        JOBS.records[active_job.id] = active_job
    try:
        with pytest.raises(H3Error, match="Wait for this storyboard's run"):
            clear_local_project_history_takes("storyboard", board_id, store=store, runtime=runtime)

        batch = clear_local_projects_history_takes(
            [("storyboard", board_id), ("remake", remake_proj["key"])],
            store=store,
            runtime=runtime,
        )
        assert batch["failed_projects"] == 1
        assert batch["cleared_projects"] == 1
        assert batch["results"][0]["error"]
        assert not stale_take.exists()
    finally:
        with JOBS.lock:
            JOBS.records.pop(active_job.id, None)


def test_export_range_resume_skips_stamp_and_does_not_block_behind_concurrent_build(tmp_path: Path, monkeypatch):
    from h3_ui import project_transfer as transfer_routes

    runtime, store = _make_workspace(tmp_path / "src")
    h3_dir = runtime.output_dir / "h3"
    h3_dir.mkdir(parents=True, exist_ok=True)
    for name in ("Fast A", "Slow B"):
        audio = h3_dir / f"{name.replace(' ', '_')}.wav"
        audio.write_bytes(os.urandom(64 << 10))
        store.save_soundstage_project(name, {"text": f"[Host] {name}"})
        store.mark_soundstage_generated(name, str(audio))

    stamp_calls: list[str] = []
    real_stamp = transfer_routes.project_export_stamp

    def counting_stamp(kind: str, project_id: str, **kwargs) -> str:
        stamp_calls.append(project_id)
        return real_stamp(kind, project_id, **kwargs)

    slow_entered = threading.Event()
    release_slow = threading.Event()
    real_export = transfer_routes.export_project_archive

    def gated_export(kind: str, project_id: str, destination: Path, **kwargs) -> Path:
        if project_id == "Slow B":
            slow_entered.set()
            assert release_slow.wait(timeout=5.0)
        return real_export(kind, project_id, destination, **kwargs)

    monkeypatch.setattr(transfer_routes, "project_export_stamp", counting_stamp)
    monkeypatch.setattr(transfer_routes, "export_project_archive", gated_export)

    app = FastAPI()
    install_project_transfer_routes(app, store=store, runtime_config=lambda: runtime)
    with _serve_fastapi(app) as base_url:
        first = httpx.get(
            f"{base_url}/api/projects/transfer/export",
            params={"kind": "soundstage", "id": "Fast A"},
            headers={"Range": "bytes=0-1023"},
        )
        assert first.status_code == 206
        etag = first.headers["etag"]
        assert stamp_calls == ["Fast A"]

        slow_resp_holder: list[httpx.Response] = []
        slow_thread = threading.Thread(
            target=lambda: slow_resp_holder.append(
                httpx.get(
                    f"{base_url}/api/projects/transfer/export",
                    params={"kind": "soundstage", "id": "Slow B"},
                )
            ),
            daemon=True,
        )
        slow_thread.start()
        assert slow_entered.wait(timeout=5.0)

        # While Slow B is actively building its zip, Fast A's Range tail resumes immediately in O(1)
        # without waiting on Slow B or re-evaluating project_export_stamp.
        t0 = time.monotonic()
        tail = httpx.get(
            f"{base_url}/api/projects/transfer/export",
            params={"kind": "soundstage", "id": "Fast A"},
            headers={"Range": "bytes=1024-", "If-Range": etag},
        )
        elapsed = time.monotonic() - t0
        assert tail.status_code == 206
        assert elapsed < 1.0
        assert stamp_calls.count("Fast A") == 1
        assert zipfile.is_zipfile(BytesIO(first.content + tail.content))

        release_slow.set()
        slow_thread.join(timeout=5.0)
        assert slow_resp_holder and slow_resp_holder[0].status_code == 200


def test_parallel_prefix_extraction_and_out_of_order_pull_pipeline(tmp_path: Path, monkeypatch):
    from h3_app import project_transfer as pt_mod

    src_runtime, src_store = _make_workspace(tmp_path / "src")
    dst_runtime, dst_store = _make_workspace(tmp_path / "dst")

    # Storyboard with 10 takes (>=8 triggers parallel prefix extraction for both new dir and overwrite).
    sb_service = StoryboardService(src_store, lambda: src_runtime)
    board_id = sb_service.create(
        "owner-s",
        "Parallel Takes Board",
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
    )
    board = sb_service.load("owner-s", board_id)
    sc0_id = board["scenes"][0]["id"]
    for idx in range(10):
        tid = f"tk_par_{idx}"
        prefix = sb_service.take_prefix(board_id, sc0_id, tid)
        vid = sb_service.output_path(f"{prefix}.mp4")
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(os.urandom(40_000))
        write_snapshot(vid, {"family": "MiniMax H3", "settings": {"prompt": f"Take {idx}"}})
        sb_service.record_take(
            "owner-s",
            board_id,
            sc0_id,
            tid,
            video=str(vid),
            latents={"latent": None},
            seed=idx,
            inputs=sb_model.scene_inputs(sb_service.load("owner-s", board_id), 0),
        )

    for idx in range(3):
        src_store.save_soundstage_project(f"Quick Stage {idx}", {"text": f"[Host] Fast {idx}"})

    sb_started = threading.Event()
    stage_imported = threading.Event()
    real_import_archive = pt_mod.remote.import_project_archive

    def tracking_import_archive(archive_path: Path, **kwargs):
        res = real_import_archive(archive_path, **kwargs)
        if res["kind"] == "soundstage" and res["source_id"] == "Quick Stage 1":
            stage_imported.set()
        return res

    monkeypatch.setattr(pt_mod.remote, "import_project_archive", tracking_import_archive)

    remote_app = FastAPI()

    @remote_app.middleware("http")
    async def delay_first_storyboard(request: Request, call_next):
        if request.url.path == "/api/projects/transfer/export" and request.query_params.get("id") == board_id:
            sb_started.set()
            import asyncio

            # Hold Storyboard download until Quick Stage 0 and 1 have ALREADY downloaded AND imported!
            for _ in range(40):
                if stage_imported.is_set():
                    break
                await asyncio.sleep(0.02)
        return await call_next(request)

    install_project_transfer_routes(remote_app, store=src_store, runtime_config=lambda: src_runtime)
    with _serve_fastapi(remote_app) as remote_url:
        selections = [
            ("storyboard", board_id, "Parallel Takes Board"),
            ("soundstage", "Quick Stage 0", "Quick Stage 0"),
            ("soundstage", "Quick Stage 1", "Quick Stage 1"),
            ("soundstage", "Quick Stage 2", "Quick Stage 2"),
        ]
        results = import_remote_projects(
            remote_url,
            selections,
            store=dst_store,
            runtime=dst_runtime,
            conflict="rename",
        )
        assert stage_imported.is_set()
        assert [(r["kind"], r["source_id"], r["status"]) for r in results] == [
            ("storyboard", board_id, "imported"),
            ("soundstage", "Quick Stage 0", "imported"),
            ("soundstage", "Quick Stage 1", "imported"),
            ("soundstage", "Quick Stage 2", "imported"),
        ]
        imported_board = dst_store.storyboard(None, board_id)
        assert len(imported_board["takes"]) == 10

        # Overwrite with 1 modified take exercises parallel stage_prefix in-place reuse + staging.
        new_tid = "tk_par_extra"
        new_vid = sb_service.output_path(f"{sb_service.take_prefix(board_id, sc0_id, new_tid)}.mp4")
        new_vid.write_bytes(os.urandom(32_000))
        sb_service.record_take(
            "owner-s",
            board_id,
            sc0_id,
            new_tid,
            video=str(new_vid),
            latents={"latent": None},
            seed=99,
            inputs=sb_model.scene_inputs(sb_service.load("owner-s", board_id), 0),
        )
        overwritten = import_remote_projects(
            remote_url,
            [("storyboard", board_id, "Parallel Takes Board")],
            store=dst_store,
            runtime=dst_runtime,
            conflict="overwrite",
        )
        assert overwritten[0]["status"] == "overwritten"
        assert overwritten[0]["reused_files"] >= 10
        assert len(dst_store.storyboard(None, board_id)["takes"]) == 11


def test_tailscale_push_multipart_skip_precheck_and_batched_commit(tmp_path: Path, monkeypatch):
    from h3_app import project_transfer as pt_mod
    from h3_app.project_transfer import remote
    from h3_app.project_transfer.tailscale import DEFAULT_TAG, Peer, Tailscale

    # 1. Verify Tailscale peer discovery caches status() calls and refreshes on demand / miss.
    monkeypatch.delenv("H3_TAILSCALE_WORKSHOP_TAG", raising=False)
    status_calls = 0
    peer_map: dict[str, dict] = {
        "one": {
            "Online": True,
            "Tags": [DEFAULT_TAG],
            "ID": "one",
            "HostName": "ws-one",
            "DNSName": "ws-one.tail1.ts.net.",
            "TailscaleIPs": ["100.64.0.10"],
        }
    }
    ts = Tailscale.__new__(Tailscale)
    ts._peers_lock = threading.Lock()
    ts._peers_cache = None
    ts.proxy = "http://127.0.0.1:1055"

    def fake_status():
        nonlocal status_calls
        status_calls += 1
        return {"Peer": peer_map}

    monkeypatch.setattr(ts, "status", fake_status)
    monkeypatch.setattr("h3_app.project_transfer.tailscale.client", lambda: ts)
    assert ts.peers() == [Peer("one", "ws-one", "http://ws-one.tail1.ts.net:17680")]
    assert ts.peers() == [Peer("one", "ws-one", "http://ws-one.tail1.ts.net:17680")]
    assert status_calls == 1  # Served from TTL cache
    peer_map["two"] = {
        "Online": True,
        "Tags": [DEFAULT_TAG],
        "ID": "two",
        "HostName": "ws-two",
        "DNSName": "ws-two.tail1.ts.net.",
        "TailscaleIPs": ["100.64.0.11"],
    }
    from h3_app.project_transfer.tailscale import peer_target

    # Looking up newly online peer "two" misses cache and refreshes automatically.
    found_peer, found_proxy = peer_target("two")
    assert found_peer.id == "two" and found_proxy == "http://127.0.0.1:1055"
    assert status_calls == 2

    # 2. Verify Tailscale push multipart upload, 0-byte skip precheck, and single batched commit.
    monkeypatch.setattr(pt_mod, "_PARALLEL_UPLOAD_MIN_BYTES", 64 << 10)
    monkeypatch.setattr(pt_mod, "_retry_sleep_seconds", lambda *_a, **_kw: 0.01)

    src_runtime, src_store = _make_workspace(tmp_path / "studio")
    ws_runtime, ws_store = _make_workspace(tmp_path / "workshop")
    h3_dir = src_runtime.output_dir / "h3"
    h3_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        audio = h3_dir / f"push_{idx}.wav"
        audio.write_bytes(os.urandom(180_000))
        src_store.save_soundstage_project(f"Push {idx}", {"text": f"[Host] Episode {idx}"})
        src_store.mark_soundstage_generated(f"Push {idx}", str(audio))

    commits = Mock()
    part_offsets: list[int] = []
    drop_first_part = True
    put_upload_bytes = 0

    ws_app = FastAPI()

    @ws_app.middleware("http")
    async def inspect_workshop_traffic(request: Request, call_next):
        nonlocal drop_first_part, put_upload_bytes
        if request.url.path == "/api/projects/transfer/upload/part":
            offset = int(request.query_params.get("offset", "0"))
            part_offsets.append(offset)
            if offset > 0 and drop_first_part:
                drop_first_part = False
                return JSONResponse({"detail": "Transient gateway error"}, status_code=503)
        if request.url.path == "/api/projects/transfer/upload" and request.method == "PUT":
            body = await request.body()
            put_upload_bytes += len(body)
        return await call_next(request)

    install_project_transfer_routes(
        ws_app, store=ws_store, runtime_config=lambda: ws_runtime, on_imported=commits, private_workshop=True
    )

    with _serve_fastapi(ws_app) as ws_url:
        monkeypatch.setattr(remote, "http_client_options", lambda _proxy: {"follow_redirects": False, "trust_env": False})

        # Multi-item push uses multipart upload (/init + parallel /part + /complete) and commits ONCE!
        pushed = remote.push_remote_projects(
            ws_url,
            [("soundstage", "Push 0"), ("soundstage", "Push 1"), ("soundstage", "Push 2")],
            store=src_store,
            runtime=src_runtime,
            conflict="rename",
            storyboard_takes="all",
            proxy="http://127.0.0.1:1055",
            progress=lambda _msg: None,
        )
        assert [r["status"] for r in pushed] == ["imported", "imported", "imported"]
        assert commits.call_count == 1
        assert len(part_offsets) >= 7  # 3 archives x >=2 parts + 1 transient 503 retry
        assert put_upload_bytes == 0  # All 3 used multipart /upload/part

        # Pushing with conflict="skip" resolves via lightweight precheck with 0 bytes uploaded and 0 commits!
        part_offsets.clear()
        skipped = remote.push_remote_projects(
            ws_url,
            [("soundstage", "Push 0"), ("soundstage", "Push 1"), ("soundstage", "Push 2")],
            store=src_store,
            runtime=src_runtime,
            conflict="skip",
            storyboard_takes="all",
            proxy="http://127.0.0.1:1055",
            progress=lambda _msg: None,
        )
        assert [r["status"] for r in skipped] == ["skipped", "skipped", "skipped"]
        assert part_offsets == []
        assert put_upload_bytes == 0
        assert commits.call_count == 1

        # Modifying Push 0 only and pushing [Push 0, Push 1 (up_to_date)] still commits via /upload/commit!
        with src_store.edit_soundstage_project("Push 0") as payload:
            payload["text"] = "[Host] Episode 0 revised"
        mixed = remote.push_remote_projects(
            ws_url,
            [("soundstage", "Push 0"), ("soundstage", "Push 1")],
            store=src_store,
            runtime=src_runtime,
            conflict="overwrite",
            storyboard_takes="all",
            proxy="http://127.0.0.1:1055",
            progress=lambda _msg: None,
        )
        assert [r["status"] for r in mixed] == ["overwritten", "up_to_date"]
        assert commits.call_count == 2
        assert ws_store.soundstage_project("Push 0")[0]["text"] == "[Host] Episode 0 revised"


def test_tailscale_raw_tcp_serve_and_peer_link_metadata(monkeypatch):
    from h3_app.project_transfer.tailscale import DEFAULT_TAG, PORT, Tailscale

    monkeypatch.delenv("H3_TAILSCALE_WORKSHOP_TAG", raising=False)
    ts = Tailscale.__new__(Tailscale)
    ts._peers_lock = threading.Lock()
    ts._peers_cache = None

    commands: list[tuple[str, ...]] = []
    monkeypatch.setattr(ts, "run", lambda *args, **_kw: (commands.append(args), "")[1])
    ts.serve(8123)
    assert commands == [
        ("serve", "reset"),
        ("serve", "--bg", f"--tcp={PORT}", "tcp://127.0.0.1:8123"),
    ]

    monkeypatch.setattr(ts, "status", lambda: {"Peer": {
        "p2p": {
            "Online": True, "Tags": [DEFAULT_TAG], "ID": "p2p", "HostName": "ws-direct",
            "DNSName": "ws-direct.tail1.ts.net.", "TailscaleIPs": ["100.64.0.20"],
            "CurAddr": "203.0.113.10:41641", "Relay": "nyc",
        },
        "relayed": {
            "Online": True, "Tags": [DEFAULT_TAG], "ID": "relayed", "HostName": "ws-relay",
            "DNSName": "ws-relay.tail1.ts.net.", "TailscaleIPs": ["100.64.0.21"],
            "CurAddr": "", "Relay": "sfo",
        },
    }})
    peers = {p.id: p for p in ts.peers(refresh=True)}
    assert peers["p2p"].direct is True and peers["p2p"].relay == "nyc"
    assert peers["relayed"].direct is False and peers["relayed"].relay == "sfo"


def test_podcast_project_transfer_roundtrip_delta_and_speakers(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from h3_app.audio import pcm as audio_pcm, speakers as shared_speakers
    from h3_app.podcast import post as podcast_post, schema as podcast_schema
    from h3_app.project_transfer import remote

    monkeypatch.delenv("H3_WORKSPACE_DIR", raising=False)
    src_runtime, src_store = _make_workspace(tmp_path / "studio")
    dst_runtime, dst_store = _make_workspace(tmp_path / "workshop")

    assert normalize_server_url("https://example.modal.run/podcast") == "https://example.modal.run"

    # Create two shared speaker presets on Studio and bind them to a Podcast project.
    ref_wav = tmp_path / "ref.wav"
    import numpy as np
    t = np.linspace(0.0, 0.4, int(0.4 * 24000), endpoint=False, dtype=np.float32)
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    audio_pcm.write_wav(tone, 24000, ref_wav)
    preset_a = shared_speakers.save_speaker("PodHostA", ref_wav, "Hello from A", src_runtime, group="Podcast")
    preset_b = shared_speakers.save_speaker("PodHostB", ref_wav, "Hello from B", src_runtime, group="Podcast")

    src_pods = podcast_schema.PodcastStore.for_runtime(src_runtime)
    proj = src_pods.create(example=True)
    pid = proj["project_id"]
    proj["speakers"]["host_a"]["preset_id"] = preset_a.key
    proj["speakers"]["host_b"]["preset_id"] = preset_b.key
    proj["scenes"] = proj["scenes"][:2]
    src_pods.save(proj)

    pdir = src_pods.project_dir(pid)
    sc1_payload = os.urandom(256 << 10)
    sc2_payload = os.urandom(256 << 10)
    for sid, payload_bytes in (("sc_01", sc1_payload), ("sc_02", sc2_payload)):
        sdir = pdir / "scenes" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "host_a.wav").write_bytes(payload_bytes)
        (sdir / "host_b.wav").write_bytes(payload_bytes)
    # Create derived export/ and .mp3_cache/ files that must be skipped on transfer.
    (pdir / "export").mkdir(parents=True, exist_ok=True)
    (pdir / "export" / "podcast_master_stereo.wav").write_bytes(b"derived-master" * 1000)
    (pdir / "export" / f"{pid}_production_bundle.zip").write_bytes(b"derived-zip" * 1000)
    (pdir / podcast_post.MP3_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    (pdir / podcast_post.MP3_CACHE_DIR / "cached.mp3").write_bytes(b"mp3cache" * 100)

    listed = list_local_projects(src_store, src_runtime)
    assert any(item["kind"] == "podcast" and item["id"] == pid for item in listed)

    # Export archive skips derived export/ and .mp3_cache/, but bundles scenes/ and speakers/.
    archive_file = tmp_path / "pod.zip"
    export_project_archive("podcast", pid, archive_file, store=src_store, runtime=src_runtime)
    with zipfile.ZipFile(archive_file, "r") as zf:
        names = set(zf.namelist())
        assert "scenes/sc_01/host_a.wav" in names
        assert "scenes/sc_02/host_b.wav" in names
        assert not any(n.startswith("export/") or ".mp3_cache" in n for n in names)
        assert any(n.startswith("speakers/") for n in names)

    # Round-trip push + incremental overwrite + up_to_date via FastAPI transfer routes.
    app = FastAPI()
    install_project_transfer_routes(app, store=dst_store, runtime_config=lambda: dst_runtime)
    with TestClient(app) as client:
        client_type = httpx.Client
        uploads: list[int] = []

        def forward(request):
            if request.method == "PUT":
                uploads.append(len(request.content))
            resp = client.request(
                request.method,
                request.url.raw_path.decode(),
                headers=request.headers,
                content=request.content,
            )
            return httpx.Response(resp.status_code, json=resp.json())

        monkeypatch.setattr(remote.httpx, "Client", lambda **_: client_type(transport=httpx.MockTransport(forward)))

        res1, = remote.push_remote_projects(
            "http://workshop.test",
            [("podcast", pid)],
            store=src_store,
            runtime=src_runtime,
            conflict="rename",
            storyboard_takes="all",
            progress=lambda _m: None,
        )
        assert res1["status"] == "imported"
        dst_pods = podcast_schema.PodcastStore.for_runtime(dst_runtime)
        imported = dst_pods.load(pid)
        assert imported["title"] == proj["title"]
        assert (dst_pods.project_dir(pid) / "scenes" / "sc_01" / "host_a.wav").read_bytes() == sc1_payload
        assert shared_speakers.load_speaker(preset_a.key, dst_runtime).name == "PodHostA"
        assert shared_speakers.load_speaker(preset_b.key, dst_runtime).name == "PodHostB"

        # Identical overwrite push reports up_to_date with zero uploads.
        res2, = remote.push_remote_projects(
            "http://workshop.test",
            [("podcast", pid)],
            store=src_store,
            runtime=src_runtime,
            conflict="overwrite",
            storyboard_takes="all",
            progress=lambda _m: None,
        )
        assert res2["status"] == "up_to_date"
        assert len(uploads) == 1

        # Modify only sc_02's director tweak (no audio change) -> delta push reuses ALL stem bytes!
        src_pods.edit(pid, lambda p: p["scenes"][1].__setitem__("director_tweak", "More energy"))
        res3, = remote.push_remote_projects(
            "http://workshop.test",
            [("podcast", pid)],
            store=src_store,
            runtime=src_runtime,
            conflict="overwrite",
            storyboard_takes="all",
            progress=lambda _m: None,
        )
        assert res3["status"] == "overwritten"
        assert res3["reused_bytes"] >= len(sc1_payload) * 4
        assert uploads[1] < uploads[0] // 10
        assert dst_pods.load(pid)["scenes"][1]["director_tweak"] == "More energy"

    # Skip, rename, clear history takes, and delete local project.
    skipped = import_project_archive(archive_file, store=dst_store, runtime=dst_runtime, conflict="skip")
    assert skipped["status"] == "skipped"
    renamed = import_project_archive(archive_file, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert renamed["status"] == "renamed"
    assert renamed["target_id"] != pid

    renamed_local = rename_local_project("podcast", pid, "Renamed Episode", store=dst_store, runtime=dst_runtime)
    assert renamed_local["name"] == "Renamed Episode"
    assert dst_pods.load(pid)["title"] == "Renamed Episode"

    dst_pdir = dst_pods.project_dir(pid)
    (dst_pdir / podcast_post.MP3_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    (dst_pdir / podcast_post.MP3_CACHE_DIR / "old.mp3").write_bytes(b"old-cache")
    cleared = clear_local_project_history_takes("podcast", pid, store=dst_store, runtime=dst_runtime)
    assert cleared["removed_files"] == 1
    assert (dst_pdir / "scenes" / "sc_01" / "host_a.wav").is_file()

    delete_local_project("podcast", pid, store=dst_store, runtime=dst_runtime)
    assert all(item["id"] != pid for item in list_local_projects(dst_store, dst_runtime))




def test_avatar_project_lifecycle_and_delta(tmp_path: Path):
    from h3_app.vidu_s3 import projects as avatar
    from h3_app.project_transfer.service import build_project_export_plan, export_project_delta_archive
    from h3_app.project_transfer.catalog import inspect_local_project_for_delta, _build_local_lookup

    runtime, store = _make_workspace(tmp_path / "source")
    target, dest = _make_workspace(tmp_path / "target")
    src = dict(runtime=runtime, store=store)
    dst = dict(runtime=target, store=dest)
    root = store.root
    portrait = runtime.input_dir / "portrait.png"
    portrait.write_bytes(b"portrait")
    audio = runtime.input_dir / "voice.wav"
    audio.write_bytes(b"voice")
    draft = avatar.default_project("Demo")
    draft.update(portrait=str(portrait), audio=str(audio), engine="sensenova_realita",
                 reference_timeline=[{"start": 0, "images": [str(portrait)]}])
    pid = draft["id"]
    old = avatar.save_project(root, "artist", draft)
    for i in range(2):
        video = runtime.output_dir / f"take{i}.mp4"
        video.write_bytes(bytes([i]) * 512)
        latest = avatar.record_take(root, "artist", pid, video_path=video, variant="mini",
                                    resolution="544", duration=10, seed=i, width=544, height=544,
                                    draft_latent="local-only", kv_dir="local-cache")
    assert len(avatar.save_project(root, "artist", old)["takes"]) == 2
    saved = avatar.save_editor_project(root, "artist", {**old, "direction_brief": "updated"})
    assert saved["active_take"] == latest["active_take"]
    assert len(saved["takes"]) == 2
    assert saved["direction_brief"] == "updated"
    assert _build_local_lookup({"avatar"}, **src)("avatar", pid, None) == (pid, "Demo")
    assert list_local_projects(store, runtime)[0]["kind"] == "avatar"
    plan = build_project_export_plan("avatar", pid, compute_digests=True, **src)
    assert len(plan.files) == 4
    archive = export_project_archive("avatar", pid, tmp_path / "avatar.zip", **src)
    with zipfile.ZipFile(archive) as z:
        meta = z.read("project.json")
        assert b"local-only" not in meta and b"local-cache" not in meta
        assert str(tmp_path).encode() not in meta
    assert import_project_archive(archive, **dst)["status"] == "imported"
    restored = avatar.load_project(dest.root, "viewer", pid)
    assert restored["engine"] == "sensenova_realita"
    assert restored["reference_timeline"][0]["images"] == [restored["portrait"]]
    assert Path(restored["portrait"]).read_bytes() == b"portrait"
    assert Path(restored["audio"]).read_bytes() == b"voice"
    assert Path(restored["takes"][0]["video"]).read_bytes() == video.read_bytes()
    assert import_project_archive(archive, conflict="skip", **dst)["status"] == "skipped"
    assert import_project_archive(archive, conflict="rename", **dst)["status"] == "renamed"
    state = inspect_local_project_for_delta("avatar", pid, **dst)
    assert state.portable_digest == plan.portable_digest
    rename_local_project("avatar", pid, "Changed", **src)
    delta = export_project_delta_archive("avatar", pid, tmp_path / "delta.zip",
                                         known_digests=state.files_by_sha256, **src)
    with zipfile.ZipFile(delta) as z:
        assert not any(n.startswith("media/") for n in z.namelist())
    result = import_project_archive(delta, conflict="overwrite", expected_local_digest=state.portable_digest, **dst)
    assert result["status"] == "overwritten"
    assert avatar.load_project(dest.root, "viewer", pid)["name"] == "Changed"
    # Prepending a take must not repurpose an earlier take's path.
    new_video = runtime.output_dir / "new.mp4"
    new_video.write_bytes(b"latest")
    avatar.record_take(root, "artist", pid, video_path=new_video, variant="mini",
                       resolution="544", duration=10, seed=3, width=544, height=544)
    updated = export_project_archive("avatar", pid, tmp_path / "updated.zip", **src)
    import_project_archive(updated, conflict="overwrite", **dst)
    current = avatar.load_project(dest.root, "viewer", pid)
    assert current["takes"][1:] == restored["takes"]
    assert Path(restored["takes"][0]["video"]).read_bytes() == video.read_bytes()
    assert clear_local_project_history_takes("avatar", pid, **dst)["removed_takes"] == 2
    assert avatar.load_project(dest.root, "viewer", pid)["takes"] == current["takes"][:1]
    delete_local_project("avatar", pid, **dst)
    with pytest.raises(H3Error):
        avatar.save_editor_project(dest.root, "viewer", restored)


def test_avatar_project_missing_media_preserves_destination(tmp_path: Path):
    from h3_app.vidu_s3 import projects as avatar

    runtime, store = _make_workspace(tmp_path)
    data = avatar.save_project(store.root, "artist", avatar.default_project("Original"))
    pid = data["id"]
    archive = export_project_archive("avatar", pid, tmp_path / "good.zip", runtime=runtime, store=store)
    broken = tmp_path / "broken.zip"
    with zipfile.ZipFile(archive) as z, zipfile.ZipFile(broken, "w") as out:
        out.writestr("manifest.json", z.read("manifest.json"))
        out.writestr("project.json", json.dumps({**data, "portrait": "media/0.png"}))
    with pytest.raises(H3Error):
        import_project_archive(broken, runtime=runtime, store=store, conflict="overwrite")
    assert avatar.load_project(store.root, "artist", pid) == data


def test_podcast_music_stamp_invalidates_cached_archive(tmp_path: Path, monkeypatch):
    from h3_app.podcast.schema import PodcastStore
    from h3_ui.project_transfer import _ExportArchiveCache

    monkeypatch.delenv("H3_WORKSPACE_DIR", raising=False)
    runtime, store = _make_workspace(tmp_path)
    podcasts = PodcastStore.for_runtime(runtime)
    pid = podcasts.create()["project_id"]
    track = podcasts.project_dir(pid) / "music" / "theme.wav"
    track.parent.mkdir(exist_ok=True)
    cache = _ExportArchiveCache()
    try:
        for content in (b"first", b"updated", None):
            if content is None:
                track.unlink()
            else:
                track.write_bytes(content)
            path = cache.get_or_build("podcast", pid, runtime=runtime, store=store)
            with zipfile.ZipFile(path) as z:
                if content is None:
                    assert "music/theme.wav" not in z.namelist()
                else:
                    assert z.read("music/theme.wav") == content
    finally:
        cache.cleanup()


def test_avatar_project_http_push_skip_delta_and_pull(tmp_path: Path):
    from h3_app.vidu_s3 import projects as avatar
    from h3_app.project_transfer.remote import push_remote_projects

    runtime, store = _make_workspace(tmp_path / "studio")
    remote, dest = _make_workspace(tmp_path / "workshop")
    app = FastAPI()
    install_project_transfer_routes(app, store=dest, runtime_config=lambda: remote)
    portrait = runtime.input_dir / "face.png"
    portrait.write_bytes(b"portrait")
    data = avatar.save_project(store.root, "artist", {**avatar.default_project("Host"), "portrait": str(portrait)})
    pid = data["id"]
    selection = [("avatar", pid, "Host")]
    options = dict(runtime=runtime, store=store)
    with _serve_fastapi(app) as url:
        def push(mode):
            return push_remote_projects(url, selection, **options, conflict=mode, storyboard_takes="all",
                                        progress=lambda _: None)[0]

        assert push("rename")["status"] == "imported"
        assert push("skip")["status"] == "skipped"
        assert push("overwrite")["status"] == "up_to_date"
        avatar.save_editor_project(store.root, "artist", {"id": pid, "seed": 91})
        assert push("overwrite")["status"] == "overwritten"
        assert avatar.load_project(dest.root, "viewer", pid)["seed"] == 91
        avatar.rename_project(dest.root, "viewer", pid, "From Workshop")
        result = import_remote_projects(url, selection, conflict="overwrite", **options)
        assert result[0]["status"] == "overwritten"
        assert avatar.load_project(store.root, "artist", pid)["name"] == "From Workshop"


def test_avatar_project_index_cache_and_busy_guard(tmp_path, monkeypatch):
    from h3_app.vidu_s3 import projects as avatar
    from h3_app.take_cleanup import register_project_busy_check

    runtime, store = _make_workspace(tmp_path)
    opts = dict(store=store, runtime=runtime)
    data = avatar.save_project(store.root, "artist", avatar.default_project("Original"))
    pid = data["id"]
    broken = store.root / "avatar" / "artist" / "broken" / "project.json"
    broken.parent.mkdir()
    broken.write_text("[]")
    calls = []
    read = avatar._read_project

    def count(path):
        calls.append(path.parent.name)
        return read(path)

    monkeypatch.setattr(avatar, "_read_project", count)
    avatar.list_projects(store.root, "artist")[0]["name"] = "Changed locally"
    assert avatar.list_projects(store.root, "artist")[0]["name"] == "Original"
    assert calls.count(pid) == 1
    rename_local_project("avatar", pid, "Renamed", **opts)
    assert avatar.list_projects(store.root, "artist")[0]["name"] == "Renamed"
    app = FastAPI()
    register_project_busy_check(app, "avatar", lambda key: "Rendering" if key == pid else None)
    archive = export_project_archive("avatar", pid, tmp_path / "busy.zip", **opts)
    with pytest.raises(H3Error, match="Rendering"):
        import_project_archive(archive, conflict="overwrite", **opts)
    for operation in (delete_local_project, clear_local_project_history_takes):
        with pytest.raises(H3Error, match="Rendering"):
            operation("avatar", pid, **opts)
    assert avatar.load_project(store.root, "artist", pid)["name"] == "Renamed"
