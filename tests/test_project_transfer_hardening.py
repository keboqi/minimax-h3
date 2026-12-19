"""Regression tests for project transfer hardening: hostile paths, rollback, branch sharing, upload locking."""

from __future__ import annotations

import json
import os
import threading
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from h3_app.errors import H3Error
from h3_app.project_transfer import export_project_archive, import_project_archive
from h3_app.project_transfer import archive as transfer_archive
from h3_app.project_transfer import remote
from h3_app.project_transfer.dubbing import _validate_session_files
from h3_app.provenance import write_snapshot
from h3_app.remake.project import Projects as RemakeProjects
from h3_app.storyboard import StoryboardService, model as sb_model
from h3_ui import project_transfer as ui_transfer
from h3_ui.project_transfer import install_project_transfer_routes

from tests.test_project_transfer import _make_workspace, _serve_fastapi


@pytest.mark.parametrize("direction", ["push", "pull"])
def test_direct_video_transfer_skips_zip_and_roundtrips(tmp_path, monkeypatch, direction):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "destination")
    key = "a1b2c3d4e5f607080910"
    source = tmp_path / "video.mp4"
    source.write_bytes(os.urandom((9 << 20) + 37))
    project = RemakeProjects(src_runtime.output_dir).create(
        "owner", key, str(source), {"name": "Raw video"}, [{"render": [0, 24]}],
    )
    second = Path(project["folder"]) / "other.mov"
    second.write_bytes(b"test" * (2 << 20))
    original_pack = transfer_archive._pack_file
    original_extract = transfer_archive._extract_member_direct

    def pack(archive, entry, *args):
        assert entry.source.suffix not in {".mp4", ".mov"}
        return original_pack(archive, entry, *args)

    def extract(archive, info, destination):
        assert destination.suffix not in {".mp4", ".mov"}
        return original_extract(archive, info, destination)

    monkeypatch.setattr(transfer_archive, "_pack_file", pack)
    monkeypatch.setattr(transfer_archive, "_extract_member_direct", extract)
    app = FastAPI()
    if direction == "push":
        install_project_transfer_routes(app, store=dst_store, runtime_config=lambda: dst_runtime)

        def transfer(url):
            return remote.push_remote_projects(
                url, [("remake", key)], store=src_store, runtime=src_runtime,
                conflict="overwrite", storyboard_takes="all", progress=lambda _: None,
            )
    else:
        install_project_transfer_routes(app, store=src_store, runtime_config=lambda: src_runtime)

        def transfer(url):
            return remote.import_remote_projects(
                url, [("remake", key)], store=dst_store, runtime=dst_runtime, conflict="overwrite",
            )

    with _serve_fastapi(app) as url:
        result, = transfer(url)
        assert result["status"] == "imported", result
        second.write_bytes(b"new!" * (2 << 20) + b"end")
        updated, = transfer(url)
        assert updated["status"] == "overwritten", updated
        assert updated["reused_bytes"] >= source.stat().st_size
        assert updated["transferred_bytes"] == second.stat().st_size
    imported = RemakeProjects(dst_runtime.output_dir).load(None, key)
    assert Path(imported["source"]).read_bytes() == source.read_bytes()
    assert (Path(imported["folder"]) / "other.mov").read_bytes() == second.read_bytes()


def test_direct_media_rejects_invalid_bindings_and_copies_across_volumes(tmp_path, monkeypatch):
    video = tmp_path / "raw"
    video.write_bytes(b"clip")
    manifest = {"direct_files": [{"name": "media/clip.mp4", "size": 4}]}
    with zipfile.ZipFile(tmp_path / "metadata.zip", "w") as archive:
        archive.writestr("other.mp4", b"existing")
        with pytest.raises(H3Error, match="Missing"):
            transfer_archive._ArchiveSource(archive, manifest)
        for name, size in [("other.mp4", 4), ("../video.mp4", 4), ("video.mp4", 5), ("project.json", 4)]:
            spec = {"direct_files": [{"name": name, "size": size}]}
            with pytest.raises(H3Error):
                transfer_archive._ArchiveSource(archive, spec, direct_paths=(video,))

        def no_links(*args):
            raise OSError("Cross-device link")

        monkeypatch.setattr(os, "link", no_links)
        src = transfer_archive._ArchiveSource(archive, manifest, direct_paths=(video,))
        target = tmp_path / "clip.mp4"
        src.materialize_direct("media/clip.mp4", target)
        assert target.read_bytes() == b"clip"
        assert src.transferred_bytes == 4


def test_direct_upload_session_rejects_crossing_part_and_incomplete_media(tmp_path):
    from fastapi.testclient import TestClient

    runtime, store = _make_workspace(tmp_path / "destination")
    app = FastAPI()
    install_project_transfer_routes(app, store=store, runtime_config=lambda: runtime)
    with TestClient(app) as client:
        url = "/api/projects/transfer/upload"
        session = client.post(f"{url}/init?size=12", json=[8]).json()
        uid = session["upload_id"]
        assert session["direct"]
        part = f"{url}/part?upload_id={uid}&offset=0"
        assert client.put(part, content=b"12345").status_code == 413
        assert client.put(part, content=b"1234").is_success
        response = client.post(f"{url}/complete?upload_id={uid}")
        assert response.status_code == 400
        assert "Incomplete" in response.json()["detail"]
        assert client.delete(f"{url}/{uid}").is_success


def test_invalid_manifest_schema_version_is_an_import_error(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"schema_version": ["1"]}))
    with pytest.raises(H3Error, match="schema version"):
        import_project_archive(path, store=None, runtime=None)


def test_first_overwrite_push_does_not_hash_media(tmp_path, monkeypatch):
    import io

    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video" * 100)
    plan = transfer_archive._ExportPlan("storyboard", "demo")
    plan.add_file(media, "media/clip.mp4")
    monkeypatch.setattr(transfer_archive, "_DIRECT_MIN_BYTES", 1)
    monkeypatch.setattr("h3_app.project_transfer.service.build_project_export_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(remote, "build_project_export_plan", lambda *a, **kw: pytest.fail("unexpected comparison"))
    monkeypatch.setattr(plan, "populate_digests", lambda: pytest.fail("unexpected hash pass"))

    def serve(request):
        if request.url.path.endswith("/overwrite"):
            return httpx.Response(200, json={})
        if request.url.path.endswith("/direct"):
            return httpx.Response(404)
        assert request.method == "PUT"
        with zipfile.ZipFile(io.BytesIO(request.read())) as archive:
            assert archive.read("media/clip.mp4") == media.read_bytes()
            assert "delta" not in json.loads(archive.read("manifest.json"))
        return httpx.Response(200, json={"status": "imported", "message": "Uploaded"})

    monkeypatch.setattr(remote, "http_client_options", lambda _: {"transport": httpx.MockTransport(serve)})
    result, = remote.push_remote_projects(
        "http://peer", [("storyboard", "demo")], store=None, runtime=None,
        conflict="overwrite", storyboard_takes="all", progress=lambda _: None,
    )
    assert result["status"] == "imported"


def test_packaging_multiple_chunks_and_changed_source(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer_archive, "IO_CHUNK_BYTES", 64)
    folder = tmp_path / "assets"
    folder.mkdir()
    media = folder / "video.mp4"
    media.write_bytes(bytes(range(255)) * 3)
    (folder / "empty").touch()
    (folder / "notes.txt").write_bytes(b"abc" * 100)
    plan = transfer_archive._ExportPlan("storyboard", "demo")
    plan.add_dir(folder, "media")
    plan.add_dir(folder, "media")
    destination = tmp_path / "archive.zip"
    events = []
    transfer_archive._write_planned_archive(plan, destination, on_progress=lambda *args: events.append(args))
    assert events[-1] == ("packaging", 1065, 1065, 3, 3)
    with zipfile.ZipFile(destination) as archive:
        for path in folder.iterdir():
            assert archive.read("media/" + path.name) == path.read_bytes()
    previous = destination.read_bytes()
    media.write_bytes(b"changed")
    with pytest.raises(H3Error, match="changed during export"):
        transfer_archive._write_planned_archive(plan, destination)
    assert destination.read_bytes() == previous
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("fault", ["changed_etag", "wrong_offset", "wrong_total", "oversized_body"])
def test_invalid_resume_restarts_with_a_whole_archive(tmp_path, monkeypatch, fault):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("audio", b"a" * 1000)
    data = archive.read_bytes()
    split = 200
    requests = []
    monkeypatch.setattr(remote._pkg, "_retry_sleep_seconds", lambda *_: 0)

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield b"x" * split
            raise httpx.ReadError("interrupted")

    def serve(request):
        requests.append(request.headers.get("range"))
        if len(requests) == 1:
            return httpx.Response(200, headers={"etag": '"old"', "content-length": str(len(data))},
                                  stream=Interrupted())
        if len(requests) == 2:
            assert request.headers["if-range"] == '"old"'
            start = split + int(fault == "wrong_offset")
            total = len(data) + int(fault == "wrong_total")
            return httpx.Response(206, headers={
                "etag": '"new"' if fault == "changed_etag" else '"old"',
                "content-range": f"bytes {start}-{total - 1}/{total}",
            }, content=data[start:] + (b"x" if fault == "oversized_body" else b""))
        return httpx.Response(200, content=data)

    path = tmp_path / "download.zip"
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        remote._download_project_archive(client, "http://source", "soundstage", "demo", path)
    assert requests[1:] == [f"bytes={split}-", None]
    assert path.read_bytes() == data


def test_large_push_retries_only_one_bounded_part(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "IO_CHUNK_BYTES", 64)
    monkeypatch.setattr(remote._pkg, "_retry_sleep_seconds", lambda *_: 0)
    data = bytes(range(256)) * 10
    archive = tmp_path / "project.zip"
    archive.write_bytes(data)
    offsets = []
    received = {}

    def serve(request):
        if request.url.path.endswith("/init"):
            return httpx.Response(200, json={"upload_id": "demo"})
        start = int(request.url.params["offset"])
        offsets.append(start)
        if start == 128 and offsets.count(start) == 1:
            return httpx.Response(503)
        received[start] = request.read()
        return httpx.Response(200, json={"written": len(received[start])})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        assert remote._upload_archive_parts(
            client, "http://peer/upload", "http://peer", archive, len(data), "demo", lambda _: None,
        ) == "demo"
    assert len(offsets) == len(received) + 1
    assert offsets.count(128) == 2
    assert max(map(len, received.values())) == 128
    assert b"".join(received[offset] for offset in sorted(received)) == data


def test_failed_part_stops_upload_and_releases_session(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "IO_CHUNK_BYTES", 64)
    monkeypatch.setattr(remote, "_MAX_PARALLEL_UPLOADS", 2)
    archive = tmp_path / "large.zip"
    archive.write_bytes(b"a" * 12800)
    requests = []

    def serve(request):
        requests.append(request.method)
        if request.method == "POST":
            return httpx.Response(200, json={"upload_id": "demo"})
        if request.method == "DELETE":
            assert request.url.path.endswith("/demo")
            return httpx.Response(204)
        return httpx.Response(409, json={"detail": "Session lost"})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        with pytest.raises(H3Error, match="Session lost"):
            remote._upload_archive_parts(
                client, "http://peer/upload", "http://peer", archive, archive.stat().st_size,
                "demo", lambda _: None,
            )
    assert 1 <= requests.count("PUT") <= 2
    assert requests[-1] == "DELETE"


@pytest.mark.parametrize("status", [503, 200])
def test_skip_probe_retries_and_unconfirmed_save_affects_only_uploaded_items(monkeypatch, status):
    probes = []
    saves = []

    def serve(request):
        if request.url.path.endswith("/overwrite"):
            pid = request.url.params["id"]
            if pid == "existing":
                probes.append(pid)
                if len(probes) == 1:
                    return httpx.Response(503)
                return httpx.Response(200, json={"id": pid})
            return httpx.Response(200, json={})
        if request.url.path.endswith("/init"):
            return httpx.Response(404)
        if request.method == "PUT":
            assert request.url.params["commit"] == "false"
            saves.append(request.read())
            return httpx.Response(200, json={"status": "imported", "message": "Uploaded"})
        assert request.url.path.endswith("/commit")
        return httpx.Response(status, json={"committed": False})

    monkeypatch.setattr(remote, "http_client_options", lambda _: {"transport": httpx.MockTransport(serve)})
    monkeypatch.setattr(remote._pkg, "_retry_sleep_seconds", lambda *_: 0)
    monkeypatch.setattr(remote, "export_project_archive", lambda k, p, path, **kw: path.write_bytes(b"zip"))
    results = remote.push_remote_projects(
        "http://peer", [("soundstage", "new"), ("soundstage", "existing")],
        store=None, runtime=None, conflict="skip", storyboard_takes="all", progress=lambda _: None,
    )
    assert len(probes) == 2
    assert saves == [b"zip"]
    assert [item["status"] for item in results] == ["failed", "skipped"]
    assert "batch save" in results[0]["message"]


def _rewrite_archive_json(archive: Path, name: str, mutate) -> None:
    """Replace one JSON entry inside an exported archive, keeping every other entry."""
    with zipfile.ZipFile(archive) as zf:
        entries = [(info, zf.read(info.filename)) for info in zf.infolist()]
    rewritten = archive.with_suffix(".tmp.zip")
    with zipfile.ZipFile(rewritten, "w", zipfile.ZIP_DEFLATED) as zf:
        for info, data in entries:
            if info.filename == name:
                payload = json.loads(data)
                mutate(payload)
                data = json.dumps(payload).encode("utf-8")
            zf.writestr(info, data)
    os.replace(rewritten, archive)


def _new_storyboard(service: StoryboardService, tmp_path: Path, name: str) -> tuple[str, str]:
    cast_pic = tmp_path / f"{name}-hero.png"
    cast_pic.write_bytes(b"hero-png")
    frame = tmp_path / f"{name}-first.png"
    frame.write_bytes(b"first-png")
    board_id = service.create(
        "owner-a",
        name,
        sb_model.make_profile(sb_model.request_defaults(), sb_model.request_defaults()),
        cast=[("Hero", cast_pic)],
    )
    board = service.load("owner-a", board_id)
    scene_id = board["scenes"][0]["id"]
    service.set_mode("owner-a", board_id, scene_id, sb_model.FRAMES)
    service.update_scene("owner-a", board_id, scene_id, prompt="Launch")
    service.set_scene_media("owner-a", board_id, scene_id, "first_image", frame)
    return board_id, scene_id


def _record_take(service: StoryboardService, board_id: str, scene_id: str, payload: bytes) -> tuple[str, Path, Path]:
    board = service.load("owner-a", board_id)
    take_id = sb_model.new_id()
    prefix = service.take_prefix(board_id, scene_id, take_id)
    video = service.output_path(f"{prefix}.mp4")
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(payload)
    latent_rel = f"{prefix}.safetensors"
    latent = service.output_path(latent_rel)
    latent.write_bytes(b"latent-" + payload)
    service.record_take(
        "owner-a",
        board_id,
        scene_id,
        take_id,
        video=str(video),
        latents={"latent": latent_rel, "prefix_frames": 0},
        seed=1,
        inputs=sb_model.scene_inputs(board, 0),
    )
    return take_id, video, latent


# H1 ---------------------------------------------------------------------------------------------


def test_storyboard_import_drops_paths_outside_the_archive(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")
    src_service = StoryboardService(src_store, lambda: src_runtime)
    dst_service = StoryboardService(dst_store, lambda: dst_runtime)
    victim = tmp_path / "victim" / "thesis.docx"
    victim.parent.mkdir()
    victim.write_bytes(b"precious")

    board_id, scene_id = _new_storyboard(src_service, tmp_path, "Hostile")
    take_id, _video, _latent = _record_take(src_service, board_id, scene_id, b"take-bytes")
    archive = export_project_archive(
        "storyboard", board_id, tmp_path / "board.zip", store=src_store, runtime=src_runtime
    )

    def poison(payload):
        board = payload["board"]
        board["cast"].append({"name": "Evil", "image": str(victim)})
        scene = board["scenes"][0]
        scene["last_image"] = str(victim)
        scene["ref_images"] = [str(victim), "../../victim/thesis.docx"]
        take = board["takes"][take_id]
        take["tail"] = str(victim)
        take["stage_latent"] = "../../victim/thesis.docx"

    _rewrite_archive_json(archive, "board.json", poison)
    result = import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")
    assert result["status"] == "imported"

    imported = dst_store.storyboard(None, result["target_id"])
    serialized = json.dumps(imported)
    assert str(victim) not in serialized and "thesis.docx" not in serialized
    assert [m["name"] for m in imported["cast"]] == ["Hero"]
    assert imported["scenes"][0]["last_image"] is None
    assert imported["scenes"][0]["ref_images"] == []
    assert imported["takes"][take_id]["tail"] is None
    assert imported["takes"][take_id]["stage_latent"] is None
    # Legitimate archive entries are still rewritten to local files.
    assert Path(imported["scenes"][0]["first_image"]).read_bytes() == b"first-png"
    assert Path(imported["takes"][take_id]["video"]).read_bytes() == b"take-bytes"

    dst_service.delete("imported", result["target_id"])
    assert victim.read_bytes() == b"precious"


def test_remake_import_keeps_every_path_inside_the_project(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "source")
    dst_runtime, dst_store = _make_workspace(tmp_path / "target")
    victim = tmp_path / "victim" / "keep.mp4"
    victim.parent.mkdir()
    victim.write_bytes(b"precious")
    source_video = tmp_path / "dance.mp4"
    source_video.write_bytes(b"dance-mp4")

    key = "a1b2c3d4e5f607080910"
    projects = RemakeProjects(src_runtime.output_dir)
    project = projects.create(
        "owner-a",
        key,
        str(source_video),
        {"name": "Dance", "start": 0.0, "frames": 81, "width": 832, "height": 480, "mix": 0},
        [{"render": [0, 81], "own": [0, 81], "hold": 0}],
    )
    take_file = Path(project["folder"]) / "w01_take.mp4"
    take_file.write_bytes(b"take")
    write_snapshot(take_file, {"family": "Viggle Remake", "settings": {}})
    projects.edit(project, lambda current: current["windows"][0].update(take=str(take_file), state="done"))
    archive = export_project_archive("remake", key, tmp_path / "remake.zip", store=src_store, runtime=src_runtime)

    def poison(payload):
        payload["source"] = str(victim)
        window = payload["windows"][0]
        window["take"] = str(victim)
        window["carried"] = "../../../victim/keep.mp4"
        window["pictures"] = [str(victim)]

    _rewrite_archive_json(archive, "project.json", poison)
    import_project_archive(archive, store=dst_store, runtime=dst_runtime, conflict="rename")

    loaded = RemakeProjects(dst_runtime.output_dir).load(None, key)
    folder = Path(loaded["folder"]).resolve()
    assert Path(loaded["source"]).resolve().is_relative_to(folder)
    assert Path(loaded["source"]).name == "keep.mp4" and not Path(loaded["source"]).exists()
    window = loaded["windows"][0]
    assert window["take"] is None
    assert window["carried"] is None
    assert window["pictures"] == []
    assert victim.read_bytes() == b"precious"


@pytest.mark.parametrize("name", ["/etc/passwd", "C:/Windows/win.ini", "../outside.wav", "a/../../b.wav", "x\\y.wav"])
def test_dubbing_session_files_must_stay_inside_the_session(name: str):
    with pytest.raises(H3Error):
        _validate_session_files({"files": {"audio": name}})


def test_dubbing_session_files_accept_relative_names():
    _validate_session_files({"files": {"audio": "audio.wav", "stems": "stems/vocals.wav", "video": None}})
    _validate_session_files({})


# H2 ---------------------------------------------------------------------------------------------


def test_rollback_restores_originals_when_finalize_fails(tmp_path: Path):
    target = tmp_path / "project" / "result.mp4"
    obsolete = tmp_path / "project" / "old.png"
    target.parent.mkdir()
    target.write_bytes(b"original")
    obsolete.write_bytes(b"old")

    with pytest.raises(RuntimeError), transfer_archive._StagingTransaction() as tx:
        tx.stage_file(target).write_bytes(b"incoming")
        tx.stage_delete_file(obsolete)
        tx.commit(lambda: (_ for _ in ()).throw(RuntimeError("db locked")))

    assert target.read_bytes() == b"original"
    assert obsolete.read_bytes() == b"old"
    assert sorted(p.name for p in target.parent.iterdir()) == ["old.png", "result.mp4"]


def test_rollback_never_deletes_a_backup_it_could_not_restore(tmp_path: Path, monkeypatch):
    target = tmp_path / "project" / "result.mp4"
    target.parent.mkdir()
    target.write_bytes(b"original")
    real_replace = os.replace

    def flaky_replace(src, dst):
        # Simulate a Windows sharing violation on the restore step only.
        if str(src).endswith(".replacing") and Path(dst) == target.resolve():
            raise PermissionError("file in use")
        return real_replace(src, dst)

    monkeypatch.setattr(transfer_archive.os, "replace", flaky_replace)
    with pytest.raises(RuntimeError), transfer_archive._StagingTransaction() as tx:
        tx.stage_file(target).write_bytes(b"incoming")
        tx.commit(lambda: (_ for _ in ()).throw(RuntimeError("db locked")))

    recovered = [p for p in target.parent.iterdir() if ".recovered-" in p.name]
    assert len(recovered) == 1 and recovered[0].read_bytes() == b"original"
    assert recovered[0].suffix == ".mp4" and not recovered[0].name.startswith(".")
    assert not [p for p in target.parent.iterdir() if p.name.endswith(".replacing")]


def test_rollback_restores_backup_when_placing_new_file_fails(tmp_path: Path, monkeypatch):
    target = tmp_path / "project" / "result.mp4"
    target.parent.mkdir()
    target.write_bytes(b"original")
    real_replace = os.replace

    def failing_place(src, dst):
        if str(src).endswith(".importing"):
            raise PermissionError("file in use")
        return real_replace(src, dst)

    monkeypatch.setattr(transfer_archive.os, "replace", failing_place)
    with pytest.raises(PermissionError), transfer_archive._StagingTransaction() as tx:
        tx.stage_file(target).write_bytes(b"incoming")
        tx.commit()

    assert target.read_bytes() == b"original"
    assert [p.name for p in target.parent.iterdir()] == ["result.mp4"]


# H3 ---------------------------------------------------------------------------------------------


def test_storyboard_overwrite_keeps_takes_used_by_branches(tmp_path: Path):
    runtime, store = _make_workspace(tmp_path / "studio")
    service = StoryboardService(store, lambda: runtime)
    board_id, scene_id = _new_storyboard(service, tmp_path, "Parent")
    # Export before the take exists so overwriting drops the take from the parent.
    archive = export_project_archive("storyboard", board_id, tmp_path / "parent.zip", store=store, runtime=runtime)

    take_id, video, latent = _record_take(service, board_id, scene_id, b"shared-take")
    branch_id = service.branch("owner-a", board_id, name="Branch")
    branch = store.storyboard(None, branch_id)
    assert branch["takes"][take_id]["video"] == str(video)
    branch_cast = [Path(m["image"]) for m in branch["cast"]]

    result = import_project_archive(archive, store=store, runtime=runtime, conflict="overwrite")
    assert result["status"] == "overwritten" and result["target_id"] == board_id
    assert take_id not in store.storyboard(None, board_id)["takes"]
    assert video.read_bytes() == b"shared-take"
    assert latent.read_bytes() == b"latent-shared-take"
    assert all(path.is_file() for path in branch_cast)


def test_storyboard_overwrite_still_deletes_unshared_obsolete_takes(tmp_path: Path):
    runtime, store = _make_workspace(tmp_path / "studio")
    service = StoryboardService(store, lambda: runtime)
    board_id, scene_id = _new_storyboard(service, tmp_path, "Solo")
    archive = export_project_archive("storyboard", board_id, tmp_path / "solo.zip", store=store, runtime=runtime)
    _take_id, video, latent = _record_take(service, board_id, scene_id, b"obsolete")

    import_project_archive(archive, store=store, runtime=runtime, conflict="overwrite")
    assert not video.exists()
    assert not latent.exists()


# H5 ---------------------------------------------------------------------------------------------


def test_waiting_upload_complete_does_not_block_other_requests(tmp_path: Path, monkeypatch):
    runtime, store = _make_workspace(tmp_path / "workshop")
    started = threading.Event()
    release = threading.Event()

    def slow_import(*_args, **_kwargs):
        started.set()
        release.wait(10)
        return {"status": "skipped"}

    monkeypatch.setattr(ui_transfer, "import_project_archive", slow_import)
    app = FastAPI()
    install_project_transfer_routes(app, store=store, runtime_config=lambda: runtime, private_workshop=True)

    with _serve_fastapi(app) as base, httpx.Client(base_url=base, timeout=30) as client:
        upload_ids = []
        for _ in range(2):
            upload_id = client.post("/api/projects/transfer/upload/init", params={"size": 4}).json()["upload_id"]
            reply = client.put(
                "/api/projects/transfer/upload/part",
                params={"upload_id": upload_id, "offset": 0},
                content=b"PK\x03\x04",
            )
            assert reply.status_code == 200
            upload_ids.append(upload_id)

        replies: dict[str, int] = {}

        def complete(upload_id: str) -> None:
            with httpx.Client(base_url=base, timeout=30) as other:
                replies[upload_id] = other.post(
                    "/api/projects/transfer/upload/complete", params={"upload_id": upload_id}
                ).status_code

        first = threading.Thread(target=complete, args=(upload_ids[0],))
        first.start()
        assert started.wait(5)
        second = threading.Thread(target=complete, args=(upload_ids[1],))
        second.start()
        time.sleep(0.3)  # Let the second request block waiting for the upload lock.

        began = time.monotonic()
        assert client.get("/api/projects/transfer/list").status_code == 200
        assert time.monotonic() - began < 1.0

        release.set()
        first.join(15)
        second.join(15)
        assert replies == {upload_ids[0]: 200, upload_ids[1]: 200}


def test_async_export_prepare_reports_live_packaging_progress_and_resumes_cache(tmp_path: Path, monkeypatch):
    src_runtime, src_store = _make_workspace(tmp_path / "src")
    dst_runtime, dst_store = _make_workspace(tmp_path / "dst")
    service = StoryboardService(src_store, lambda: src_runtime)
    board_id, scene_id = _new_storyboard(service, tmp_path, "remote-ep01")
    _record_take(service, board_id, scene_id, b"video-bytes" * 100)

    ui_transfer._EXPORT_CACHE.cleanup()
    orig_export = ui_transfer.export_project_archive
    packaging_seen = threading.Event()
    release_packaging = threading.Event()

    def slow_export(*args, **kwargs):
        on_progress = kwargs.get("on_progress")
        if on_progress is not None:
            on_progress("packaging", 512 << 10, 2 << 20, 1, 2)
            packaging_seen.set()
            release_packaging.wait(5)
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(ui_transfer, "export_project_archive", slow_export)
    app = FastAPI()
    seen_export_if_range: list[str | None] = []

    @app.middleware("http")
    async def record_headers(request, call_next):
        if request.url.path == "/api/projects/transfer/export":
            seen_export_if_range.append(request.headers.get("if-range"))
        return await call_next(request)

    install_project_transfer_routes(app, store=src_store, runtime_config=lambda: src_runtime)

    snapshots: list[dict] = []

    def on_snapshot(snap: dict) -> None:
        snapshots.append(snap)
        items = snap.get("items") or []
        if items and "Packaging on remote" in str(items[0].get("detail") or ""):
            release_packaging.set()

    with _serve_fastapi(app) as base:
        results = remote.import_remote_projects(
            base,
            [("storyboard", board_id, "remote-ep01")],
            store=dst_store,
            runtime=dst_runtime,
            conflict="rename",
            on_progress_update=on_snapshot,
        )

    assert len(results) == 1
    assert results[0]["status"] == "imported"
    assert packaging_seen.is_set()
    assert any(
        (snap.get("items") or [{}])[0].get("phase") == "Preparing"
        and "Packaging on remote" in str((snap.get("items") or [{}])[0].get("detail") or "")
        for snap in snapshots
    )
    assert seen_export_if_range and seen_export_if_range[0] is not None


def test_async_export_prepare_abort_is_immediate(tmp_path: Path, monkeypatch):
    src_runtime, src_store = _make_workspace(tmp_path / "src")
    dst_runtime, dst_store = _make_workspace(tmp_path / "dst")
    service = StoryboardService(src_store, lambda: src_runtime)
    board_id, scene_id = _new_storyboard(service, tmp_path, "abort-ep01")
    _record_take(service, board_id, scene_id, b"video-bytes")

    ui_transfer._EXPORT_CACHE.cleanup()
    orig_export = ui_transfer.export_project_archive
    started = threading.Event()
    release = threading.Event()

    def blocked_export(*args, **kwargs):
        started.set()
        release.wait(10)
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(ui_transfer, "export_project_archive", blocked_export)
    app = FastAPI()
    install_project_transfer_routes(app, store=src_store, runtime_config=lambda: src_runtime)

    cancel = remote.TransferCancelToken()
    holder: dict[str, object] = {}

    with _serve_fastapi(app) as base:
        def worker() -> None:
            holder["results"] = remote.import_remote_projects(
                base,
                [("storyboard", board_id, "abort-ep01")],
                store=dst_store,
                runtime=dst_runtime,
                conflict="rename",
                cancel=cancel,
            )

        t = threading.Thread(target=worker)
        t.start()
        assert started.wait(5)
        began_abort = time.monotonic()
        cancel.cancel_all()
        t.join(5)
        elapsed = time.monotonic() - began_abort
        release.set()

    assert not t.is_alive()
    assert elapsed < 3.0
    results = holder["results"]
    assert isinstance(results, list) and results[0]["status"] == "cancelled"


def test_import_falls_back_cleanly_when_remote_lacks_prepare_endpoint(tmp_path: Path):
    src_runtime, src_store = _make_workspace(tmp_path / "src")
    dst_runtime, dst_store = _make_workspace(tmp_path / "dst")
    service = StoryboardService(src_store, lambda: src_runtime)
    board_id, scene_id = _new_storyboard(service, tmp_path, "legacy-ep01")
    _record_take(service, board_id, scene_id, b"legacy-video")

    archive_file = export_project_archive("storyboard", board_id, tmp_path / "legacy.zip", store=src_store, runtime=src_runtime)
    archive_bytes = archive_file.read_bytes()

    legacy_app = FastAPI()

    @legacy_app.get("/api/projects/transfer/export")
    def legacy_export():
        from fastapi.responses import Response
        return Response(content=archive_bytes, media_type="application/zip", headers={"etag": '"legacy"'})

    with _serve_fastapi(legacy_app) as base:
        results = remote.import_remote_projects(
            base,
            [("storyboard", board_id, "legacy-ep01")],
            store=dst_store,
            runtime=dst_runtime,
            conflict="rename",
        )

    assert len(results) == 1
    assert results[0]["status"] == "imported"
