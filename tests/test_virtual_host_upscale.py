"""Tests for post-generation virtual host source upscaling and rebundling."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from h3_app.catalog import (
    KANDINSKY_IMAGESR_2X,
    KANDINSKY_IMAGESR_4X,
    KANDINSKY_IMAGESR_FLASH_2X,
    KANDINSKY_IMAGESR_FLASH_4X,
)
from h3_app.errors import H3Error
from h3_app.virtual_hosts import creator, store as vh_store
from h3_app.workflows.kandinsky_imagesr import required_kandinsky_imagesr_nodes
from h3_app.workflows.upscale import required_seedvr2_image_upscale_nodes
from h3_models import SEEDVR2_MODEL_CHOICES
from h3_ui.page_routes import PageRun
from h3_ui.virtual_hosts import routes
from tests.test_virtual_host_fast_sheet import _build_synthetic_sheet


def _make_fast_sheet_avatar(tmp_path: Path, monkeypatch) -> tuple[vh_store.VirtualHostStore, dict]:
    av_store = vh_store.VirtualHostStore(tmp_path / "avatars")
    sheet_path = tmp_path / "sheet.png"
    _build_synthetic_sheet(2, 3, (256, 320)).save(sheet_path, "PNG")
    monkeypatch.setattr(creator, "_run_fast_sheet_model", lambda **_kw: sheet_path)
    monkeypatch.setattr(creator.vh_decision, "available", lambda *_a, **_kw: False)
    rt = type("RT", (), {"output_dir": None})()
    entry = creator.generate_fast_sheet_avatar(
        avatar_store=av_store,
        user_prompt="friendly tech host",
        name="FastHost",
        style="chibi",
        sheet_model="gpt_image_sunburst",
        runtime=rt,
    )
    return av_store, entry


def _make_fake_gpu_services(output_dir: Path, *, scale: int = 2, nodes: set[str]):
    """Build a fake GenerationServices that scales staged PNGs into `output_dir/h3/input_upscale/`."""
    staged_map: dict[str, Path] = {}
    submitted_graphs: list[dict] = []
    last_history: dict = {"outputs": {}}

    def stage_file(path: str, category: str) -> str:
        name = f"{category}_{len(staged_map)}_{Path(path).name}"
        staged_map[name] = Path(path)
        return name

    def submit_prompt(graph: dict, _client_id: str) -> str:
        submitted_graphs.append(graph)
        out_root = output_dir / "h3" / "input_upscale"
        out_root.mkdir(parents=True, exist_ok=True)
        load_images = [
            node["inputs"]["image"]
            for node in graph.values()
            if node.get("class_type") == "LoadImage"
        ]
        save_prefixes = [
            node["inputs"]["filename_prefix"]
            for node in graph.values()
            if node.get("class_type") == "SaveImage"
        ]
        saved_refs = []
        for staged_name, prefix in zip(load_images, save_prefixes):
            src = staged_map[staged_name]
            with Image.open(src) as im:
                up = im.convert("RGB").resize((im.width * scale, im.height * scale), Image.Resampling.LANCZOS)
                fname = f"{Path(prefix).name}_00001_.png"
                up.save(out_root / fname, "PNG")
                saved_refs.append({"filename": fname, "subfolder": "h3/input_upscale", "type": "output"})
        last_history["outputs"] = {"save": {"images": saved_refs}}
        return "prompt-1"

    models_cfg = SimpleNamespace(
        seedvr2_dit="seedvr2_7b_int8_convrot.safetensors",
        seedvr2_models={
            name: f"seedvr2_{name.lower().replace(' ', '_')}.safetensors"
            for name in SEEDVR2_MODEL_CHOICES
        },
        seedvr2_vae="seedvr2_ema_vae_fp16.safetensors",
    )
    services = SimpleNamespace(
        execution=SimpleNamespace(
            object_info=Mock(return_value={name: {} for name in nodes}),
            submit_prompt=Mock(side_effect=submit_prompt),
            poll_comfy_progress=Mock(return_value=iter([("Sampler", 1, 1, 1, 1)])),
            wait_for_history=Mock(side_effect=lambda _pid: last_history),
        ),
        models=SimpleNamespace(
            ensure_model_keys=Mock(return_value=True),
            load_model_config=Mock(return_value=models_cfg),
            ensure_seedvr2_upscale_models=Mock(return_value=True),
            unload_comfy_models=Mock(),
        ),
        media=SimpleNamespace(stage_file=Mock(side_effect=stage_file)),
        submitted_graphs=submitted_graphs,
    )
    return services


def test_avatar_upscale_model_catalog_defaults_to_kandinsky_2x():
    assert creator.DEFAULT_AVATAR_UPSCALE_MODEL == KANDINSKY_IMAGESR_2X
    assert creator.normalize_avatar_upscale_model(None) == KANDINSKY_IMAGESR_2X
    assert creator.normalize_avatar_upscale_model("unknown") == KANDINSKY_IMAGESR_2X
    assert KANDINSKY_IMAGESR_2X in creator.AVATAR_UPSCALE_MODELS
    assert KANDINSKY_IMAGESR_FLASH_2X in creator.AVATAR_UPSCALE_MODELS
    assert KANDINSKY_IMAGESR_4X in creator.AVATAR_UPSCALE_MODELS
    assert KANDINSKY_IMAGESR_FLASH_4X in creator.AVATAR_UPSCALE_MODELS
    for choice in SEEDVR2_MODEL_CHOICES:
        assert choice in creator.AVATAR_UPSCALE_MODELS

    listed = creator.avatar_upscale_models(gpu_available=True)
    assert listed[0]["id"] == KANDINSKY_IMAGESR_2X
    assert listed[1]["id"] == KANDINSKY_IMAGESR_FLASH_2X
    assert all(item["available"] is True for item in listed)
    assert all(item["available"] is False for item in creator.avatar_upscale_models(gpu_available=False))


def test_upscale_fast_sheet_avatar_with_default_kandinsky_2x_and_rebundle(tmp_path: Path, monkeypatch):
    av_store, entry = _make_fast_sheet_avatar(tmp_path, monkeypatch)
    aid = entry["id"]
    sdir = av_store.sources_dir(aid)
    with Image.open(sdir / "partmap.png") as pm_before:
        orig_palette = set(pm_before.convert("RGB").getdata())

    rt = SimpleNamespace(output_dir=tmp_path / "out")
    services = _make_fake_gpu_services(
        rt.output_dir,
        scale=2,
        nodes=required_kandinsky_imagesr_nodes(KANDINSKY_IMAGESR_2X),
    )

    updated, info = creator.upscale_avatar_sources_and_rebundle(
        avatar_store=av_store,
        avatar_id=aid,
        services=services,
        runtime=rt,
    )

    assert info["model"] == KANDINSKY_IMAGESR_2X
    assert info["from"] == [256, 320]
    assert info["to"] == [512, 640]
    assert info["count"] == 6
    services.models.ensure_model_keys.assert_called_once_with(
        ("kandinsky_imagesr_int8", "kandinsky_imagesr_vae")
    )
    # 5 RGB portrait panels submitted in one ComfyUI graph (partmap is nearest-neighbor scaled locally).
    assert len(services.submitted_graphs) == 1
    load_nodes = [n for n in services.submitted_graphs[0].values() if n["class_type"] == "LoadImage"]
    assert len(load_nodes) == 5

    for fname in ("base.png", "partmap.png", "bald.png", "mux_lids_open.png", "mux_smile_wide.png", "mux_surprised_round.png"):
        with Image.open(sdir / fname) as im:
            assert im.size == (512, 640), f"{fname} was not upscaled to 512x640"

    # Partmap preserved exact categorical RGB palette (no invented anti-aliased colors).
    with Image.open(sdir / "partmap.png") as pm_after:
        assert set(pm_after.convert("RGB").getdata()).issubset(orig_palette)

    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["width"] == 512
    assert meta["height"] == 640
    assert meta["dirty"] is False
    assert meta["upscaled_with"] == KANDINSKY_IMAGESR_2X
    assert meta["upscaled_from"] == [256, 320]

    # Rebundled .bcpuppet model.json reflects the new upscaled canvas.
    model = av_store.read_model_json(updated["id"])
    assert model["canvas"] == [512, 640]


def test_upscale_avatar_with_kandinsky_flash_2x_uses_flash_graph(tmp_path: Path, monkeypatch):
    av_store, entry = _make_fast_sheet_avatar(tmp_path, monkeypatch)
    rt = SimpleNamespace(output_dir=tmp_path / "out")
    services = _make_fake_gpu_services(
        rt.output_dir,
        scale=2,
        nodes=required_kandinsky_imagesr_nodes(KANDINSKY_IMAGESR_FLASH_2X),
    )

    updated, info = creator.upscale_avatar_sources_and_rebundle(
        avatar_store=av_store,
        avatar_id=entry["id"],
        upscale_model=KANDINSKY_IMAGESR_FLASH_2X,
        services=services,
        runtime=rt,
    )

    assert info["model"] == KANDINSKY_IMAGESR_FLASH_2X
    assert info["to"] == [512, 640]
    services.models.ensure_model_keys.assert_called_once_with(
        ("kandinsky_imagesr_flash_int8", "kandinsky_imagesr_vae")
    )
    class_types = {n["class_type"] for n in services.submitted_graphs[0].values()}
    assert "VAEEncodeTiled" in class_types
    assert "VAEDecodeTiled" in class_types
    assert av_store.read_model_json(updated["id"])["canvas"] == [512, 640]


def test_upscale_avatar_with_seedvr2_and_rebundle(tmp_path: Path, monkeypatch):
    av_store, entry = _make_fast_sheet_avatar(tmp_path, monkeypatch)
    rt = SimpleNamespace(output_dir=tmp_path / "out")
    services = _make_fake_gpu_services(
        rt.output_dir,
        scale=2,
        nodes=required_seedvr2_image_upscale_nodes(),
    )

    updated, info = creator.upscale_avatar_sources_and_rebundle(
        avatar_store=av_store,
        avatar_id=entry["id"],
        upscale_model="7B INT8",
        services=services,
        runtime=rt,
    )

    assert info["model"] == "7B INT8"
    assert info["to"] == [512, 640]
    services.models.ensure_seedvr2_upscale_models.assert_called_once()
    class_types = {n["class_type"] for n in services.submitted_graphs[0].values()}
    assert "SeedVR2Preprocess" in class_types
    assert av_store.read_model_json(updated["id"])["canvas"] == [512, 640]


def test_avatar_upscale_routes_config_and_execution(tmp_path: Path, monkeypatch):
    av_store, entry = _make_fast_sheet_avatar(tmp_path, monkeypatch)
    rt = SimpleNamespace(output_dir=tmp_path / "out")
    gpu_services = _make_fake_gpu_services(
        rt.output_dir,
        scale=2,
        nodes=required_kandinsky_imagesr_nodes(KANDINSKY_IMAGESR_2X),
    )
    monkeypatch.setattr(routes, "is_cpu_only", lambda: False)
    monkeypatch.setattr(routes, "owner_of", lambda _req: "test-owner")
    monkeypatch.setattr(routes, "session_of", lambda _req: "test-session")

    app = FastAPI()
    launched: list[PageRun] = []

    def fake_launch(*, owner, session, project_id, kind, family, values, status, work_gen, conflict_key):
        run = PageRun(owner=owner, storyboard_id=project_id, kind=kind, id="run-up-1", status=status)
        for _ in work_gen(run):
            pass
        run.active = False
        launched.append(run)
        return run

    routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: av_store,
        services=SimpleNamespace(
            generation_services=lambda: gpu_services,
            runtime=lambda: rt,
            library=lambda: None,
        ),
        launch_job=fake_launch,
        public_run=lambda run, _pid: {"id": run.id, "active": run.active, "result": run.result},
    )
    client = TestClient(app)

    cfg = client.get("/avatar/api/avatars/create/config").json()
    assert cfg["default_upscale_model"] == KANDINSKY_IMAGESR_2X
    ids = [m["id"] for m in cfg["upscale_models"]]
    assert ids[0] == KANDINSKY_IMAGESR_2X
    assert KANDINSKY_IMAGESR_FLASH_2X in ids

    # Unknown model rejected with 400.
    bad = client.post(f"/avatar/api/avatars/{entry['id']}/layers/upscale", json={"upscale_model": "Nope 99x"})
    assert bad.status_code == 400

    # Default model runs Kandinsky ImageSR 2x and rebundles.
    res = client.post(f"/avatar/api/avatars/{entry['id']}/layers/upscale", json={})
    assert res.status_code == 200, res.text
    payload = res.json()["run"]["result"]
    assert payload["upscale"]["model"] == KANDINSKY_IMAGESR_2X
    assert payload["upscale"]["from"] == [256, 320]
    assert payload["upscale"]["to"] == [512, 640]
    assert payload["layers"]["width"] == 512
    assert payload["layers"]["height"] == 640

    # CPU-only mode rejected with 400.
    monkeypatch.setattr(routes, "is_cpu_only", lambda: True)
    cpu_err = client.post(f"/avatar/api/avatars/{entry['id']}/layers/upscale", json={})
    assert cpu_err.status_code == 400
