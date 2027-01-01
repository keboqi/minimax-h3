"""Tests for Fast 6-in-1 contact-sheet virtual host generation (GPT Image 2.5 Sunburst & NB3 2K)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from h3_app.virtual_hosts import creator, providers, sheet, store as vh_store
from tests.test_virtual_host_pipelines import _make_portrait_and_partmap


def _build_synthetic_sheet(cols: int, rows: int, cell_size: tuple[int, int], *, divider_color: tuple[int, int, int] | None = None) -> Image.Image:
    """Compose a synthetic 6-panel contact sheet matching SHEET_PANEL_KEYS."""
    cw, ch = cell_size
    base, pm, bald = _make_portrait_and_partmap((256, 384))

    mux_lids_open = base.copy()
    d1 = ImageDraw.Draw(mux_lids_open)
    for ex0 in (94, 140):
        d1.ellipse([ex0 - 2, 126, ex0 + 24, 148], fill=(248, 214, 192))
        d1.arc([ex0, 134, ex0 + 22, 144], start=10, end=170, fill=(30, 22, 36), width=3)
    d1.ellipse([116, 168, 140, 188], fill=(130, 42, 58), outline=(55, 22, 30), width=2)

    mux_smile_wide = base.copy()
    d2 = ImageDraw.Draw(mux_smile_wide)
    d2.rectangle([92, 112, 118, 118], fill=(50, 34, 62))
    d2.rectangle([138, 112, 164, 118], fill=(50, 34, 62))
    d2.ellipse([110, 170, 146, 181], fill=(240, 236, 238), outline=(60, 26, 32), width=2)

    mux_surprised_round = base.copy()
    d3 = ImageDraw.Draw(mux_surprised_round)
    d3.rectangle([92, 108, 118, 115], fill=(50, 34, 62))
    d3.rectangle([138, 108, 164, 115], fill=(50, 34, 62))
    d3.ellipse([120, 169, 136, 185], fill=(120, 38, 52), outline=(55, 22, 30), width=2)

    raw_panels = [
        (base, Image.Resampling.LANCZOS),
        (pm, Image.Resampling.NEAREST),
        (bald, Image.Resampling.LANCZOS),
        (mux_lids_open, Image.Resampling.LANCZOS),
        (mux_smile_wide, Image.Resampling.LANCZOS),
        (mux_surprised_round, Image.Resampling.LANCZOS),
    ]
    panels = [im.resize((cw, ch), resample) if im.size != (cw, ch) else im for im, resample in raw_panels]
    canvas = Image.new("RGB", (cw * cols, ch * rows), (0, 177, 64))
    idx = 0
    for r in range(rows):
        for c in range(cols):
            canvas.paste(panels[idx], (c * cw, r * ch))
            idx += 1

    if divider_color is not None:
        dd = ImageDraw.Draw(canvas)
        for c in range(1, cols):
            dd.line([(c * cw, 0), (c * cw, ch * rows - 1)], fill=divider_color, width=3)
        for r in range(1, rows):
            dd.line([(0, r * ch), (cw * cols - 1, r * ch)], fill=divider_color, width=3)
        dd.rectangle([0, 0, cw * cols - 1, ch * rows - 1], outline=divider_color, width=2)
    return canvas


def test_fast_sheet_prompt_describes_layout_and_all_six_panels():
    sunburst_prompt = sheet.build_fast_sheet_prompt(
        "friendly tech host with glasses",
        style="chibi",
        sheet_model="gpt_image_sunburst",
    )
    assert "2-column by 3-row" in sunburst_prompt
    assert "Row 1 Left (Panel 1)" in sunburst_prompt
    assert "Row 3 Right (Panel 6)" in sunburst_prompt
    assert "#00B140" in sunburst_prompt
    assert "#FF0000" in sunburst_prompt
    assert "friendly tech host with glasses" in sunburst_prompt

    nb3_prompt = sheet.build_fast_sheet_prompt(
        "",
        style="anime",
        sheet_model="nano_banana_2k",
        from_base_draft=True,
    )
    assert "3-column by 2-row" in nb3_prompt
    assert "Top-Left (Row 1, Col 1)" in nb3_prompt
    assert "Bottom-Right (Row 2, Col 3)" in nb3_prompt
    assert "attached front-facing character portrait" in nb3_prompt


@pytest.mark.parametrize("cols, rows, cell_size", [(2, 3, (256, 320)), (3, 2, (256, 384))])
def test_split_contact_sheet_scrubs_divider_lines(cols: int, rows: int, cell_size: tuple[int, int]):
    canvas = _build_synthetic_sheet(cols, rows, cell_size, divider_color=(255, 255, 255))
    panels = sheet.split_contact_sheet(canvas, cols=cols, rows=rows)
    assert tuple(panels.keys()) == sheet.SHEET_PANEL_KEYS
    for key, im in panels.items():
        assert im.size == cell_size
        arr = np.asarray(im, dtype=np.uint8)
        # Top-left corner pixel must be scrubbed back to chroma green, not white divider.
        assert tuple(int(v) for v in arr[0, 0]) == (0, 177, 64), f"{key} kept white border"


@pytest.mark.parametrize(
    "sheet_model, expected_cols, expected_rows, cell_size",
    [
        ("gpt_image_sunburst", 2, 3, (256, 320)),
        ("nano_banana_2k", 3, 2, (256, 384)),
    ],
)
def test_generate_fast_sheet_avatar_single_call_roundtrip(
    tmp_path: Path,
    monkeypatch,
    sheet_model: str,
    expected_cols: int,
    expected_rows: int,
    cell_size: tuple[int, int],
):
    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    calls: list[dict] = []

    def fake_run_fast_sheet(*, sheet_model: str, prompt: str, reference_images=(), **_kw) -> Path:
        calls.append({"sheet_model": sheet_model, "prompt": prompt, "refs": reference_images})
        out = tmp_path / f"sheet_{sheet_model}.png"
        _build_synthetic_sheet(expected_cols, expected_rows, cell_size, divider_color=(20, 20, 20)).save(out, "PNG")
        return out

    monkeypatch.setattr(creator, "_run_fast_sheet_model", fake_run_fast_sheet)
    monkeypatch.setattr(creator.vh_decision, "available", lambda *_a, **_kw: False)

    entry = creator.generate_fast_sheet_avatar(
        avatar_store=store,
        user_prompt="cheerful podcast host with blue jacket",
        name="Fast Sheet Host",
        style="anime",
        sheet_model=sheet_model,
        auto_regenerate=False,
        runtime=type("RT", (), {"output_dir": None})(),
    )

    assert len(calls) == 1
    assert calls[0]["sheet_model"] == sheet_model
    assert entry["pipeline"] == "fast_sheet"
    assert entry["rig_type"] == "baocut_v1"

    model = store.read_model_json(entry["id"])
    assert model["rig"]["pipeline"] == "fast_sheet"
    assert {e["id"] for e in model["expressions"]} == {"smile", "surprised", "shy", "angry", "sad"}
    mouth_layer = next(l for l in model["layers"] if l.get("role") == "mouth")
    assert set(mouth_layer["visemes"]) == {"closed", "half", "open", "round", "wide"}

    # Sources (including raw sheet.png) & Layer Workbench & rebundle all work seamlessly.
    sdir = store.sources_dir(entry["id"])
    assert (sdir / "sheet.png").is_file()
    src_info = creator.list_avatar_source_layers(store, entry["id"])
    assert src_info["pipeline"] == "fast_sheet"
    assert any(l["key"] == "mux_lids_open" and l["exists"] for l in src_info["layers"])
    meta_path = sdir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["rig_version"] = 2
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert store.can_upgrade_rig(entry["id"])
    rebundled = creator.rebundle_avatar_from_sources(avatar_store=store, avatar_id=entry["id"], upgrade=True)
    assert not store.can_upgrade_rig(entry["id"])
    assert len(calls) == 1
    assert rebundled["id"] == entry["id"]


def test_build_puppet_from_draft_fast_sheet_preserves_base_and_uses_single_call(tmp_path: Path, monkeypatch):
    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    base, _, _ = _make_portrait_and_partmap((256, 384))
    base_src = tmp_path / "step1_base.png"
    base.save(base_src, "PNG")
    draft = creator.import_base_avatar_image(avatar_root=store.root, image_path=base_src, style="anime")

    calls: list[dict] = []

    def fake_run_fast_sheet(*, sheet_model: str, prompt: str, reference_images=(), **_kw) -> Path:
        calls.append({"sheet_model": sheet_model, "refs": reference_images, "prompt": prompt})
        out = tmp_path / "draft_sheet.png"
        _build_synthetic_sheet(3, 2, (256, 384)).save(out, "PNG")
        return out

    monkeypatch.setattr(creator, "_run_fast_sheet_model", fake_run_fast_sheet)
    monkeypatch.setattr(creator.vh_decision, "available", lambda *_a, **_kw: False)

    checkpoint = store.root / "_drafts" / draft["draft_id"] / "pending.json"
    checkpoint.write_text('{"mux_lids_open":"old-compact-signature"}', encoding="utf-8")
    pack = creator._pack_rendered_layers

    def check_before_pack(*args, **kwargs):
        assert not checkpoint.exists()
        return pack(*args, **kwargs)

    monkeypatch.setattr(creator, "_pack_rendered_layers", check_before_pack)
    entry = creator.build_puppet_from_draft(
        avatar_store=store,
        draft_id=draft["draft_id"],
        name="Draft Fast Host",
        pipeline="fast_sheet",
        sheet_model="nano_banana_2k",
        auto_regenerate=False,
        services=None,
        runtime=type("RT", (), {"output_dir": None})(),
    )

    assert len(calls) == 1
    assert len(calls[0]["refs"]) == 1
    assert "attached front-facing character portrait" in calls[0]["prompt"]
    assert entry["pipeline"] == "fast_sheet"


def test_fast_sheet_provider_routes_sunburst_and_nb3_2k(tmp_path: Path, monkeypatch):
    captured: list[dict] = []
    out_file = tmp_path / "out.png"
    Image.new("RGB", (64, 64), (0, 177, 64)).save(out_file, "PNG")

    def fake_gpt(req, _rt):
        captured.append({
            "engine": "gpt_image",
            "models": req.models,
            "quality": req.quality,
            "size": (req.width, req.height),
        })
        yield type("U", (), {"status": "done", "output": [str(out_file)]})()

    def fake_hosted(engine, model, resolution, batch, prompt, refs, rt, aspect_ratio="1:1"):
        captured.append({
            "engine": engine,
            "model": model,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
        })
        yield type("U", (), {"status": "done", "output": [str(out_file)]})()

    monkeypatch.setattr(providers, "generate_gpt_image", fake_gpt)
    monkeypatch.setattr(providers, "generate_hosted_image", fake_hosted)
    monkeypatch.setattr(
        providers,
        "gpt_image_credentials",
        lambda: type("C", (), {"default_endpoints": ("primary",)})(),
    )

    providers._run_fast_sheet_model(
        sheet_model="gpt_image_sunburst",
        prompt="test",
        runtime=type("RT", (), {"output_dir": None})(),
        progress=lambda _m: None,
    )
    providers._run_fast_sheet_model(
        sheet_model="nano_banana_2k",
        prompt="test",
        runtime=type("RT", (), {"output_dir": None})(),
        progress=lambda _m: None,
    )

    assert captured[0] == {
        "engine": "gpt_image",
        "models": ("gpt-image-2.5-sunburst", "gpt-image-2.5-flare"),
        "quality": "medium",
        "size": (1088, 1920),
    }
    assert captured[1] == {
        "engine": "nano_banana",
        "model": "gemini-nano-banana-3",
        "resolution": "2K",
        "aspect_ratio": "1:1",
    }


def test_config_exposes_fast_sheet_models_and_pipeline(tmp_path: Path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from h3_ui.virtual_hosts import routes

    store = vh_store.PodcastAvatarStore(tmp_path / "hosts")
    app = FastAPI()
    routes.install_avatar_routes(
        app,
        api="/avatar/api",
        avatar_store=lambda: store,
        services=type("S", (), {"runtime": lambda self: None})(),
    )
    cfg = TestClient(app).get("/avatar/api/avatars/create/config").json()
    sheet_ids = [m["id"] for m in cfg["fast_sheet_models"]]
    assert sheet_ids == ["gpt_image_sunburst", "nano_banana_2k"]
    assert cfg["default_fast_sheet_model"] in sheet_ids
    pipe_ids = [p["id"] for p in cfg["pipelines"]]
    assert "fast_sheet" in pipe_ids
