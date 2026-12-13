"""Tests for Three.js 3D Motion Guide prompt adaptation, store, and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from h3_app.errors import H3Error
from h3_app.motion_guides import (
    MotionGuideStore,
    adapt_prompt_for_guide,
    apply_script_edits,
    build_meta_prompt,
    detect_prompt_format,
)
from h3_ui.motion_guides_api import install_motion_guides_api


def test_detect_and_adapt_plain_prompt_with_dynamic_video_slot():
    raw = "A runner leaps across a rainy rooftop while a drone tracks overhead."
    assert detect_prompt_format(raw) == "plain"

    res = adapt_prompt_for_guide(
        raw,
        "<Video 2>",
        color_map=[
            {"name": "Runner", "color": "#0ea5e9", "label": "Cyan"},
            {"name": "Drone", "color": "#f97316", "label": "Coral"},
        ],
    )
    assert res["format"] == "plain"
    assert res["video_tag"] == "<Video 2>"
    assert "<Video 2>" in res["prompt"]
    assert "cyan = Runner" in res["prompt"]
    assert raw in res["prompt"]

    # Re-adapting for the same slot does not duplicate the directive.
    res2 = adapt_prompt_for_guide(res["prompt"], "<Video 2>", directive="Follow the updated leap arc in <Video 2>.")
    assert res2["prompt"].count("<Video 2>") == 1
    assert "updated leap arc" in res2["prompt"]


def test_detect_and_adapt_h3_structured_prompt_preserves_sections_and_existing_refs():
    h3_prompt = (
        "integrated_multimodal_description: [Shot 1] Wide shot matching the rain mood of <Video 1>. "
        "A runner wearing <Picture 1> leaps over a crate and yells <d>[English] Watch out!</d>.\n"
        "overall_soundscape: Heavy rain and wet footsteps.\n"
        "non_diegetic_music: Tense percussive synth pulse."
    )
    assert detect_prompt_format(h3_prompt) == "h3"

    res = adapt_prompt_for_guide(
        h3_prompt,
        "<Video 2>",
        directive="Follow the runner poses and side-dolly camera in {VIDEO_TAG} (cyan = runner).",
    )
    assert res["format"] == "h3"
    assert res["video_tag"] == "<Video 2>"
    assert res["prompt"].startswith("integrated_multimodal_description: [Shot 1] Follow the runner poses")
    assert "<Video 2>" in res["prompt"]
    assert "<Video 1>" in res["prompt"]
    assert "<Picture 1>" in res["prompt"]
    assert "<d>[English] Watch out!</d>" in res["prompt"]
    assert "overall_soundscape: Heavy rain and wet footsteps." in res["prompt"]
    assert "non_diegetic_music: Tense percussive synth pulse." in res["prompt"]


def test_motion_guide_preserves_same_slot_prose_and_audio_on_repeat():
    dialogue = "<d>Follow the footsteps in <Video 2>.</d>"
    audio = "overall_soundscape: Follow the sound in <Video 2>.\nnon_diegetic_music: None"
    raw = f"integrated_multimodal_description: [Shot 1] {dialogue}\n{audio}"
    directive = "Match {VIDEO_TAG} from 1.5 seconds. Keep <Picture 1>."
    result = adapt_prompt_for_guide(raw, "<Video 2>", directive=directive)
    assert dialogue in result["prompt"]
    assert result["prompt"].endswith(audio)
    assert adapt_prompt_for_guide(result["prompt"], "<Video 2>", directive=directive) == result
    empty = adapt_prompt_for_guide("integrated_multimodal_description:\n" + audio)
    assert empty["prompt"].endswith("\n" + audio)


def test_motion_guide_store_does_not_trust_modified_starters_or_overwrite_invalid_json(tmp_path):
    store = MotionGuideStore(tmp_path)
    starter = store.list_scripts()[0]
    assert starter["builtin"]
    store.save_script({**starter, "script": "function buildScene() { return () => {}; }"})
    assert not store.list_scripts()[0]["builtin"]
    store.file_path.write_text("{broken", encoding="utf8")
    with pytest.raises(H3Error):
        store.save_script({"script": "function buildScene() {}"})
    assert store.file_path.read_text(encoding="utf8") == "{broken"


def test_motion_guide_store_crud(tmp_path: Path):
    store = MotionGuideStore(tmp_path / "guides")
    seeded = store.list_scripts()
    assert len(seeded) >= 3

    saved = store.save_script(
        {
            "title": "Alley Sprint",
            "script": "function buildScene({ THREE, scene, camera }) { return () => {}; }",
            "raw_prompt": "Runner sprints down neon alley.",
            "duration": 5.0,
            "aspect": "16:9",
            "tags": ["sprint", "alley"],
            "origin": "storyboard",
        }
    )
    assert saved["id"].startswith("mg-")
    assert saved["title"] == "Alley Sprint"
    assert saved["filename"] == "alley_sprint.js"

    starred = store.toggle_star(saved["id"])
    assert starred["starred"] is True

    used = store.record_use(saved["id"])
    assert used is not None and used["uses"] == 1

    copy = store.duplicate_script(saved["id"])
    assert copy["id"] != saved["id"]
    assert copy["title"] == "Alley Sprint (Copy)"

    assert store.delete_script(copy["id"]) is True
    assert store.get_script(copy["id"]) is None


def test_motion_guides_fastapi_endpoints(tmp_path: Path):
    app = FastAPI()
    install_motion_guides_api(app, root=lambda: tmp_path)
    client = TestClient(app)

    cfg = client.get("/api/motion-guides/config")
    assert cfg.status_code == 200
    assert "providers" in cfg.json()

    listed = client.get("/api/motion-guides/scripts")
    assert listed.status_code == 200
    assert len(listed.json()["scripts"]) >= 3

    meta = client.post(
        "/api/motion-guides/meta-prompt",
        json={"raw_prompt": "Two robots wave.", "duration": 4.0, "aspect": "16:9", "video_tag": "<Video 3>"},
    )
    assert meta.status_code == 200
    assert "<Video 3>" in meta.json()["meta_prompt"]

    adapted = client.post(
        "/api/motion-guides/adapt-prompt",
        json={"raw_prompt": "Two robots wave.", "video_tag": "<Video 2>"},
    )
    assert adapted.status_code == 200
    assert "<Video 2>" in adapted.json()["prompt"]

    fake_llm_json = json.dumps(
        {
            "title": "Robots Waving",
            "summary": "Two low-poly figures wave at each other.",
            "category": "dialogue",
            "tags": ["robots", "wave"],
            "color_map": [{"name": "Robot A", "color": "#0ea5e9", "label": "Cyan"}],
            "prompt_directive": "Follow the waving poses in <Video 2> (cyan = Robot A).",
            "script": "function buildScene({ THREE, scene, camera, helpers }) { return (t, p) => {}; }",
        }
    )
    with patch(
        "h3_app.motion_guides.llm_client.complete",
        return_value=(fake_llm_json, "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    ):
        gen = client.post(
            "/api/motion-guides/generate",
            json={"raw_prompt": "Two robots wave.", "duration": 5.0, "aspect": "16:9", "video_tag": "<Video 2>"},
        )
    assert gen.status_code == 200, gen.text
    payload = gen.json()
    assert payload["title"] == "Robots Waving"
    assert payload["video_tag"] == "<Video 2>"
    assert "<Video 2>" in payload["adapted_prompt"]
    assert payload["script"].startswith("function buildScene")
    assert "deepseek-ai/DeepSeek-V4.1-Flash-1017" in payload["llm_source"]


def test_build_meta_prompt_detects_h3_format():
    text = build_meta_prompt(
        "integrated_multimodal_description: [Shot 1] A cat jumps.\noverall_soundscape: Quiet room.",
        duration=4.0,
        aspect="9:16",
        video_tag="<Video 2>",
    )
    assert "Input prompt format detected: H3" in text
    assert "Target reference slot: <Video 2>" in text


def test_apply_script_edits_exact_and_whitespace_fallback():
    base = (
        "function buildScene({ THREE, scene, camera }) {\n"
        "  const speed = 1.0;\n"
        "  const height = 2.0;\n"
        "  return (t, p) => {\n"
        "    camera.position.set(0, height, 8);\n"
        "  };\n"
        "}"
    )
    updated, applied, failed = apply_script_edits(
        base,
        [
            {"find": "const speed = 1.0;", "replace": "const speed = 2.5;"},
            {"find": "    const height = 2.0;", "replace": "const height = 4.2;"},
            {"find": "nonexistent_line();", "replace": "noop();"},
        ],
    )
    assert applied == 2
    assert len(failed) == 1
    assert "const speed = 2.5;" in updated
    assert "  const height = 4.2;" in updated
    assert "camera.position.set(0, height, 8);" in updated


def test_media_links_and_finetune_endpoints(tmp_path: Path):
    app = FastAPI()
    install_motion_guides_api(app, root=lambda: tmp_path)
    client = TestClient(app)

    base_script = (
        "function buildScene({ THREE, scene, camera }) {\n"
        "  const radius = 6.0;\n"
        "  return (t, p) => {\n"
        "    camera.position.set(Math.sin(t) * radius, 2, Math.cos(t) * radius);\n"
        "  };\n"
        "}"
    )
    # Persist a media link under a server-prefixed upload path and fetch by clean or prefixed name.
    linked = client.post(
        "/api/motion-guides/links",
        json={
            "media_name": "/data/uploads/a1b2c3d4e5f6-motion_guide_blade_clash.webm",
            "title": "Blade Clash",
            "script": base_script,
            "duration": 10.0,
            "aspect": "16:9",
            "color_map": [{"name": "Crimson", "color": "#ef4444", "label": "Red"}],
        },
    )
    assert linked.status_code == 200, linked.text
    assert linked.json()["link"]["media_key"] == "motion_guide_blade_clash.webm"

    fetched = client.get("/api/motion-guides/links/motion_guide_blade_clash.webm")
    assert fetched.status_code == 200
    assert fetched.json()["link"]["title"] == "Blade Clash"
    assert fetched.json()["link"]["script"] == base_script

    # Surgical search-and-replace finetuning via built-in LLM.
    patch_json = json.dumps(
        {
            "summary": "Tightened camera orbit radius and raised camera height.",
            "edits": [
                {"find": "const radius = 6.0;", "replace": "const radius = 4.2;"},
                {
                    "find": "camera.position.set(Math.sin(t) * radius, 2, Math.cos(t) * radius);",
                    "replace": "camera.position.set(Math.sin(t) * radius, 3.5, Math.cos(t) * radius);",
                },
            ],
            "color_map": None,
            "prompt_directive": None,
        }
    )
    with patch(
        "h3_app.motion_guides.llm_client.complete",
        return_value=(patch_json, "deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    ):
        res = client.post(
            "/api/motion-guides/finetune",
            json={
                "current_script": base_script,
                "instruction": "Pull the camera closer and higher.",
                "raw_prompt": "Two swordsmen clash.",
                "duration": 10.0,
                "aspect": "16:9",
                "video_tag": "<Video 1>",
                "color_map": [{"name": "Crimson", "color": "#ef4444", "label": "Red"}],
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["patch_mode"] == "diff"
    assert body["edits_applied"] == 2
    assert "const radius = 4.2;" in body["script"]
    assert "camera.position.set(Math.sin(t) * radius, 3.5, Math.cos(t) * radius);" in body["script"]
    assert body["summary"] == "Tightened camera orbit radius and raised camera height."


def test_adapt_prompt_handles_h3_reference_detailed_description_format():
    raw = (
        "subject_definitions:\n"
        "<Subject 1> is Mike Fox in <Picture 1>.\n\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1]): fully_preserved - white fur and pajamas.\n\n"
        "detailed_description:\n"
        "3D animated cartoon style.\n"
        "[Shot 1] A wide shot opens on a sunlit hillside.\n"
        "overall_soundscape:\n"
        "Morning birds chirp."
    )
    res = adapt_prompt_for_guide(
        raw,
        "<Video 1>",
        directive="Follow the exact camera push-in and poses in <Video 1>.",
    )
    assert res["format"] == "h3"
    assert "<Subject 1> (appears in [Shot 1]): fully_preserved" in res["prompt"]
    assert "<Video 1>: motion_and_camera_reference" in res["prompt"]
    assert "[Shot 1] Follow the exact camera push-in and poses in <Video 1>. A wide shot opens" in res["prompt"]
    # Repeated adaptation does not duplicate retention line or directive.
    res2 = adapt_prompt_for_guide(
        res["prompt"],
        "<Video 1>",
        directive="Follow the exact camera push-in and poses in <Video 1>.",
    )
    assert res2["prompt"] == res["prompt"]
