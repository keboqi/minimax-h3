"""Upgrade contracts for H3 acceleration and reference adapters."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from h3_app import model_service
from h3_app.errors import H3Error
from h3_app.workflows import h3
from h3_models import MODEL_SPECS
from tests.workflow_cases import H3_DEFAULTS


def test_lora_revisions_and_checksums():
    for name, spec in MODEL_SPECS.items():
        if spec.folder == "loras":
            assert spec.revision and len(spec.revision) == 40, name
            assert spec.expected_sha256 and len(spec.expected_sha256) == 64, name


def test_forecast_cache_native_schema():
    opts = dict(H3_DEFAULTS, cache_mode="ForecastCache", easycache_verbose=True)
    with pytest.raises(H3Error, match="ForecastCache"):
        h3.build_fl2va_graph(**opts)
    opts["available_nodes"] = opts["available_nodes"] | {"ForecastCache"}
    graph = h3.build_fl2va_graph(**opts)
    cache, = [n["inputs"] for n in graph.values() if n["class_type"] == "ForecastCache"]
    assert cache["max_skip"] == 2
    assert cache["reuse_threshold"] == opts["easycache_threshold"]
    assert "verbose" not in cache


def test_singularity_ref_only_and_lazy_download():
    base = MODEL_SPECS["singularity_r32_base"].local_name
    profile = SimpleNamespace(ref2va=base, fl2va=base)
    with patch.object(model_service, "ensure_models") as ensure:
        with pytest.raises(H3Error, match="Reference media"):
            model_service.ensure_profile_model("singularity_r32", profile, "Text", runtime=None)
        ensure.assert_not_called()
        model_service.ensure_profile_model("singularity_r32", profile, "Reference media", runtime=None)
        assert ensure.call_args.args[0] == ("singularity_r32_base", "singularity_v3_r32_lora")
    opts = dict(H3_DEFAULTS, singularity_r32=True, model_name=base)
    with pytest.raises(TypeError, match="singularity_r32"):
        h3.build_fl2va_graph(**opts)
    for key in ("first_image", "last_image", "voice_reference_audios", *h3.FL2VA_ONLY_OPTIONS):
        opts.pop(key, None)
    opts.update(reference_images=["portrait.png"], reference_videos=[], reference_audios=[],
                ref_image_size="match", available_nodes=opts["available_nodes"] | {h3.CORE_LORA_LOADER_NODE})
    graph = h3.build_ref2va_graph(**opts)
    adapter, = [n["inputs"] for n in graph.values() if n["class_type"] == h3.CORE_LORA_LOADER_NODE]
    assert adapter["strength_model"] == 1.0
    assert adapter["lora_name"] == MODEL_SPECS["singularity_v3_r32_lora"].local_name
    opts["model_name"] = MODEL_SPECS["singularity_v3_ref2va"].local_name
    with pytest.raises(H3Error, match="base Ref2VA"):
        h3.build_ref2va_graph(**opts)
