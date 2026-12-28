"""Unit tests for native `UnlimitedSVGRunner` and `POST /v1/vision/svg` in `h3-serve`."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from unittest import skipUnless

from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.unlimited_svg import (
    UnlimitedSVGConfig,
    UnlimitedSVGRunner,
    _DeepEncoderFrontend,
)
from h3_app.serve.registry import ModelSpec, infer_model_kind, register_model_spec


def _make_png_bytes(w: int = 32, h: int = 32) -> bytes:
    img = Image.new("RGB", (w, h), (180, 90, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_synthetic_unlimited_svg_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    # Tiny config mirroring exact baidu/Unlimited-SVG structure (1 dense + 1 MoE layer)
    vocab = {
        "<bos>": 0,
        "<eos>": 1,
        "SVG:": 2,
        "<svg": 3,
        'width="64"': 4,
        'height="64">': 5,
        "<rect/>": 6,
        "</svg>": 7,
        "<unk>": 8,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(root / "tokenizer.json"))

    cfg_dict = {
        "architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"],
        "model_type": "deepseek_vl_v2",
        "language_config": {
            "vocab_size": len(vocab),
            "hidden_size": 32,
            "intermediate_size": 48,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "first_k_dense_replace": 1,
            "n_routed_experts": 4,
            "n_shared_experts": 2,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": False,
            "scoring_func": "softmax",
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "bos_token_id": 0,
            "eos_token_id": 1,
        },
        "vision_config": {
            "image_size": 64,
            "width": {
                "sam_vit_b": {
                    "width": 32,
                    "layers": 2,
                    "heads": 2,
                    "global_attn_indexes": [1],
                },
                "clip-l-14-224": {
                    "width": 32,
                    "layers": 1,
                    "heads": 2,
                    "ffn_hidden_size": 64,
                    "image_size": 28,
                    "patch_size": 14,
                },
            },
        },
        "projector_config": {
            "input_dim": 64,
            "n_embed": 32,
            "projector_type": "linear",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    cfg = UnlimitedSVGConfig.from_json(cfg_dict)
    # Override tiny SAM out_chans/window_size via direct module build with matching dims
    cfg = UnlimitedSVGConfig(
        **{
            **cfg.__dict__,
            "sam_out_chans": 8,
            "sam_window_size": 2,
        }
    )
    torch.manual_seed(42)
    vis = _DeepEncoderFrontend(cfg)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in vis.state_dict().items():
        tensors[f"model.{k}"] = (v.detach().float() if v.is_floating_point() else v.detach()).contiguous()

    h = cfg.hidden_size
    vsz = cfg.vocab_size
    tensors["model.embed_tokens.weight"] = torch.randn(vsz, h) * 0.02
    tensors["model.norm.weight"] = torch.ones(h)
    tensors["lm_head.weight"] = torch.randn(vsz, h) * 0.02

    for li in range(cfg.num_hidden_layers):
        p = f"model.layers.{li}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(h)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(h)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{p}.self_attn.{proj}.weight"] = torch.randn(h, h) * 0.02
        if li == 0:
            tensors[f"{p}.mlp.gate_proj.weight"] = torch.randn(cfg.intermediate_size, h) * 0.02
            tensors[f"{p}.mlp.up_proj.weight"] = torch.randn(cfg.intermediate_size, h) * 0.02
            tensors[f"{p}.mlp.down_proj.weight"] = torch.randn(h, cfg.intermediate_size) * 0.02
        else:
            tensors[f"{p}.mlp.gate.weight"] = torch.randn(cfg.n_routed_experts, h) * 0.02
            for e in range(cfg.n_routed_experts):
                tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = torch.randn(cfg.moe_intermediate_size, h) * 0.02
                tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = torch.randn(cfg.moe_intermediate_size, h) * 0.02
                tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = torch.randn(h, cfg.moe_intermediate_size) * 0.02
            sh = cfg.moe_intermediate_size * cfg.n_shared_experts
            tensors[f"{p}.mlp.shared_experts.gate_proj.weight"] = torch.randn(sh, h) * 0.02
            tensors[f"{p}.mlp.shared_experts.up_proj.weight"] = torch.randn(sh, h) * 0.02
            tensors[f"{p}.mlp.shared_experts.down_proj.weight"] = torch.randn(h, sh) * 0.02

    save_file(tensors, str(root / "model-00001-of-000001.safetensors"))
    return root


def _patch_tiny_sam_config(monkeypatch) -> None:
    orig = UnlimitedSVGConfig.from_json

    @classmethod  # type: ignore[misc]
    def _wrapped(cls, raw):
        c = orig.__func__(cls, raw)
        if c.sam_embed_dim == 32:
            return UnlimitedSVGConfig(**{**c.__dict__, "sam_out_chans": 8, "sam_window_size": 2})
        return c

    monkeypatch.setattr(UnlimitedSVGConfig, "from_json", _wrapped)


@skipUnless(torch.cuda.is_available(), "CUDA required")
def test_direct_cuda_load_without_triton_uses_eager_decode(tmp_path: Path, monkeypatch) -> None:
    _patch_tiny_sam_config(monkeypatch)
    monkeypatch.setattr("h3_app.serve.kernels.paged_attn.HAS_TRITON", False)
    model_dir = _build_synthetic_unlimited_svg_dir(tmp_path / "Unlimited-SVG")
    runner = UnlimitedSVGRunner.load(model_dir, device="cuda:0", dtype=torch.float32)
    try:
        assert not runner.capture_graphs
        assert not runner._graphs.captured
        assert torch.isfinite(runner._decode_step(1, 0, 0)).all()
    finally:
        runner.stop()


def test_unlimited_svg_load_forward_and_sleep_wake_parity(tmp_path: Path, monkeypatch) -> None:
    _patch_tiny_sam_config(monkeypatch)
    model_dir = _build_synthetic_unlimited_svg_dir(tmp_path / "Unlimited-SVG")
    assert infer_model_kind("baidu/Unlimited-SVG", model_dir) == "unlimited_svg"

    runner = UnlimitedSVGRunner.load(model_dir, device="cpu", dtype=torch.float32)
    try:
        png = _make_png_bytes(32, 32)
        img_t, w, h = runner._prepare_image_tensor(png, image_size=64)
        assert (w, h) == (32, 32)
        embeds = runner._build_prefill_embeds(img_t, prompt="<image> SVG:")
        # For 64x64 image: SAM patch 16 -> 4x4 -> net_2/net_3 stride 2x2 -> 1x1 grid -> 1*(1+1)+1 = 3 visual tokens
        assert embeds.shape[0] >= 5 and embeds.shape[1] == 32

        logits1 = runner._prefill(embeds, slot=0)
        dec1 = runner._decode_step(3, embeds.shape[0], slot=0)
        runner.kv_pool.free_slot(0)

        runner.sleep()
        assert runner.is_sleeping
        runner.wake_up()
        assert not runner.is_sleeping

        logits2 = runner._prefill(embeds, slot=0)
        dec2 = runner._decode_step(3, embeds.shape[0], slot=0)
        runner.kv_pool.free_slot(0)

        assert torch.allclose(logits1, logits2, atol=1e-5)
        assert torch.allclose(dec1, dec2, atol=1e-5)
    finally:
        runner.stop()


def test_unlimited_svg_http_json_and_sse_stream(tmp_path: Path, monkeypatch) -> None:
    _patch_tiny_sam_config(monkeypatch)
    model_dir = _build_synthetic_unlimited_svg_dir(tmp_path / "Unlimited-SVG")
    supervisor = ModelSupervisor(device="cpu")
    spec = ModelSpec(model_id="baidu/Unlimited-SVG", kind="unlimited_svg", model_path=model_dir)
    register_model_spec(supervisor, spec)
    app = build_h3_serve_app(supervisor, model_kinds={"baidu/Unlimited-SVG": "unlimited_svg"})

    # Make the synthetic model deterministically emit `<svg width="64" height="64"><rect/></svg>` + EOS
    scripted = iter([3, 4, 5, 6, 7, 1, 3, 4, 5, 6, 7, 1])

    def _fake_sample(self, logits, *, temperature, gen):
        return next(scripted)

    monkeypatch.setattr(UnlimitedSVGRunner, "_sample_next", _fake_sample)

    client = TestClient(app)
    b64_img = base64.b64encode(_make_png_bytes(32, 32)).decode("ascii")

    # 1. JSON mode
    r = client.post(
        "/v1/vision/svg",
        json={"model": "unlimited-svg", "image": b64_img, "image_size": 64, "max_new_tokens": 16},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["svg"].startswith("<svg") and body["svg"].endswith("</svg>")
    assert body["width"] == 64 and body["height"] == 64

    # 2. SSE streaming mode
    r_sse = client.post(
        "/v1/vision/svg",
        json={"model": "baidu/Unlimited-SVG", "image": b64_img, "image_size": 64, "max_new_tokens": 16, "stream": True},
    )
    assert r_sse.status_code == 200, r_sse.text
    assert "text/event-stream" in r_sse.headers["content-type"]
    lines = [ln for ln in r_sse.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    events = [json.loads(ln[len("data: ") :]) for ln in lines[:-1]]
    assert any(ev.get("type") == "progress" for ev in events)
    done_evs = [ev for ev in events if ev.get("type") == "done"]
    assert len(done_evs) == 1 and done_evs[0]["svg"].endswith("</svg>")
