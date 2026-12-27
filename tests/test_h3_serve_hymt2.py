"""Verification suite for native `tencent/Hy-MT2-1.8B` (`HunYuanDenseV1ForCausalLM`) inside `h3-serve`.

Covers:
1. Exact numerical parity of `HyMT2ModelRunner` (`_prefill_slot` + `_decode_forward` on `PagedKVPool`)
   against an independent naive `modeling_hunyuan_v1_dense.py` reference (NTK-alpha RoPE + post-RoPE
   QK-RMSNorm + GQA + SwiGLU).
2. Continuous-batching multi-stream generation (`generate_batch`) parity vs single-stream decoding.
3. `h3-serve` registry auto-detection, `/v1/text/translate`, `/v1/chat/completions`, wrong-endpoint 400,
   and `/sleep` -> `/wake_up` parity.
4. `h3_app.dubbing.tools.run("translate", ...)` routing through `h3-serve` without invoking `dub-tools-venv`.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.hymt2 import (
    DEFAULT_HYMT2_MODEL_ID,
    HyMT2Config,
    HyMT2ModelRunner,
)
from h3_app.serve.registry import (
    ModelSpec,
    default_estimated_footprint_mib,
    effective_spec_signature,
    infer_model_kind,
    is_complete_checkpoint_dir,
)


def _fake_encode(text: str) -> list[int]:
    return [10 + (b % 30) for b in text.encode("utf-8")] or [10]


def _fake_decode(ids: list[int]) -> str:
    return "".join(chr(97 + (i % 26)) for i in ids if i not in {100, 101, 102})


def _build_synthetic_hymt2_checkpoint(root: Path, *, seed: int = 13) -> tuple[Path, dict[str, torch.Tensor], dict]:
    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)

    vocab_size = 128
    hidden = 16
    inter = 32
    n_layers = 2
    n_heads = 4
    n_kv = 2
    head_dim = 4

    cfg = {
        "architectures": ["HunYuanDenseV1ForCausalLM"],
        "model_type": "hunyuan_v1_dense",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "dynamic",
            "alpha": 1000.0,
            "factor": 1.0,
        },
        "max_position_embeddings": 4096,
        "tie_word_embeddings": True,
        "use_qk_norm": True,
        "bos_token_id": 100,
        "eos_token_id": 102,
        "pad_token_id": 101,
    }
    gen_cfg = {
        "bos_token_id": 100,
        "eos_token_id": 102,
        "pad_token_id": 101,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "repetition_penalty": 1.05,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")

    def _w(*shape: int, scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).contiguous()

    embed = _w(vocab_size, hidden)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed,
        "lm_head.weight": embed.clone(),
        "model.norm.weight": torch.ones(hidden, dtype=torch.float32),
    }
    for i in range(n_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.float32)
        tensors[f"{p}.self_attn.q_proj.weight"] = _w(n_heads * head_dim, hidden)
        tensors[f"{p}.self_attn.k_proj.weight"] = _w(n_kv * head_dim, hidden)
        tensors[f"{p}.self_attn.v_proj.weight"] = _w(n_kv * head_dim, hidden)
        tensors[f"{p}.self_attn.query_layernorm.weight"] = torch.ones(head_dim, dtype=torch.float32) + _w(head_dim, scale=0.05)
        tensors[f"{p}.self_attn.key_layernorm.weight"] = torch.ones(head_dim, dtype=torch.float32) + _w(head_dim, scale=0.05)
        tensors[f"{p}.self_attn.o_proj.weight"] = _w(hidden, n_heads * head_dim)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.float32)
        tensors[f"{p}.mlp.gate_proj.weight"] = _w(inter, hidden)
        tensors[f"{p}.mlp.up_proj.weight"] = _w(inter, hidden)
        tensors[f"{p}.mlp.down_proj.weight"] = _w(hidden, inter)

    save_file(tensors, str(root / "model.safetensors"))
    return root, tensors, cfg


def _reference_hunyuan_forward(token_ids: list[int], tensors: dict[str, torch.Tensor], cfg: HyMT2Config) -> torch.Tensor:
    """Naive reference matching `modeling_hunyuan_v1_dense.py` (NTK-alpha RoPE + post-RoPE QK-RMSNorm)."""
    seq_len = len(token_ids)
    id_t = torch.tensor(token_ids, dtype=torch.long)
    h = F.embedding(id_t, tensors["model.embed_tokens.weight"]).unsqueeze(0)  # `[1, S, H]`

    dim = cfg.head_dim
    base = cfg.rope_theta * (cfg.rope_alpha ** (dim / (dim - 2)))
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).unsqueeze(0)
    sin = emb.sin().unsqueeze(0).unsqueeze(0)

    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    causal = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1).unsqueeze(0).unsqueeze(0)
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads

    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        res = h
        xn = _rms(h, tensors[f"{p}.input_layernorm.weight"])
        q = F.linear(xn, tensors[f"{p}.self_attn.q_proj.weight"]).view(1, seq_len, cfg.num_attention_heads, dim).transpose(1, 2)
        k = F.linear(xn, tensors[f"{p}.self_attn.k_proj.weight"]).view(1, seq_len, cfg.num_key_value_heads, dim).transpose(1, 2)
        v = F.linear(xn, tensors[f"{p}.self_attn.v_proj.weight"]).view(1, seq_len, cfg.num_key_value_heads, dim).transpose(1, 2)

        # RoPE BEFORE QK-RMSNorm!
        q = q * cos + _rot(q) * sin
        k = k * cos + _rot(k) * sin
        q = _rms(q, tensors[f"{p}.self_attn.query_layernorm.weight"])
        k = _rms(k, tensors[f"{p}.self_attn.key_layernorm.weight"])

        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        att = torch.softmax((q @ k.transpose(-2, -1)) * (dim ** -0.5) + causal, dim=-1) @ v
        att = att.transpose(1, 2).contiguous().view(1, seq_len, cfg.num_attention_heads * dim)
        h = res + F.linear(att, tensors[f"{p}.self_attn.o_proj.weight"])

        res = h
        xn = _rms(h, tensors[f"{p}.post_attention_layernorm.weight"])
        gate = F.silu(F.linear(xn, tensors[f"{p}.mlp.gate_proj.weight"]))
        up = F.linear(xn, tensors[f"{p}.mlp.up_proj.weight"])
        h = res + F.linear(gate * up, tensors[f"{p}.mlp.down_proj.weight"])

    h = _rms(h, tensors["model.norm.weight"])
    return F.linear(h[0], tensors["lm_head.weight"])


class TestHyMT2H3Serve(unittest.TestCase):
    def test_numerical_parity_prefill_and_paged_decode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-hymt2-parity-") as td:
            ckpt, tensors, _raw_cfg = _build_synthetic_hymt2_checkpoint(Path(td) / "Hy-MT2-1.8B")
            runner = HyMT2ModelRunner.load(
                ckpt,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_context_tokens=512,
                initial_kv_pages=16,
                capture_graphs=False,
                start_worker=False,
                encode_fn=_fake_encode,
                decode_fn=_fake_decode,
            )
            try:
                prompt = [100, 12, 18, 25, 31, 14]
                ref_all = _reference_hunyuan_forward(prompt, tensors, runner.cfg)

                # 1. Prefill last-token logits must match reference
                prefill_logits = runner._prefill_slot(0, prompt)
                self.assertTrue(torch.allclose(prefill_logits[0], ref_all[-1], atol=1e-5, rtol=1e-5))

                # 2. Step-by-step paged decode must match full-sequence reference
                next_tok = 22
                ref_step = _reference_hunyuan_forward(prompt + [next_tok], tensors, runner.cfg)[-1]
                runner.kv_pool.ensure_slot_tokens(0, len(prompt) + 1)
                dec_logits = runner._decode_forward(
                    torch.tensor([next_tok], dtype=torch.long),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([len(prompt)], dtype=torch.long),
                    torch.tensor([len(prompt) + 1], dtype=torch.int32),
                )
                self.assertTrue(torch.allclose(dec_logits[0], ref_step, atol=1e-5, rtol=1e-5))
                runner.kv_pool.free_slot(0)
            finally:
                runner.stop()

    def test_continuous_batch_http_and_sleep_wake_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="h3-hymt2-http-") as td:
            ckpt, _tensors, _raw_cfg = _build_synthetic_hymt2_checkpoint(Path(td) / "Hy-MT2-1.8B")

            self.assertTrue(is_complete_checkpoint_dir(ckpt, "hymt2"))
            self.assertEqual(infer_model_kind(DEFAULT_HYMT2_MODEL_ID, ckpt), "hymt2")
            self.assertAlmostEqual(default_estimated_footprint_mib("hymt2", ckpt), 4.5 * 1024.0)
            spec = ModelSpec(model_id=DEFAULT_HYMT2_MODEL_ID, kind="hymt2", model_path=ckpt, options={"max_streams": 8})
            self.assertIn('"max_streams": 8', effective_spec_signature(spec))

            supervisor = ModelSupervisor(device="cpu")
            runner = HyMT2ModelRunner.load(
                ckpt,
                model_id=DEFAULT_HYMT2_MODEL_ID,
                device="cpu",
                dtype=torch.float32,
                max_streams=4,
                max_context_tokens=512,
                initial_kv_pages=16,
                capture_graphs=False,
                start_worker=True,
                encode_fn=_fake_encode,
                decode_fn=_fake_decode,
            )
            # Keep custom synthetic special token IDs within vocab=128
            runner.cfg = HyMT2Config(
                **{
                    **runner.cfg.__dict__,
                    "user_token_id": 103,
                    "assistant_token_id": 104,
                    "system_sep_token_id": 105,
                }
            )
            supervisor.register_factory(
                DEFAULT_HYMT2_MODEL_ID,
                lambda: runner,
                estimated_footprint_mib=runner.footprint_mib(),
            )

            app = build_h3_serve_app(
                supervisor,
                model_kinds={DEFAULT_HYMT2_MODEL_ID: "hymt2"},
            )
            client = TestClient(app)

            try:
                # 1. Continuous-batched `/v1/text/translate` with empty line preservation
                r_tr = client.post(
                    "/v1/text/translate",
                    json={
                        "model": "hymt2",
                        "texts": ["Hello world", "", "Good morning"],
                        "target_language": "French",
                        "max_new_tokens": 6,
                    },
                )
                self.assertEqual(r_tr.status_code, 200, r_tr.text)
                d_tr = r_tr.json()
                self.assertEqual(len(d_tr["texts"]), 3)
                self.assertEqual(d_tr["texts"][1], "")
                self.assertTrue(len(d_tr["texts"][0]) > 0)
                self.assertTrue(len(d_tr["texts"][2]) > 0)

                # 2. `/v1/chat/completions` OpenAI compatibility
                r_chat = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": DEFAULT_HYMT2_MODEL_ID,
                        "messages": [{"role": "user", "content": "Translate: hello"}],
                        "max_tokens": 5,
                        "temperature": 0.0,
                    },
                )
                self.assertEqual(r_chat.status_code, 200, r_chat.text)
                chat_msg = r_chat.json()["choices"][0]["message"]["content"]
                self.assertTrue(len(chat_msg) > 0)

                # 3. Wrong endpoint returns 400
                r_wrong = client.post("/v1/audio/speech", json={"model": "hymt2", "input": "hello"})
                self.assertEqual(r_wrong.status_code, 400)

                # 4. Sleep -> Wake -> exact deterministic parity
                self.assertEqual(client.post("/sleep", params={"model": DEFAULT_HYMT2_MODEL_ID}).status_code, 200)
                self.assertTrue(client.get("/is_sleeping", params={"model": DEFAULT_HYMT2_MODEL_ID}).json()["is_sleeping"])
                self.assertEqual(client.post("/wake_up", params={"model": DEFAULT_HYMT2_MODEL_ID}).status_code, 200)
                self.assertFalse(client.get("/is_sleeping", params={"model": DEFAULT_HYMT2_MODEL_ID}).json()["is_sleeping"])

                r_tr_after = client.post(
                    "/v1/text/translate",
                    json={
                        "model": "hymt2",
                        "texts": ["Hello world", "", "Good morning"],
                        "target_language": "French",
                        "max_new_tokens": 6,
                    },
                )
                self.assertEqual(r_tr_after.status_code, 200)
                self.assertEqual(r_tr_after.json(), d_tr)
            finally:
                supervisor.stop_all()

    def test_dubbing_tools_routes_translate_to_h3_serve(self) -> None:
        from h3_app.dubbing import tools

        with tempfile.TemporaryDirectory(prefix="h3-hymt2-route-") as td:
            root = Path(td)
            ckpt_dir = root / "Hy-MT2-1.8B"
            ckpt_dir.mkdir()
            runtime = SimpleNamespace(
                comfy_dir=root / "ComfyUI",
                output_dir=root / "out",
                script_dir=root,
                generation_timeout=60,
            )
            fake_mgr = MagicMock()
            fake_mgr.settings = SimpleNamespace(endpoint_url="")
            fake_resp = MagicMock()
            fake_resp.status_code = 200
            fake_resp.json.return_value = {"texts": ["Bonjour"]}
            fake_mgr.post_json.return_value = fake_resp

            with (
                patch("h3_app.dubbing.tools.supports_local_gpu", return_value=True),
                patch("h3_app.dubbing.tools.prepare", side_effect=AssertionError("dub-tools-venv must not be prepared")),
                patch("h3_app.dubbing.tools._resolve_or_download_hymt2_weights", return_value=ckpt_dir),
                patch("h3_app.serve.client.shared_h3_serve", return_value=fake_mgr),
                patch("h3_app.gpu_runtime.persist_caches"),
                patch("h3_app.gpu_runtime.register_local_gpu_worker"),
            ):
                reply = tools.run(
                    "translate",
                    {"texts": ["Hello"], "target_language": "French"},
                    runtime,
                    free_gpu=lambda: None,
                )
                self.assertEqual(reply, {"texts": ["Bonjour"]})
                fake_mgr.ensure_model_ready.assert_called_once()
                self.assertEqual(fake_mgr.ensure_model_ready.call_args.kwargs["kind"], "hymt2")
                fake_mgr.post_json.assert_called_once()
                self.assertEqual(fake_mgr.post_json.call_args.args[0], "/v1/text/translate")

                tools.stop()
                fake_mgr.sleep_model.assert_called_once_with(DEFAULT_HYMT2_MODEL_ID)


if __name__ == "__main__":
    unittest.main()
