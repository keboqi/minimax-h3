"""Tests for Fish Audio S2-Pro TTS (Soundstage, Audio Studio, Dubbing) and Fish Audio Realtime1-Mini Podcast backend."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import wave

import numpy as np
import yaml

from h3_app.audio import pcm
from h3_app.audio.serving import s2pro as s2pro_serving
from h3_app.audio.tts import (
    DUBBING_SPEECH_ENGINES,
    ENGINE_BREEZE_TTS2,
    ENGINE_DRAMA3,
    ENGINE_S2_PRO,
    SPEECH_ENGINE_CHOICES,
    S2ProLineSpeaker,
    create_line_speaker,
    normalize_speech_engine,
    synthesize_single_speech,
)
from h3_app.config import RuntimeConfig
from h3_app.drama3.serving.generate import generate_drama3_served
from h3_app.generation.requests import Drama3Request
from h3_app.podcast import fish_realtime_serving, haru_serving, schema as podcast_schema
from h3_requirements import (
    DRAMA3_SGLANG_OMNI_REF,
    FISH_REALTIME_ATD_HF_REPO,
    FISH_REALTIME_THINKER_HF_REPO,
    S2_PRO_HF_REPO,
)


def _tone_wav_bytes(seconds: float = 1.2, rate: int = 24000, freq: float = 220.0) -> bytes:
    n = int(round(seconds * rate))
    t = np.arange(n, dtype=np.float32) / float(rate)
    samples = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return pcm.encode_wav(samples, rate)


class S2ProServingTests(unittest.TestCase):
    def test_top_k_clamping(self):
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(None), 30)
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(""), 30)
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(0), -1)
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(-5), -1)
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(15), 15)
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(50), 30)
        self.assertEqual(s2pro_serving.clamp_s2pro_top_k(4096), 30)

    def test_format_s2pro_text_preserves_drama3_tags_converts_scoped_and_phonemes(self):
        raw = "Listen, [hushed, uneasy] it's <whisper>breathing</whisper> by the 银行{yin2 hang2} <emphasis>now</emphasis>!"
        formatted = s2pro_serving.format_s2pro_text(raw)
        self.assertIn("[hushed, uneasy]", formatted)
        self.assertIn("[whisper] breathing", formatted)
        self.assertIn("[emphasis] now", formatted)
        self.assertNotIn("<whisper>", formatted)
        self.assertNotIn("</whisper>", formatted)
        self.assertNotIn("<emphasis>", formatted)
        self.assertIn("<|phoneme_start|>yin2<|phoneme_end|>", formatted)
        self.assertIn("<|phoneme_start|>hang2<|phoneme_end|>", formatted)

    def test_settings_memory_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = RuntimeConfig.from_environment(root, {"COMFY_DIR": str(root / "ComfyUI")})
            standalone = s2pro_serving.S2ProSettings.from_environment(rt)
            self.assertEqual(standalone.port, 8095)
            # 24 GB GPU -> CPU preprocessing automatically enabled
            self.assertTrue(standalone.use_cpu_preprocessing(24 * 1024))
            # 96 GB GPU -> GPU preprocessing enabled
            self.assertFalse(standalone.use_cpu_preprocessing(96 * 1024))
            cmd_24 = s2pro_serving.S2ProServer(standalone).command(total_mib=24 * 1024)
            self.assertIn("--model-name", cmd_24)
            self.assertIn(S2_PRO_HF_REPO, cmd_24)
            self.assertIn("--preprocessing.gpu", cmd_24)
            self.assertIn("null", cmd_24)

            colocated = s2pro_serving.S2ProSettings.from_environment(rt, colocated=True)
            self.assertTrue(colocated.use_cpu_preprocessing(141 * 1024))
            # Co-located on 96 GiB RTX PRO 6000 with ~28 GiB free after Thinker loads:
            # SGLang applies mem_fraction_static to FREE memory, so it must stay well
            # above S2-Pro's ~9.2 GiB weights (min viable ~0.33) while leaving vocoder headroom.
            frac_96 = colocated.mem_fraction(96 * 1024, free_mib=28 * 1024)
            self.assertGreaterEqual(frac_96, 0.50)
            self.assertLessEqual(frac_96, 0.65)
            # Co-located on 141 GiB H200 with ~68 GiB free -> ~0.29 (~20 GiB static pool).
            frac_141 = colocated.mem_fraction(141 * 1024, free_mib=68 * 1024)
            self.assertGreaterEqual(frac_141, 0.25)
            self.assertLessEqual(frac_141, 0.35)
            self.assertIn("--tts_engine.engine.cuda_graph_max_bs", s2pro_serving.S2ProServer(colocated).command(total_mib=141 * 1024, free_mib=68 * 1024))

            # A100 40G caps graph capture & injects SM80/Ampere compatibility shim via PYTHONPATH.
            srv_40 = s2pro_serving.S2ProServer(standalone)
            cmd_40 = srv_40.command(total_mib=40 * 1024)
            self.assertIn("--tts_engine.engine.max_running_requests", cmd_40)
            self.assertIn("--tts_engine.engine.cuda_graph_max_bs", cmd_40)
            mrr = int(cmd_40[cmd_40.index("--tts_engine.engine.max_running_requests") + 1])
            cg_bs = int(cmd_40[cmd_40.index("--tts_engine.engine.cuda_graph_max_bs") + 1])
            self.assertGreaterEqual(cg_bs, mrr)
            env_40 = srv_40.server_env()
            self.assertEqual(env_40["H3_S2PRO_SM_COMPAT"], "1")
            self.assertIn(str(s2pro_serving.S2PRO_COMPAT_DIR), env_40["PYTHONPATH"].split(os.pathsep))

    def test_s2pro_sm80_compat_sitecustomize_in_subprocess(self):
        """Verify s2pro_compat/sitecustomize.py auto-patches S2-Pro modules for A100 (SM80)."""
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            fake_pkg = Path(tmp) / "fake_site"
            base = fake_pkg / "sglang_omni" / "models" / "fishaudio_s2_pro"
            t2s = base / "fish_speech" / "models" / "text2semantic"
            t2s.mkdir(parents=True, exist_ok=True)
            for pkg_dir in (
                fake_pkg / "sglang_omni",
                fake_pkg / "sglang_omni" / "models",
                base,
                base / "fish_speech",
                base / "fish_speech" / "models",
                t2s,
            ):
                (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

            (base / "engine_builder.py").write_text(
                "\n".join([
                    "_VALIDATED_AUTO_ATTENTION_BACKENDS = {89: 'flashinfer', 90: 'fa3', 100: 'flashinfer', 120: 'flashinfer'}",
                    "_SM = 80",
                    "_FI = True",
                    "def get_visible_gpu_sm_version(gpu_id): return _SM",
                    "def is_flashinfer_available(): return _FI",
                    "def resolve_fast_ar_attention_backend(*, gpu_id: int) -> str:",
                    "    sm = get_visible_gpu_sm_version(gpu_id)",
                    "    backend = _VALIDATED_AUTO_ATTENTION_BACKENDS.get(sm)",
                    "    if backend is None:",
                    "        raise RuntimeError(f'FishAudio S2-Pro Fast-AR does not support SM{sm}')",
                    "    if backend == 'flashinfer' and not is_flashinfer_available():",
                    "        raise RuntimeError('FlashInfer unavailable')",
                    "    return backend",
                ]),
                encoding="utf-8",
            )
            (t2s / "audio_decoder.py").write_text(
                "\n".join([
                    "from functools import cache",
                    "from types import SimpleNamespace",
                    "_CAP = (8, 0)",
                    "class _FakeTensor:",
                    "    def __init__(self, shape, data=None, index=0):",
                    "        self.shape = tuple(shape)",
                    "        self.data = {} if data is None else data",
                    "        self.device = SimpleNamespace(type='cuda', index=index)",
                    "    def __getitem__(self, item):",
                    "        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], slice):",
                    "            sl = item[1]",
                    "            start = 0 if sl.start is None else sl.start",
                    "            stop = self.shape[1] if sl.stop is None else sl.stop",
                    "            return _FakeTensor((self.shape[0], stop - start, self.shape[2], self.shape[3]), (self.data, start, stop), self.device.index)",
                    "        return self",
                    "    def copy_(self, other):",
                    "        target_dict, start, stop = self.data",
                    "        for p in range(start, stop):",
                    "            target_dict[p] = other.data",
                    "        return self",
                    "    def transpose(self, a, b):",
                    "        s = list(self.shape); s[a], s[b] = s[b], s[a]",
                    "        return _FakeTensor(tuple(s), self.data, self.device.index)",
                    "class _FakeF:",
                    "    calls = []",
                    "    @classmethod",
                    "    def scaled_dot_product_attention(cls, q, k, v, attn_mask=None, is_causal=False, enable_gqa=False):",
                    "        cls.calls.append((q.shape, k.shape, v.shape, attn_mask, is_causal, enable_gqa, dict(k.data[0])))",
                    "        return _FakeTensor(q.shape, {'q': q.data, 'k_len': k.shape[2]}, q.device.index)",
                    "F = _FakeF",
                    "class _FakeCuda:",
                    "    @staticmethod",
                    "    def get_device_capability(idx): return _CAP",
                    "class _TorchProxy:",
                    "    cuda = _FakeCuda()",
                    "torch = _TorchProxy()",
                    "@cache",
                    "def fast_ar_uses_fa3(device_index: int) -> bool:",
                    "    major, minor = torch.cuda.get_device_capability(device_index)",
                    "    sm = major * 10 + minor",
                    "    if sm == 90: return True",
                    "    if sm in (89, 100, 120): return False",
                    "    raise RuntimeError(f'unsupported SM{sm}')",
                    "def cuda_kvcache_attention(*, q, k_cache, v_cache, k, v, cache_seqlens, causal, num_splits, cache_position):",
                    "    raise AssertionError('should use SDPA on SM80 instead of upstream FlashInfer/FA3')",
                ]),
                encoding="utf-8",
            )

            script = "\n".join([
                "import sglang_omni.models.fishaudio_s2_pro.engine_builder as eb",
                "import sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder as ad",
                "# 1. SM80 resolves flashinfer when available, triton fallback when unavailable",
                "eb._SM = 80; eb._FI = True",
                "assert eb.resolve_fast_ar_attention_backend(gpu_id=0) == 'flashinfer'",
                "eb._FI = False",
                "assert eb.resolve_fast_ar_attention_backend(gpu_id=0) == 'triton'",
                "# SM90 still resolves fa3; unsupported SM75 still raises",
                "eb._SM = 90; eb._FI = True",
                "assert eb.resolve_fast_ar_attention_backend(gpu_id=0) == 'fa3'",
                "eb._SM = 75",
                "try:",
                "    eb.resolve_fast_ar_attention_backend(gpu_id=0)",
                "    raise AssertionError('SM75 should fail')",
                "except RuntimeError:",
                "    pass",
                "# 2. audio_decoder fast_ar_uses_fa3 allows SM80 without raising",
                "assert ad.fast_ar_uses_fa3(0) is False",
                "# 3. SDPA Fast-AR attention updates KV cache and invokes batched GQA SDPA with is_causal=False",
                "bsz, n_q, n_kv, d = 2, 8, 2, 16",
                "k_cache = ad._FakeTensor((bsz, 10, n_kv, d))",
                "v_cache = ad._FakeTensor((bsz, 10, n_kv, d))",
                "for pos in range(3):",
                "    q = ad._FakeTensor((bsz, 1, n_q, d), data=f'q{pos}')",
                "    k = ad._FakeTensor((bsz, 1, n_kv, d), data=f'k{pos}')",
                "    v = ad._FakeTensor((bsz, 1, n_kv, d), data=f'v{pos}')",
                "    out = ad.cuda_kvcache_attention(",
                "        q=q, k_cache=k_cache, v_cache=v_cache, k=k, v=v,",
                "        cache_seqlens=None, causal=True, num_splits=0, cache_position=pos,",
                "    )",
                "    assert out.shape == (bsz, 1, n_q, d)",
                "    q_s, k_s, v_s, mask, is_c, gqa, seen = ad.F.calls[-1]",
                "    assert q_s == (bsz, n_q, 1, d)",
                "    assert k_s == (bsz, n_kv, pos + 1, d) and v_s == (bsz, n_kv, pos + 1, d)",
                "    assert mask is None and is_c is False and gqa is True",
                "    assert seen[pos] == f'k{pos}'",
                "print('SM80_COMPAT_OK')",
            ])
            env = dict(os.environ)
            env["H3_S2PRO_SM_COMPAT"] = "1"
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONPATH"] = os.pathsep.join([str(s2pro_serving.S2PRO_COMPAT_DIR), str(fake_pkg)])
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("SM80_COMPAT_OK", proc.stdout)

    def test_payload_and_engine_registration(self):
        self.assertEqual(normalize_speech_engine("s2_pro"), ENGINE_S2_PRO)
        self.assertEqual(normalize_speech_engine("S2-Pro"), ENGINE_S2_PRO)
        self.assertEqual(normalize_speech_engine("fishaudio/s2-pro"), ENGINE_S2_PRO)
        self.assertIn(("S2 Pro", ENGINE_S2_PRO), SPEECH_ENGINE_CHOICES)
        self.assertIn(("S2 Pro", ENGINE_S2_PRO), DUBBING_SPEECH_ENGINES)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = RuntimeConfig.from_environment(root, {"COMFY_DIR": str(root / "ComfyUI")})
            speaker = create_line_speaker(rt, "s2_pro")
            self.assertIsInstance(speaker, S2ProLineSpeaker)
            self.assertEqual(speaker.take_engine_id, "sglang:s2_pro")

            ref = root / "ref.wav"
            ref.write_bytes(_tone_wav_bytes(1.0))
            payload = speaker.server.payload(
                text="Hello [chuckle] <soft>friend</soft>.",
                reference=ref,
                transcript="Reference transcript.",
                max_new_tokens=9999,
                sampling={"temperature": 0.8, "top_p": 0.8, "top_k": 0, "seed": 42},
            )
            self.assertEqual(payload["model"], S2_PRO_HF_REPO)
            self.assertEqual(payload["top_k"], -1)
            self.assertEqual(payload["max_new_tokens"], 2048)
            self.assertEqual(payload["seed"], 42)
            self.assertEqual(payload["input"], "Hello [chuckle] [soft voice] friend.")
            self.assertEqual(payload["references"][0]["text"], "Reference transcript.")

    def test_soundstage_generate_with_s2_pro_uses_drama3_tags_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "ComfyUI" / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            rt = RuntimeConfig.from_environment(root, {"COMFY_DIR": str(root / "ComfyUI")})
            ref_wav = root / "alice.wav"
            ref_wav.write_bytes(_tone_wav_bytes(1.5, rate=24000))

            captured_payloads: list[dict] = []
            wav_44k = _tone_wav_bytes(1.8, rate=44100, freq=260.0)

            class FakeS2ProServer:
                label = "SGLang-Omni S2-Pro"
                take_engine_id = "sglang:s2_pro"
                max_workers = 4

                def stage_reference(self, path):
                    return Path(path)

                def ensure_ready(self, free_gpu, progress=lambda _m: None, *, hf_token=None, evict=True):
                    del free_gpu, progress, hf_token, evict

                def payload(self, *, text, reference, transcript, max_new_tokens, sampling):
                    body = {
                        "input": s2pro_serving.format_s2pro_text(text),
                        "reference": str(reference),
                        "transcript": transcript,
                        "max_new_tokens": max_new_tokens,
                        "top_k": s2pro_serving.clamp_s2pro_top_k(sampling.get("top_k")),
                    }
                    captured_payloads.append(body)
                    return body

                def speech(self, payload):
                    del payload
                    return wav_44k

            req = Drama3Request(
                text="Alice: Hold on, [whisper] did you hear that <emphasis>sound</emphasis>?",
                voices=((0, str(ref_wav), "Hello from Alice."),),
                voice_names=((0, "Alice"),),
                title="S2 Pro Soundstage Test",
                script_mode="Basic",
                temperature=0.8,
                top_p=0.8,
                top_k=0,
                parallel=1,
                retries=0,
                word_timing=False,
                tts_engine=ENGINE_S2_PRO,
            )

            with (
                patch("h3_app.audio.serving.shared_s2pro_server", return_value=FakeS2ProServer()),
                patch("h3_app.drama3.serving.audio.save_mp3", side_effect=lambda s, r, p: Path(p).write_bytes(b"MP3")),
            ):
                updates = list(generate_drama3_served(req, runtime=rt, free_gpu=lambda: None))

            self.assertTrue(captured_payloads)
            self.assertIn("[whisper]", captured_payloads[0]["input"])
            self.assertIn("[emphasis] sound", captured_payloads[0]["input"])
            self.assertNotIn("<emphasis>", captured_payloads[0]["input"])
            self.assertEqual(captured_payloads[0]["top_k"], -1)
            final_status = updates[-1].status
            self.assertIn("S2 Pro", final_status)

    def test_synthesize_single_speech_s2_pro(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = RuntimeConfig.from_environment(root, {"COMFY_DIR": str(root / "ComfyUI")})
            wav_44k = _tone_wav_bytes(1.1, rate=44100)

            class FakeSpeaker:
                label = "S2 Pro (SGLang-Omni S2-Pro)"
                settings = SimpleNamespace()

                def ready(self, free_gpu, hf_token=None):
                    del free_gpu, hf_token
                    return iter(())

                def reference(self, path):
                    return Path(path)

                def speak(self, lines, *, sampling, parallel, keep_going=False):
                    del lines, parallel, keep_going
                    self.last_sampling = sampling
                    samples, rate = pcm.decode_wav(wav_44k)
                    from h3_app.drama3.serving.speech import SpokenLine

                    yield [SpokenLine("single", wav_44k, samples, rate, "")]

            fake = FakeSpeaker()
            with patch("h3_app.audio.tts.create_line_speaker", return_value=fake):
                res = synthesize_single_speech(
                    "Hello [chuckle] world!",
                    rt,
                    engine=ENGINE_S2_PRO,
                    temperature=0.8,
                    top_p=0.8,
                    top_k=50,
                    seed=7,
                    align_output=False,
                    free_gpu=lambda: None,
                )
            self.assertEqual(res.engine, ENGINE_S2_PRO)
            self.assertEqual(fake.last_sampling["top_k"], 30)
            self.assertEqual(fake.last_sampling["seed"], 7)
            self.assertTrue(res.audio_path.is_file())


class FishRealtimePodcastTests(unittest.TestCase):
    def test_schema_supports_fish_realtime1_mini(self):
        self.assertIn("fish_realtime1_mini", podcast_schema.SERVING_BACKENDS)
        self.assertIn("fish_realtime1_mini", podcast_schema.PARALLEL_SERVING_BACKENDS)
        self.assertIn("fish_realtime1_mini", podcast_schema.TIMED_BEAT_BACKENDS)
        self.assertEqual(podcast_schema.default_port_for_backend("fish_realtime1_mini"), 8093)
        self.assertEqual(
            podcast_schema.default_model_for_backend("fish_realtime1_mini"),
            FISH_REALTIME_THINKER_HF_REPO,
        )
        self.assertEqual(podcast_schema.default_beat_mode_for_backend("fish_realtime1_mini"), "timed")

        proj = podcast_schema.new_project_payload("Fish RT Test")
        proj["serving"]["backend"] = "fish_realtime1_mini"
        proj["serving"]["port"] = 8093
        proj["serving"]["model_path"] = FISH_REALTIME_THINKER_HF_REPO
        proj["serving"]["max_model_len"] = 32768
        norm = podcast_schema.normalize_project(proj)
        self.assertEqual(norm["serving"]["backend"], "fish_realtime1_mini")
        self.assertEqual(norm["serving"]["max_model_len"], 32768)
        self.assertEqual(norm["serving"]["beat_mode"], "timed")

        # GPU-aware context peaks: RTX PRO 6000 (96 GB) unlocks 32K, H200 / multi-GPU unlocks 128K.
        self.assertEqual(fish_realtime_serving.fish_gpu_peak_context_tokens(95.6, gpu_count=1), 32768)
        self.assertEqual(fish_realtime_serving.fish_gpu_peak_context_tokens(141.0, gpu_count=1), 131072)
        self.assertEqual(fish_realtime_serving.fish_gpu_peak_context_tokens(80.0, gpu_count=2), 131072)
        self.assertEqual(fish_realtime_serving.fish_gpu_peak_context_tokens(80.0, gpu_count=1), 16384)
        self.assertEqual(
            fish_realtime_serving.effective_fish_context_tokens(65536, gpu_total_gib=95.6, gpu_count=1, remote=False),
            32768,
        )
        self.assertEqual(
            fish_realtime_serving.effective_fish_context_tokens(131072, gpu_total_gib=95.6, gpu_count=1, remote=True),
            131072,
        )

    def test_fish_frontend_context_compat_in_subprocess(self):
        """Verify s2pro_compat/sitecustomize.py lifts FishFrontend's 16K token & 40-message caps."""
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            fake_pkg = Path(tmp) / "fake_site"
            fr = fake_pkg / "sglang_omni" / "models" / "fish_realtime"
            fr.mkdir(parents=True, exist_ok=True)
            for pkg_dir in (
                fake_pkg / "sglang_omni",
                fake_pkg / "sglang_omni" / "models",
                fr,
            ):
                (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

            (fr / "frontend.py").write_text(
                "\n".join([
                    "SAMPLE_RATE_HZ = 16000",
                    "MAX_HISTORY_SAMPLES = SAMPLE_RATE_HZ * 600",
                    "MAX_CONTEXT_TOKENS = 16384",
                    "class _MaxLen:",
                    "    def __init__(self, max_length): self.max_length = max_length",
                    "class _Field:",
                    "    def __init__(self, n): self.metadata = [_MaxLen(n)]",
                    "class Completion:",
                    "    rebuilt = False",
                    "    model_fields = {'messages': _Field(40)}",
                    "    @classmethod",
                    "    def model_rebuild(cls, force=False): cls.rebuilt = bool(force)",
                ]),
                encoding="utf-8",
            )
            script = "\n".join([
                "import sglang_omni.models.fish_realtime.frontend as fe",
                "assert fe.MAX_CONTEXT_TOKENS == 32768, fe.MAX_CONTEXT_TOKENS",
                "assert fe.MAX_HISTORY_SAMPLES >= 16000 * 1200, fe.MAX_HISTORY_SAMPLES",
                "assert fe.Completion.model_fields['messages'].metadata[0].max_length == 80",
                "assert fe.Completion.rebuilt is True",
                "print('FISH_CTX_COMPAT_OK')",
            ])
            env = dict(os.environ)
            env["H3_S2PRO_SM_COMPAT"] = "1"
            env["H3_FISH_THINKER_MAX_CONTEXT"] = "32768"
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONPATH"] = os.pathsep.join([str(s2pro_serving.S2PRO_COMPAT_DIR), str(fake_pkg)])
            proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("FISH_CTX_COMPAT_OK", proc.stdout)

    def test_gpu_layout_single_and_multi_gpu(self):
        opt_a = fish_realtime_serving.select_fish_gpu_layout([141.0])
        self.assertTrue(opt_a["colocated"])
        self.assertEqual(opt_a["thinker_gpu"], 0)
        self.assertEqual(opt_a["tts_gpu"], 0)
        self.assertAlmostEqual(opt_a["thinker_mem_fraction"], 0.553, places=2)

        opt_b = fish_realtime_serving.select_fish_gpu_layout([80.0, 80.0])
        self.assertFalse(opt_b["colocated"])
        self.assertEqual(opt_b["thinker_gpu"], 0)
        self.assertEqual(opt_b["tts_gpu"], 1)
        self.assertGreaterEqual(opt_b["thinker_mem_fraction"], 0.85)

    def test_thinker_yaml_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yaml_path = fish_realtime_serving.write_fish_thinker_yaml(
                root / "thinker.yaml",
                thinker_dir=root / "thinker",
                atd_dir=root / "atd",
                mem_fraction_static=0.55,
                context_length=32768,
                max_running_requests=4,
            )
            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["config_cls"], "FishThinkerPipelineConfig")
            stage = parsed["stages"]["thinker"]
            self.assertFalse(stage["factory"]["enable_thinking"])
            self.assertTrue(stage["factory"]["trust_checkpoint_code"])
            self.assertEqual(stage["engine"]["context_length"], 32768)
            self.assertEqual(stage["engine"]["max_running_requests"], 4)

            rt = RuntimeConfig.from_environment(root, {"COMFY_DIR": str(root / "ComfyUI")})
            cfg = haru_serving.HaruServerConfig(
                backend="fish_realtime1_mini",
                port=8093,
                model_path=FISH_REALTIME_THINKER_HF_REPO,
                max_model_len=32768,
            )
            srv = fish_realtime_serving.ManagedFishRealtimeServer(rt, cfg)
            env = srv._thinker_env(root / "venv", gpu_id=0, context_tokens=32768)
            self.assertEqual(env["H3_S2PRO_SM_COMPAT"], "1")
            self.assertEqual(env["H3_FISH_THINKER_MAX_CONTEXT"], "32768")
            self.assertIn(str(s2pro_serving.S2PRO_COMPAT_DIR), env["PYTHONPATH"].split(os.pathsep))

            cmd = fish_realtime_serving.fish_thinker_serve_command(
                "/opt/venv/bin/sgl-omni", config_yaml=yaml_path, port=8093
            )
            self.assertIn("--thinker.factory.trust_checkpoint_code", cmd)
            self.assertIn("8093", cmd)

    def test_sanitize_thinker_reply_and_pcm_encoding(self):
        self.assertEqual(
            fish_realtime_serving.sanitize_fish_thinker_reply("<think>plan it</think>Host A: **Hey there!** [chuckle]"),
            "Hey there! [chuckle]",
        )
        self.assertEqual(fish_realtime_serving.sanitize_fish_thinker_reply("<think>cut off mid thought"), "")
        self.assertEqual(fish_realtime_serving.sanitize_fish_thinker_reply("<tool_call>foo</tool_call>"), "")

        samples = 0.2 * np.sin(2.0 * np.pi * 240.0 * np.arange(24000, dtype=np.float32) / 24000.0)
        b64 = fish_realtime_serving.pcm24k_to_wav16k_b64(samples)
        raw = base64.b64decode(b64)
        with wave.open(io.BytesIO(raw), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertGreater(wf.getnframes(), 8000)

    def test_fish_realtime_duplex_pair_cross_wires_audio_and_injects_beats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media_dir = root / "media"
            media_dir.mkdir(parents=True, exist_ok=True)
            ref_a_b64 = base64.b64encode(_tone_wav_bytes(1.0, rate=24000, freq=180.0)).decode("ascii")
            ref_b_b64 = base64.b64encode(_tone_wav_bytes(1.0, rate=24000, freq=320.0)).decode("ascii")

            thinker_calls: list[dict] = []
            tts_calls: list[dict] = []

            class FakeS2Pro:
                settings = SimpleNamespace(media_dir=media_dir)

                def payload(self, *, text, reference, transcript, max_new_tokens, sampling):
                    body = {
                        "input": text,
                        "reference": str(reference),
                        "transcript": transcript,
                        "max_new_tokens": max_new_tokens,
                        "sampling": sampling,
                    }
                    tts_calls.append(body)
                    return body

                def speech(self, payload):
                    freq = 210.0 if "host_a" in payload["reference"] else 360.0
                    return _tone_wav_bytes(0.45, rate=44100, freq=freq)

            def fake_post(url, json=None, timeout=None):
                del url, timeout
                thinker_calls.append(json)
                last_msg = (json or {}).get("messages", [{}])[-1]
                content = last_msg.get("content")
                if isinstance(content, list):
                    cue_texts = [p.get("text", "") for p in content if p.get("type") == "text"]
                    if any("35B MoE" in t for t in cue_texts):
                        text = "<think>cue</think>Thanks Alex, [chuckle] those 35B MoE active parameters are wild!"
                    else:
                        text = "<think>stale</think>Stale prefetch reply before cue arrived."
                else:
                    text = "<think>opening</think>Welcome back to the studio, Maya!"
                resp = MagicMock()
                resp.ok = True
                resp.status_code = 200
                resp.json.return_value = {"choices": [{"message": {"role": "assistant", "content": text}}]}
                return resp

            cfg = haru_serving.HaruServerConfig(
                backend="fish_realtime1_mini",
                port=8093,
                model_path=FISH_REALTIME_THINKER_HF_REPO,
                max_model_len=8192,
            )
            card_a = {
                "name": "Alex",
                "partner": "Maya",
                "language": "en",
                "instructions": "Alex is host A.",
                "reference_transcript": "Alex voice reference.",
                "backchannel_level": "mid",
            }
            card_b = {
                "name": "Maya",
                "partner": "Alex",
                "language": "en",
                "instructions": "Maya is host B.",
                "reference_transcript": "Maya voice reference.",
                "backchannel_level": "mid",
            }

            with patch("requests.Session.post", side_effect=fake_post):
                pair, tick0 = fish_realtime_serving.FishRealtimeDuplexPair.open(
                    cfg,
                    card_a=card_a,
                    card_b=card_b,
                    ref_a_b64=ref_a_b64,
                    ref_b_b64=ref_b_b64,
                    speak_first_a=True,
                    s2pro_server=FakeS2Pro(),
                )
                with pair:
                    self.assertIn("Welcome back", tick0.text_a)
                    self.assertGreater(float(np.max(np.abs(tick0.frame_a))), 0.01)

                    # Inject a live director beat for Host B and advance ticks through turn handoff.
                    pair.inject_text("host_b", "Bring up the 35B MoE active parameters!", respond=True)
                    heard_b = False
                    texts_b: list[str] = []
                    zeros = np.zeros(podcast_schema.FRAME_SAMPLES, dtype=np.float32)
                    for _ in range(12):
                        tk = pair.step(zeros, zeros)
                        if tk.text_b:
                            texts_b.append(tk.text_b)
                        if float(np.max(np.abs(tk.frame_b))) > 0.01:
                            heard_b = True
                            break
                    self.assertTrue(heard_b)
                    # Prefetch invalidation: Host B immediately adopts the mid-playout injected cue
                    # on their very next turn without polluting history with the stale prefetch.
                    self.assertTrue(any("35B MoE active parameters" in t for t in texts_b), msg=str(texts_b))
                    self.assertEqual(len(pair._hosts["host_b"].history), 1)
                    self.assertEqual(len(pair._hosts["host_b"].pending_cues), 0)

            # Verify Host B's committed Thinker call received Host A's spoken audio AND the injected cue.
            cued_calls = [
                c["messages"][-1]
                for c in thinker_calls
                if isinstance(c["messages"][-1].get("content"), list)
                and any(
                    p.get("type") == "text" and "35B MoE" in p.get("text", "")
                    for p in c["messages"][-1]["content"]
                )
            ]
            self.assertEqual(len(cued_calls), 1)
            part_types = [p["type"] for p in cued_calls[0]["content"]]
            self.assertIn("input_audio", part_types)
            self.assertIn("text", part_types)
            # Verify S2-Pro received per-host voice references and transcripts.
            self.assertGreaterEqual(len(tts_calls), 2)
            self.assertEqual(tts_calls[0]["transcript"], "Alex voice reference.")
            self.assertTrue(any(c["transcript"] == "Maya voice reference." and "35B MoE" in c["input"] for c in tts_calls))

    def test_h3_prepare_plans_fish_realtime_backend(self):
        import h3_prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = RuntimeConfig.from_environment(root, {"COMFY_DIR": str(root / "ComfyUI")})
            with patch.dict(os.environ, {"H3_PODCAST_HARU_BACKEND": "fish_realtime1_mini"}, clear=False):
                steps = h3_prepare.plan(("haru",), rt, root / "logs", files=False, others=True)
            labels = [lbl for lbl, _ in steps]
            self.assertIn("SGLang-Omni environment", labels)
            self.assertIn("Fish Realtime1-Mini + S2-Pro checkpoints", labels)

    def test_sglang_omni_pin_includes_fish_realtime(self):
        self.assertTrue(DRAMA3_SGLANG_OMNI_REF.startswith("9563428e"))
        self.assertEqual(FISH_REALTIME_ATD_HF_REPO, "fishaudio/realtime1-mini-atd")


if __name__ == "__main__":
    unittest.main()
