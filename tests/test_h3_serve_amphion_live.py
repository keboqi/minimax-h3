"""Unit tests for native `AmphionLiveRunner` and `/ws/amphionlive` in `h3-serve`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch

from h3_app.podcast.amphion_server_wrapper import ThinkerSamplingConfig
from h3_app.serve.app import build_h3_serve_app
from h3_app.serve.memory import ModelSupervisor
from h3_app.serve.models.amphion_live import AmphionLiveRunner
from h3_app.serve.models.amphion_talker import AmphionTalkerBridge
from h3_app.serve.models.s2pro import FRAME_LENGTH, S2ProModelRunner, _ActiveStream
from h3_app.serve.registry import ModelSpec, infer_model_kind, register_model_spec


def _build_synthetic_amphion_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab = {"<pad>": 0, "<eos>": 1, "Hello": 2, "podcast": 3, "host": 4, "world": 5, "<unk>": 6}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(root / "tokenizer.json"))

    h = 32
    inter = 48
    hq, hk, hd = 4, 2, 16
    l_hk, l_hv, l_hd = 2, 4, 8
    conv_dim = 2 * l_hk * l_hd + l_hv * l_hd
    val_dim = l_hv * l_hd

    cfg = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "vocab_size": len(vocab),
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": hq,
        "num_key_value_heads": hk,
        "head_dim": hd,
        "attn_output_gate": True,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 256,
        "eos_token_id": 1,
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": l_hk,
        "linear_num_value_heads": l_hv,
        "linear_key_head_dim": l_hd,
        "linear_value_head_dim": l_hd,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "duplex_config.json").write_text(json.dumps({"speech_delay_frames": 1, "header_frames": 0}), encoding="utf-8")

    torch.manual_seed(17)
    p = "model.language_model"
    sd: dict[str, torch.Tensor] = {
        f"{p}.embed_tokens.weight": torch.randn(len(vocab), h) * 0.05,
        f"{p}.norm.weight": torch.ones(h),
        "lm_head.weight": torch.randn(len(vocab), h) * 0.05,
        # Layer 0: GatedDeltaNet linear_attention
        f"{p}.layers.0.input_layernorm.weight": torch.ones(h),
        f"{p}.layers.0.post_attention_layernorm.weight": torch.ones(h),
        f"{p}.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(conv_dim, h) * 0.05,
        f"{p}.layers.0.linear_attn.in_proj_z.weight": torch.randn(val_dim, h) * 0.05,
        f"{p}.layers.0.linear_attn.in_proj_b.weight": torch.randn(l_hv, h) * 0.05,
        f"{p}.layers.0.linear_attn.in_proj_a.weight": torch.randn(l_hv, h) * 0.05,
        f"{p}.layers.0.linear_attn.conv1d.weight": torch.randn(conv_dim, 1, 4) * 0.05,
        f"{p}.layers.0.linear_attn.A_log": torch.zeros(l_hv),
        f"{p}.layers.0.linear_attn.dt_bias": torch.zeros(l_hv),
        f"{p}.layers.0.linear_attn.norm.weight": torch.ones(l_hd),
        f"{p}.layers.0.linear_attn.out_proj.weight": torch.randn(h, val_dim) * 0.05,
        f"{p}.layers.0.mlp.gate_proj.weight": torch.randn(inter, h) * 0.05,
        f"{p}.layers.0.mlp.up_proj.weight": torch.randn(inter, h) * 0.05,
        f"{p}.layers.0.mlp.down_proj.weight": torch.randn(h, inter) * 0.05,
        # Layer 1: Full GQA Attention with attn_output_gate=True
        f"{p}.layers.1.input_layernorm.weight": torch.ones(h),
        f"{p}.layers.1.post_attention_layernorm.weight": torch.ones(h),
        f"{p}.layers.1.self_attn.q_proj.weight": torch.randn(hq * hd * 2, h) * 0.05,
        f"{p}.layers.1.self_attn.k_proj.weight": torch.randn(hk * hd, h) * 0.05,
        f"{p}.layers.1.self_attn.v_proj.weight": torch.randn(hk * hd, h) * 0.05,
        f"{p}.layers.1.self_attn.o_proj.weight": torch.randn(h, hq * hd) * 0.05,
        f"{p}.layers.1.self_attn.q_norm.weight": torch.ones(hd),
        f"{p}.layers.1.self_attn.k_norm.weight": torch.ones(hd),
        f"{p}.layers.1.mlp.gate_proj.weight": torch.randn(inter, h) * 0.05,
        f"{p}.layers.1.mlp.up_proj.weight": torch.randn(inter, h) * 0.05,
        f"{p}.layers.1.mlp.down_proj.weight": torch.randn(h, inter) * 0.05,
    }
    save_file(sd, str(root / "model-00001-of-00001.safetensors"))

    save_file(
        {
            "norm.weight": torch.ones(16),
            "norm.bias": torch.zeros(16),
            "fc1.weight": torch.randn(h, 16) * 0.05,
            "fc1.bias": torch.zeros(h),
            "fc2.weight": torch.randn(h, h) * 0.05,
            "fc2.bias": torch.zeros(h),
        },
        str(root / "audio_proj.safetensors"),
    )
    save_file(
        {
            "control_embedding.weight": torch.randn(5, h) * 0.05,
            "control_head.weight": torch.randn(5, h) * 0.05,
            "control_head.bias": torch.zeros(5),
        },
        str(root / "heads.safetensors"),
    )
    return root


def test_amphion_live_load_sleep_wake_and_websocket(tmp_path: Path) -> None:
    model_dir = _build_synthetic_amphion_dir(tmp_path / "AmphionLive-1.0-9B")
    assert infer_model_kind("AmphionLive/AmphionLive-1.0-9B", model_dir) == "amphion_live"

    runner = AmphionLiveRunner.load(model_dir, device="cpu", dtype=torch.float32)
    try:
        assert runner.audio_proj is not None
        assert runner.control_embed_w is not None
        proj_out = runner.audio_proj.forward(torch.randn(3, 16))
        assert proj_out.shape == (3, 32)

        greedy_cfg = ThinkerSamplingConfig(temperature=0.0, repetition_penalty=1.0, frequency_penalty=0.0, no_repeat_ngram_size=0)
        out1 = runner.generate_turn("Hello podcast", max_new_tokens=5, sampling_cfg=greedy_cfg)
        assert isinstance(out1["text"], str)

        runner.sleep()
        assert runner.is_sleeping
        runner.wake_up()
        assert not runner.is_sleeping

        out2 = runner.generate_turn("Hello podcast", max_new_tokens=5, sampling_cfg=greedy_cfg)
        assert out1 == out2
    finally:
        runner.stop()

    # Full-duplex WebSocket `/ws/amphionlive` test
    supervisor = ModelSupervisor(device="cpu")
    spec = ModelSpec(model_id="AmphionLive/AmphionLive-1.0-9B", kind="amphion_live", model_path=model_dir)
    register_model_spec(supervisor, spec)
    app = build_h3_serve_app(supervisor, model_kinds={"AmphionLive/AmphionLive-1.0-9B": "amphion_live"})

    client = TestClient(app)
    with client.websocket_connect("/ws/amphionlive?model=amphion-live") as ws:
        ws.send_text(json.dumps({"type": "session.start", "instructions": "Be concise", "temperature": 0.0}))
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "session.ready"
        assert ready["input_sample_rate"] == 16000

        ws.send_text(json.dumps({"type": "session.update", "instructions": "Be concise", "temperature": 0.0}))
        assert json.loads(ws.receive_text())["type"] == "session.updated"

        ws.send_bytes(b"\x00\x00" * 160)
        ws.send_text(json.dumps({"type": "input.text", "role": "user", "text": "Hello host", "respond": True, "max_new_tokens": 4}))

        seen = []
        while True:
            ev = json.loads(ws.receive_text())
            seen.append(ev["type"])
            if ev["type"] == "stats":
                break
        assert "reply.started" in seen
        assert "reply.done" in seen
        assert "stats" in seen
        ws.send_text(json.dumps({"type": "session.end"}))


def test_amphion_s2pro_stream_drains_before_reply_done() -> None:
    # Exercise the real chunk scheduler, crossfade, bridge and WebSocket with a
    # synthetic codec. Use 48 kHz here so every output sample can be accounted for.
    class SpeechRunner(S2ProModelRunner):
        sample_rate = 48000

        def __init__(self):
            self._state_lock = threading.Lock()
            self._active_count = 0
            self.boundaries = []

        def _submit_request(self, **kwargs):
            req = SimpleNamespace(**kwargs, done_event=threading.Event(), error=None)
            stream = _ActiveStream(req=req, slot=0, pos=0, rng=None)
            for i in range(25):
                stream.frames.append(torch.tensor([i]))
                self._maybe_emit_stream_chunk(stream, final=False)
                if stream.streamed_count == i + 1:
                    self.boundaries.append(i + 1)
            self._finish_stream(stream)
            self._complete_request(req, None)

        def _decode_codes_to_audio(self, codes):
            return np.repeat(codes[0].numpy().astype(np.float32) / 32, FRAME_LENGTH)

    speech = SpeechRunner()
    lease = SimpleNamespace(runner=speech, release=lambda: None)
    supervisor = SimpleNamespace(registered_models=lambda: ["s2-pro"], acquire_lease=lambda _: lease)
    runner = SimpleNamespace(
        talker=AmphionTalkerBridge(supervisor=supervisor),
        sampling_cfg=ThinkerSamplingConfig(),
        encode_fn=lambda _: [],
        generate_turn=lambda *args, **kwargs: {"text": "Hello", "tokens": 1},
    )
    events = []
    audio = bytearray()

    class Socket:
        async def accept(self):
            self.finished = asyncio.Event()

        async def receive(self):
            if not events:
                events.append("trigger")
                return {"text": '{"type":"turn.trigger"}'}
            await self.finished.wait()
            return {"type": "websocket.disconnect"}

        async def send_text(self, data):
            events.append(json.loads(data)["type"])
            if events[-1] in {"stats", "error"}:
                self.finished.set()

        async def send_bytes(self, data):
            events.append("pcm")
            audio.extend(data)

    async def run():
        await asyncio.wait_for(AmphionLiveRunner.handle_realtime_websocket(runner, Socket()), timeout=5)

    asyncio.run(run())
    assert speech.boundaries == [12, 24]
    assert events[-3:] == ["pcm", "reply.done", "stats"]
    expected = np.repeat(np.arange(25) * 1024, FRAME_LENGTH)
    np.testing.assert_array_equal(np.frombuffer(audio, dtype="<i2"), expected)

    cancel = threading.Event()
    stream = speech.synthesize_stream(text="Hello", cancel_event=cancel, stream_chunk_frames=12)
    next(stream)
    stream.close()
    assert cancel.is_set()


def test_amphion_prepares_during_speech_and_waits_for_handoff() -> None:
    voiced = np.full(1280, 4000, dtype="<i2").tobytes()
    quiet = bytes(len(voiced))
    events = []
    prompts = []
    cancellations = []
    prepared = [threading.Event(), threading.Event()]

    def generate(prompt, **kwargs):
        prompts.append(prompt)
        return {"text": f"turn {len(prompts)}", "tokens": 2}

    def synthesize(text, voice, *, cancel_event):
        cancellations.append(cancel_event)
        yield np.full(7680, 0.25, dtype=np.float32)
        prepared[len(cancellations) - 1].set()

    runner = SimpleNamespace(
        talker=SimpleNamespace(synthesize_stream_48k=synthesize),
        sampling_cfg=ThinkerSamplingConfig(),
        encode_fn=lambda _: [],
        generate_turn=generate,
    )

    async def run():
        inbound = asyncio.Queue()
        finished = asyncio.Event()

        async def send_text(data):
            event = json.loads(data)
            events.append(event.get("delta", event["type"]))
            if event["type"] == "stats":
                finished.set()

        async def send_bytes(data):
            events.append(len(data))

        ws = SimpleNamespace(
            accept=lambda: asyncio.sleep(0), receive=inbound.get, send_text=send_text, send_bytes=send_bytes,
        )
        task = asyncio.create_task(AmphionLiveRunner.handle_realtime_websocket(runner, ws))
        try:
            await inbound.put({"text": json.dumps({
                "type": "session.start", "decode": {"bias_window": [6, 36], "force_reply_after": 1.9},
            })})
            await inbound.put({"bytes": voiced * 4})
            assert await asyncio.to_thread(prepared[0].wait, 3)
            assert events == ["session.ready"]
            await inbound.put({"text": '{"type":"input.text","text":"new topic"}'})
            await inbound.put({"bytes": voiced + quiet * 5})
            assert await asyncio.to_thread(prepared[1].wait, 3)
            assert cancellations[0].is_set()
            assert prompts[1] == "new topic"
            assert events == ["session.ready"]
            # Resumed speech resets the gap without discarding the new synthesis.
            await inbound.put({"bytes": voiced + quiet * 5})
            await inbound.put({"text": '{"type":"ping"}'})
            await inbound.put({"bytes": quiet})
            await asyncio.wait_for(finished.wait(), 3)
            assert events == ["session.ready", "pong", "reply.started", "turn 2", 15360, "reply.done", "stats"]
        finally:
            await inbound.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, 3)

    asyncio.run(run())


def test_amphion_text_waits_for_first_audio_chunk_and_multi_turn_dialogue() -> None:
    """Verify `reply.started`/`reply.text` never rush ahead of S2-Pro's first audio chunk, and multi-turn
    ChatML dialogue preserves partner speech + own prior replies while stripping speaker prefixes/markup."""
    prompts: list[str] = []
    events: list[tuple[str, object]] = []
    allow_first_audio = threading.Event()
    talker_entered = threading.Event()
    warmed_refs: list[object] = []

    special_map = {"<|im_start|>": [1], "<|im_end|>": [2], "<think>": [3], "</think>": [4]}

    def encode_fn(s: str) -> list[int]:
        return special_map.get(s, [10, 11])

    def generate(prompt: str, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            return {"text": "<think>plan</think>**Alex**: Hey Maya! What makes sparse duplex fast?", "tokens": 12}
        return {"text": "[Alex]: Good point on active heads! How does voice cloning stay warm?", "tokens": 14}

    def synthesize(text: str, voice, *, cancel_event):
        talker_entered.set()
        assert allow_first_audio.wait(3.0)
        yield np.full(7680, 0.2, dtype=np.float32)

    s2_runner = SimpleNamespace(warm_references=lambda refs: warmed_refs.extend(refs))
    lease = SimpleNamespace(runner=s2_runner, release=lambda: None)
    supervisor = SimpleNamespace(registered_models=lambda: ["fishaudio/s2-pro"], acquire_lease=lambda _: lease)
    bridge = AmphionTalkerBridge(supervisor=supervisor)
    bridge.synthesize_stream_48k = synthesize  # type: ignore[method-assign]

    runner = SimpleNamespace(
        talker=bridge,
        sampling_cfg=ThinkerSamplingConfig(),
        encode_fn=encode_fn,
        generate_turn=generate,
    )

    async def run():
        import base64

        inbound: asyncio.Queue[dict] = asyncio.Queue()
        turn_done = asyncio.Event()

        async def send_text(data: str):
            ev = json.loads(data)
            events.append((ev["type"], ev.get("delta") or ev.get("text") or ev.get("engine") or ""))
            if ev["type"] == "stats":
                turn_done.set()

        async def send_bytes(data: bytes):
            events.append(("pcm", len(data)))

        ws = SimpleNamespace(
            accept=lambda: asyncio.sleep(0), receive=inbound.get, send_text=send_text, send_bytes=send_bytes,
        )
        task = asyncio.create_task(AmphionLiveRunner.handle_realtime_websocket(runner, ws))
        try:
            vs_b64 = base64.b64encode(np.full(3200, 1200, dtype="<i2").tobytes()).decode("ascii")
            await inbound.put({
                "text": json.dumps({
                    "type": "session.start",
                    "instructions": "You are Alex co-hosting with Maya.",
                    "voice_sample": vs_b64,
                })
            })
            await asyncio.sleep(0.05)
            assert events == [("session.ready", "h3_serve")]
            assert len(warmed_refs) == 1, "Reference VQ codes must be pre-warmed during session.start"

            await inbound.put({
                "text": json.dumps({
                    "type": "session.update",
                    "duplex_managed": True,
                    "speaker_name": "Alex",
                    "partner_name": "Maya",
                })
            })
            await asyncio.sleep(0.02)
            assert events[-1][0] == "session.updated"

            # Trigger Turn 1: while S2-Pro is still synthesizing the first chunk, NO reply.text may leak early!
            await inbound.put({
                "text": json.dumps({"type": "input.text", "text": "Open the show as Alex.", "respond": True})
            })
            assert await asyncio.to_thread(talker_entered.wait, 3.0)
            await asyncio.sleep(0.05)
            assert all(t not in {"reply.started", "reply.text"} for t, _ in events), (
                f"Text leaked before first audio chunk was ready: {events}"
            )

            allow_first_audio.set()
            await asyncio.wait_for(turn_done.wait(), 3.0)
            turn_done.clear()

            # Speaker prefix ("**Alex**:") and <think> block must be stripped cleanly.
            reply_texts = [val for t, val in events if t == "reply.text"]
            assert reply_texts == ["Hey Maya! What makes sparse duplex fast?"]

            # Relay Maya's response with prefetch=True, then release via turn.handoff!
            await inbound.put({
                "text": json.dumps({
                    "type": "input.text",
                    "text": "Maya: Only 25% of layers run full attention while GatedDeltaNet handles the rest.",
                    "respond": False,
                    "prefetch": True,
                })
            })
            await asyncio.sleep(0.08)
            # Prefetched turn must stay private until turn.handoff arrives.
            assert len([1 for t, _ in events if t == "reply.text"]) == 1
            await inbound.put({"text": json.dumps({"type": "turn.handoff"})})
            await asyncio.wait_for(turn_done.wait(), 3.0)

            # Turn 2 prompt MUST include Turn 1 user/assistant ChatML history AND Maya's actual spoken line!
            assert len(prompts) == 2
            p2 = prompts[1]
            assert "<|im_start|>assistant\n<think></think>Hey Maya! What makes sparse duplex fast?<|im_end|>" in p2
            assert "Maya: Only 25% of layers run full attention" in p2
            assert p2.endswith("<|im_start|>assistant\n<think></think>")
        finally:
            await inbound.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, 3.0)

    asyncio.run(run())


def test_nemotron_encoder_17bin_subsampling_and_rnnt_live_asr(tmp_path: Path) -> None:
    """Verify exact 17-bin `(2, 1, 2, 1)` causal subsampling, RNNT decoding across sleep/wake,
    and live binary-PCM microphone transcription inside `AmphionLiveRunner.handle_realtime_websocket`."""
    from h3_app.serve.models.amphion_encoder import NemotronStreamingEncoder

    enc_dir = tmp_path / "nemotron-3.5-asr"
    enc_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "<en-US>": 1, "Hello": 2, "Maya": 3, "<blank>": 4}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(enc_dir / "tokenizer.json"))

    d_model = 16
    c_sub = 4
    d_ff = 32
    pred_h = 8
    joint_h = 8
    prompt_h = 12
    num_prompts = 4
    vocab_out = 5
    blank_id = 4

    cfg = {
        "architectures": ["Nemotron3_5AsrForRNNT"],
        "blank_token_id": blank_id,
        "decoder_hidden_size": pred_h,
        "num_decoder_layers": 1,
        "num_prompts": num_prompts,
        "prompt_intermediate_size": prompt_h,
        "vocab_size": vocab_out,
        "default_prompt_id": 2,
        "encoder_config": {
            "hidden_size": d_model,
            "intermediate_size": d_ff,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "conv_kernel_size": 3,
            "subsampling_conv_channels": c_sub,
            "subsampling_factor": 8,
            "num_mel_bins": 128,
            "sliding_window": 9,
        },
    }
    (enc_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    torch.manual_seed(7)
    # 128 -> 65 -> 33 -> 17 bins with (2, 1, 2, 1) causal padding => c_sub * 17 linear features!
    sd: dict[str, torch.Tensor] = {
        "encoder.subsampling.conv_in.weight": torch.randn(c_sub, 1, 3, 3) * 0.05,
        "encoder.subsampling.conv_in.bias": torch.zeros(c_sub),
        "encoder.subsampling.layers.0.depthwise_conv.weight": torch.randn(c_sub, 1, 3, 3) * 0.05,
        "encoder.subsampling.layers.0.depthwise_conv.bias": torch.zeros(c_sub),
        "encoder.subsampling.layers.0.pointwise_conv.weight": torch.randn(c_sub, c_sub, 1, 1) * 0.05,
        "encoder.subsampling.layers.0.pointwise_conv.bias": torch.zeros(c_sub),
        "encoder.subsampling.layers.1.depthwise_conv.weight": torch.randn(c_sub, 1, 3, 3) * 0.05,
        "encoder.subsampling.layers.1.depthwise_conv.bias": torch.zeros(c_sub),
        "encoder.subsampling.layers.1.pointwise_conv.weight": torch.randn(c_sub, c_sub, 1, 1) * 0.05,
        "encoder.subsampling.layers.1.pointwise_conv.bias": torch.zeros(c_sub),
        "encoder.subsampling.linear.weight": torch.randn(d_model, c_sub * 17) * 0.05,
        "encoder.subsampling.linear.bias": torch.zeros(d_model),
        "encoder.layers.0.norm_feed_forward1.weight": torch.ones(d_model),
        "encoder.layers.0.norm_feed_forward1.bias": torch.zeros(d_model),
        "encoder.layers.0.feed_forward1.linear1.weight": torch.randn(d_ff, d_model) * 0.05,
        "encoder.layers.0.feed_forward1.linear2.weight": torch.randn(d_model, d_ff) * 0.05,
        "encoder.layers.0.norm_self_att.weight": torch.ones(d_model),
        "encoder.layers.0.norm_self_att.bias": torch.zeros(d_model),
        "encoder.layers.0.self_attn.q_proj.weight": torch.randn(d_model, d_model) * 0.05,
        "encoder.layers.0.self_attn.k_proj.weight": torch.randn(d_model, d_model) * 0.05,
        "encoder.layers.0.self_attn.v_proj.weight": torch.randn(d_model, d_model) * 0.05,
        "encoder.layers.0.self_attn.relative_k_proj.weight": torch.randn(d_model, d_model) * 0.05,
        "encoder.layers.0.self_attn.o_proj.weight": torch.randn(d_model, d_model) * 0.05,
        "encoder.layers.0.self_attn.bias_u": torch.zeros(2, d_model // 2),
        "encoder.layers.0.self_attn.bias_v": torch.zeros(2, d_model // 2),
        "encoder.layers.0.norm_conv.weight": torch.ones(d_model),
        "encoder.layers.0.norm_conv.bias": torch.zeros(d_model),
        "encoder.layers.0.conv.pointwise_conv1.weight": torch.randn(2 * d_model, d_model, 1) * 0.05,
        "encoder.layers.0.conv.depthwise_conv.weight": torch.randn(d_model, 1, 3) * 0.05,
        "encoder.layers.0.conv.norm.weight": torch.ones(d_model),
        "encoder.layers.0.conv.norm.bias": torch.zeros(d_model),
        "encoder.layers.0.conv.pointwise_conv2.weight": torch.randn(d_model, d_model, 1) * 0.05,
        "encoder.layers.0.norm_feed_forward2.weight": torch.ones(d_model),
        "encoder.layers.0.norm_feed_forward2.bias": torch.zeros(d_model),
        "encoder.layers.0.feed_forward2.linear1.weight": torch.randn(d_ff, d_model) * 0.05,
        "encoder.layers.0.feed_forward2.linear2.weight": torch.randn(d_model, d_ff) * 0.05,
        "encoder.layers.0.norm_out.weight": torch.ones(d_model),
        "encoder.layers.0.norm_out.bias": torch.zeros(d_model),
        # RNNT head weights crafted so blank state emits token 2 ("Hello"), then blank (4)!
        "prompt_projector.linear_1.weight": torch.zeros(prompt_h, d_model + num_prompts),
        "prompt_projector.linear_1.bias": torch.zeros(prompt_h),
        "prompt_projector.linear_2.weight": torch.zeros(d_model, prompt_h),
        "prompt_projector.linear_2.bias": torch.zeros(d_model),
        "encoder_projector.weight": torch.zeros(joint_h, d_model),
        "encoder_projector.bias": torch.zeros(joint_h),
        "decoder.embedding.weight": torch.ones(vocab_out, pred_h),
        "decoder.lstm.weight_ih_l0": torch.ones(4 * pred_h, pred_h),
        "decoder.lstm.bias_ih_l0": torch.zeros(4 * pred_h),
        "decoder.lstm.weight_hh_l0": torch.zeros(4 * pred_h, pred_h),
        "decoder.lstm.bias_hh_l0": torch.zeros(4 * pred_h),
        "decoder.decoder_projector.weight": torch.eye(joint_h, pred_h),
        "decoder.decoder_projector.bias": torch.zeros(joint_h),
        "joint.head.weight": torch.zeros(vocab_out, joint_h),
        "joint.head.bias": torch.tensor([0.0, 0.0, 1.0, 0.0, 0.5]),  # at g=0 -> tok 2 ("Hello") > blank (0.5)
    }
    # Once tok 2 is fed into LSTM (g > 0.5), push blank_id (4) above tok 2 so RNNT terminates cleanly.
    sd["joint.head.weight"][blank_id] = 4.0
    save_file(sd, str(enc_dir / "model.safetensors"))

    enc = NemotronStreamingEncoder.load(enc_dir, device="cpu", dtype=torch.float32)
    assert enc.has_rnnt
    pcm_wave = np.full(1280 * 2, 0.2, dtype=np.float32)
    tx1 = enc.transcribe_pcm_16k(pcm_wave)
    assert "Hello" in tx1
    enc.sleep()
    enc.wake_up()
    assert enc.transcribe_pcm_16k(pcm_wave) == tx1

    # Verify live microphone PCM transcription inside AmphionLiveRunner.handle_realtime_websocket
    seen_prompts: list[str] = []
    ws_events: list[dict] = []

    runner = SimpleNamespace(
        encoder=enc,
        talker=SimpleNamespace(synthesize_stream_48k=lambda *_a, **_kw: iter(())),
        sampling_cfg=ThinkerSamplingConfig(),
        encode_fn=lambda _: [],
        generate_turn=lambda prompt, **_kw: (seen_prompts.append(prompt) or {"text": "Hi speaker!", "tokens": 2}),
    )

    async def run_mic():
        inbound: asyncio.Queue[dict] = asyncio.Queue()
        done = asyncio.Event()

        async def send_text(data: str):
            ev = json.loads(data)
            ws_events.append(ev)
            if ev["type"] == "stats":
                done.set()

        ws = SimpleNamespace(
            accept=lambda: asyncio.sleep(0),
            receive=inbound.get,
            send_text=send_text,
            send_bytes=lambda _b: asyncio.sleep(0),
        )
        task = asyncio.create_task(AmphionLiveRunner.handle_realtime_websocket(runner, ws))
        try:
            await inbound.put({
                "text": json.dumps({"type": "session.start", "decode": {"min_user_speech_frames": 2, "bias_window": [2, 10]}})
            })
            voiced = np.full(1280, 5000, dtype="<i2").tobytes()
            quiet = bytes(len(voiced))
            await inbound.put({"bytes": voiced * 2 + quiet * 2})
            await asyncio.wait_for(done.wait(), 3.0)
            user_ev = next(e for e in ws_events if e["type"] == "user.text")
            assert "Hello" in user_ev["text"]
            assert seen_prompts and "Hello" in seen_prompts[0]
        finally:
            await inbound.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, 3.0)

    asyncio.run(run_mic())
