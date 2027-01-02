"""Speech contract tests. Add Zyphra/ZONOS3-Small to PYTHONPATH for the upstream comparison."""

from types import SimpleNamespace
import threading

import pytest
import torch

from h3_app.serve.models.zonos3 import RegisteredVoice, Zonos3SmallRunner, Zonos3Tokenizer, _speech_text


@pytest.fixture
def runner():
    model = object.__new__(Zonos3SmallRunner)
    model.tokenizer = Zonos3Tokenizer(encode_bpe_fn=lambda s: [ord(c) + 6 for c in s])
    model.n_codebooks, model.audio_pad_id, model.eoa_id = 10, 4097, 4096
    model.dim, model.x_tts, model.max_streams = 4, 2, 4
    model.dtype, model.device = torch.float32, torch.device("cpu")
    model._sleeping = False
    model._gpu_lock = threading.RLock()
    model._voices_lock = threading.RLock()
    model._voices = {k: RegisteredVoice(k, torch.full((3, 4), float(i)), k, 3)
                     for i, k in enumerate(("alice", "bob"))}
    model.refcomp = SimpleNamespace(encode_segments=lambda segments: torch.cat([z[::x] for z, x in segments]))
    model._execute_job = lambda job: setattr(model, "submitted", job)
    return model


def test_zonos3_batched_sampling_preserves_independent_rng_history_and_caps(runner):
    runner.n_codebooks, runner.eoa_id, runner.audio_pad_id = 3, 8, 9

    def job(i):
        return SimpleNamespace(
            rng=torch.Generator().manual_seed(i), sampled_audio_rows=[[]] * i,
            recent_audio=torch.full((96, 6), i), recent_cursor=95 - i,
            repetition_penalty=2.4, temperature=0.75, top_k=4, top_p=0.9,
            audio_end_frame=None, max_steps=2,
        )

    group = [job(i) for i in range(4)]
    singles = [job(i) for i in range(4)]
    scores = torch.randn(4, 3, 10, generator=torch.Generator().manual_seed(42))
    for _ in range(3):
        expected = [runner._sample_audio_step(req, x) for req, x in zip(singles, scores)]
        assert runner._sample_audio_batch(group, scores) == expected
        for batched, single in zip(group, singles):
            assert batched.audio_end_frame == single.audio_end_frame
            assert batched.recent_cursor == single.recent_cursor
            assert torch.equal(batched.recent_audio, single.recent_audio)
            assert torch.equal(batched.rng.get_state(), single.rng.get_state())


def test_language_and_tag_preparation():
    pytest.importorskip("zyphra_textnorm")
    text = "[speaker:2] It costs $5.32. [pause:1.5] <laugh>"
    assert _speech_text(text, "English") == (
        "[speaker:2] It costs five dollars thirty two cents. [pause:1.5] [Laughter]"
    )
    assert _speech_text(text, "auto") == text.replace("<laugh>", "[Laughter]")


def test_default_pauses_history_and_voice_order(runner):
    body = {"input": "[speaker:2] Hi [backchannel:speaker:1]. [speaker:1] Bye.",
            "references": [{"voice": "alice"}, {"voice": "bob"}],
            "history": [{"speaker": 2, "text": "Earlier."}]}
    runner.synthesize_speech_http(body=body, references=[])
    job = runner.submitted
    tk = runner.tokenizer
    assert job.turns == [(1, "Hi [backchannel:speaker:2]."), (2, "Bye.")]
    assert runner.refcomp.encode_segments(job.program.ctx_segments)[:, 0].tolist() == [1, 1, 0, 0]
    ids = job.program.tokens[:, -1].tolist()
    assert ids[:3] == [tk.tok_system, tk.tok_tts, tk.tok_pauses]
    assert ids[ids.index(tk.tok_user):] == [
        tk.tok_user, tk.speaker_id(1), *tk.chat_text_ids("Earlier."),
        tk.tok_user, tk.speaker_id(1), *tk.chat_text_ids(job.turns[0][1]), tk.tok_assistant, tk.tok_audio,
    ]
    runner.synthesize_speech_http(body={**body, "pauses": False}, references=[])
    assert runner.submitted.turns == []
    assert tk.tok_pauses not in runner.submitted.program.tokens[:, -1]
    with pytest.raises(ValueError, match="speaker"):
        runner.synthesize_wav_samples(text="Oops [speaker:1] Hi", voices=[])


def test_official_guided_prompt_rows(runner):
    prompt = pytest.importorskip("zonos3.prompt")
    voices = list(runner._voices.values())
    refs = [prompt.Reference(v.latents, v.transcript) for v in voices]
    codes = torch.arange(30).view(3, 10)
    runner._history_encoder = SimpleNamespace(encode=lambda wave: codes)
    from unittest.mock import patch

    for text, pauses in [("Hello [laughs] there.", True), ("Hi [pause:0.5] again.", False),
                         ("[speaker:2] Hi [laughs]. [speaker:1] Bye.", True)]:
        with patch("h3_app.serve.models.zonos3.decode_audio_bytes_mono", return_value=torch.zeros(10).numpy()):
            runner.synthesize_wav_samples(
                text=text, voices=voices, instructions="Soft", pauses=pauses,
                history=[{"speaker": 2, "text": "Prior", "audio": "AA=="}],
                reference_cfg=2, instruction_cfg=2, tag_cfg=2,
            )
        main, twins = prompt.tts_guided(
            runner.tokenizer, text, refs, "Soft", pauses, [prompt.HistoryTurn("Prior", 2, codes)],
            scales=prompt.guidance_scales(2, 2, 2),
        )
        actual = [runner.submitted.program, *[p for _, p in runner.submitted.twin_programs]]
        for program, ops in zip(actual, [main.ops, *[t.ops for t in twins]], strict=True):
            assert torch.equal(program.tokens, prompt.build_rows(ops).tokens)


def test_q8_moe_matches_zyphra_reference(runner):
    reference = pytest.importorskip("zonos3.reference")

    rng = torch.Generator().manual_seed(517)
    def rand(*shape):
        return torch.randn(*shape, generator=rng).bfloat16()

    runner.dtype = torch.bfloat16
    runner.routed_dim, runner.moe_topk = 8, 2
    cfg = SimpleNamespace(norm_eps=1e-5, routed_dim=8, moe_router_topk=2)
    weights = {"ffn_in": rand(12, 16), "router_bias": rand(4).float(), "latent_up": rand(16, 8)}
    for name, rows, cols in [("w13", 32, 8), ("w2", 8, 16)]:
        weights[name + ".q"] = torch.randint(-127, 128, (4, rows, cols), generator=rng, dtype=torch.int8)
        weights[name + ".s"] = rand(4, rows).abs().float() / 128
    layer = SimpleNamespace(
        is_moe=True, experts_format="q8", moe_ffn_in=weights["ffn_in"], router_bias=weights["router_bias"],
        latent_up=weights["latent_up"], w13_q8=weights["w13.q"], w13_s8=weights["w13.s"],
        w2_q8=weights["w2.q"], w2_s8=weights["w2.s"],
    )
    x = rand(13, 16)
    rstd = torch.rsqrt(x.float().square().mean(-1) + cfg.norm_eps)
    assert torch.equal(runner._ffn_forward(layer, x, rstd), reference.moe_layer(x, weights, cfg))


@pytest.mark.parametrize("lookahead", [0, 3])
def test_local_codec_attention_matches_full_mask(lookahead):
    from h3_app.serve.codecs.zac1 import _local_attention

    q, k, v = torch.randn(3, 1, 2, 33, 8)
    pos = torch.arange(33)
    distance = pos[:, None] - pos[None, :]
    allowed = (distance >= -lookahead) & (distance < 11)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    torch.testing.assert_close(_local_attention(q, k, v, 11, lookahead, block_size=8), expected)


def test_wave_encoder_sinc_resampler_preserves_unity_gain_and_matches_zyphra():
    from h3_app.serve.codecs.zac1 import build_sinc_resample_kernel, polyphase_sinc_resample_1d

    kernel, orig, new, width = build_sinc_resample_kernel(
        44100, 44160, lowpass_filter_width=16, rolloff=0.99, device="cpu"
    )
    assert (orig, new, width) == (735, 736, 17)
    # Every polyphase branch must have ~unity DC gain (not 300x box-sum gain).
    dc_gains = kernel[:, 0, :].sum(dim=-1)
    torch.testing.assert_close(dc_gains, torch.ones_like(dc_gains), atol=5e-3, rtol=0.0)

    # A 440 Hz sine wave resampled 44100 -> 44160 must preserve amplitude (~1.0) in the interior.
    t = torch.arange(2940 * 4, dtype=torch.float32) / 44100.0
    sine = torch.sin(2.0 * torch.pi * 440.0 * t)
    resampled = polyphase_sinc_resample_1d(sine, kernel, orig=orig, new=new, width=width)
    interior = resampled[2944 : -2944]
    assert 0.98 < float(interior.abs().max()) < 1.02

    try:
        from zonos3.audio import apply_sinc_kernel, sinc_kernel
    except ImportError:
        return
    zk, zw = sinc_kernel(44100, 44160, lowpass_filter_width=16, rolloff=0.99)
    z_res = apply_sinc_kernel(sine[None], 44100, 44160, 60, zk, zw)[0]
    torch.testing.assert_close(kernel, zk, atol=1e-4, rtol=0.0)
    torch.testing.assert_close(resampled, z_res, atol=5e-4, rtol=0.0)


def test_zonos3_graph_buckets_cover_cfg_stream_counts():
    from h3_app.serve.models.zonos3 import _zonos3_graph_buckets

    assert _zonos3_graph_buckets(1) == (1,)
    assert _zonos3_graph_buckets(3) == (1, 2, 3)
    assert _zonos3_graph_buckets(4) == (1, 2, 3, 4)
    assert _zonos3_graph_buckets(8) == (1, 2, 3, 4, 8)
    assert _zonos3_graph_buckets(12) == (1, 2, 3, 4, 8, 12)


@pytest.mark.parametrize("gate_first", [False, True])
@pytest.mark.parametrize("scale_3d", [False, True])
def test_q8_moe_forward_shapes_and_reference_parity(gate_first: bool, scale_3d: bool):
    from h3_app.serve.kernels.moe import q8_moe_forward

    rng = torch.Generator().manual_seed(123)
    e_cnt, hidden, inter, top_k = 6, 64, 64, 2
    x = torch.randn((5, hidden), generator=rng, dtype=torch.bfloat16)
    logits = torch.randn((5, e_cnt), generator=rng, dtype=torch.float32)
    vals, ids = torch.topk(logits, k=top_k, dim=-1)
    weights = torch.softmax(vals, dim=-1)
    topk_ids = ids.to(torch.int32)

    w13_q = torch.randint(-127, 128, (e_cnt, 2 * inter, hidden), generator=rng, dtype=torch.int8)
    w13_s = torch.randn((e_cnt, 2 * inter), generator=rng).abs().float() / 128.0
    w2_q = torch.randint(-127, 128, (e_cnt, hidden, inter), generator=rng, dtype=torch.int8)
    w2_s = torch.randn((e_cnt, hidden), generator=rng).abs().float() / 128.0
    if scale_3d:
        w13_s = w13_s.unsqueeze(-1)
        w2_s = w2_s.unsqueeze(-1)

    expected = q8_moe_forward(x, topk_ids, weights, w13_q, w13_s, w2_q, w2_s, gate_first=gate_first)
    assert expected.shape == x.shape
    assert expected.dtype == x.dtype
    assert torch.isfinite(expected).all()

    if torch.cuda.is_available():
        actual = q8_moe_forward(
            x.cuda(), topk_ids.cuda(), weights.cuda(),
            w13_q.cuda(), w13_s.cuda(), w2_q.cuda(), w2_s.cuda(),
            gate_first=gate_first,
        ).cpu()
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


def test_asr_instructions_enforces_256_token_word_boundary_budget():
    from h3_app.serve.models.zonos3 import ZONOS3_ASR_INSTRUCTION_TOKENS, _build_asr_instructions

    # 1 token per character makes exact token-budget & word-boundary checks deterministic.
    tok = Zonos3Tokenizer(encode_bpe_fn=lambda s: [6 + (ord(c) % 100) for c in s])
    long_context = " ".join(f"word{i:03d}" for i in range(60))
    insts = _build_asr_instructions(
        tok,
        instructions="Keep names exact.",
        speaker_labels=True,
        context=long_context,
        pauses=False,
    )
    assert insts[0] == "Label each speaker turn as [speaker:k]."
    assert insts[1] == "Keep names exact."
    assert insts[2].startswith("Earlier in this recording: \u201c")
    # Must start on a clean word boundary (not mid-word) and stay within 256 tokens total.
    quoted = insts[2].split("\u201c", 1)[1].rstrip("\u201d")
    assert quoted.startswith("word")
    total_tokens = sum(len(tok.chat_text_ids(" " + part)) for part in insts)
    assert total_tokens <= ZONOS3_ASR_INSTRUCTION_TOKENS
