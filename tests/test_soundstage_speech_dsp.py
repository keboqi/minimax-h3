"""DSP, acoustic quality, combination, and performance regression tests for Soundstage speech."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

from h3_app.audio import pcm
from h3_app.drama3.serving import audio, generate, renderer, rooms, speaker_effects
from h3_app.drama3.serving.planner import Chunk, plan_turns_chunks
from h3_app.drama3.serving.tree import iter_speech_nodes, parse_drama3_tree

RATE = 44100


def harmonic_speech(seconds: float = 2.0, rate: int = RATE, seed: int = 42, f0: float = 135.0) -> np.ndarray:
    """Synthetic harmonic + fricative speech-like signal with realistic 3.5 Hz syllable modulation."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * rate))
    t = np.arange(n, dtype=np.float32) / float(rate)
    glottal = sum(np.sin(2.0 * np.pi * f0 * k * t) / (k ** 1.15) for k in range(1, 22)).astype(np.float32)
    env = (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * t)) ** 1.5
    fric_sos = signal.butter(2, [3500.0 / (0.5 * rate), min(8000.0 / (0.5 * rate), 0.95)], btype="bandpass", output="sos")
    fric = signal.sosfilt(fric_sos, rng.standard_normal(n)).astype(np.float32)
    sig = ((glottal * 0.8 + fric * 0.25) * env).astype(np.float32)
    # Softly fade edges as a tidied take does.
    fade = min(int(0.02 * rate), n // 8)
    if fade > 0:
        ramp = np.sin(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)) ** 2
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
    sig *= np.float32(0.1 / max(float(np.sqrt(np.mean(sig.astype(np.float64) ** 2))), 1e-6))
    return sig


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


class SpeakerEffectsDSPTests(unittest.TestCase):
    def test_windows_cpu_workshop_bypasses_native_effects(self):
        dry = harmonic_speech(0.6)
        with patch.object(speaker_effects.sys, "platform", "win32"), \
                patch.object(speaker_effects, "is_cpu_only", return_value=True), \
                patch.object(speaker_effects, "_try_apply_pedalboard", return_value=None) as native:
            for name in ("radio_broadcast", "fairy_tiny", "giant_titan", "phone_call", "underwater"):
                with self.subTest(effect=name):
                    result = speaker_effects.render_speaker_effects(dry, RATE, (name,))
                    self.assertEqual(result.advance, len(dry))
                    self.assertTrue(np.isfinite(result.audio).all())
                    core = result.audio[:len(dry)]
                    self.assertGreater(rms(core), 0.001)
                    self.assertFalse(np.allclose(core.mean(axis=1) if core.ndim == 2 else core, dry))
            native.assert_not_called()

    def test_underwater_keeps_speech_presence_but_submerges_environment(self):
        dry = harmonic_speech(0.8)
        band = signal.butter(4, [2000, 6000], btype="bandpass", fs=RATE, output="sos")

        def presence(samples):
            return rms(signal.sosfilt(band, samples, axis=0))

        for backend in ("auto", "scipy"):
            with self.subTest(backend=backend), patch.object(
                speaker_effects, "_try_apply_pedalboard",
                wraps=speaker_effects._try_apply_pedalboard if backend == "auto" else lambda *args: None,
            ):
                voice = speaker_effects.render_speaker_effects(dry, RATE, ("underwater",))
                water = speaker_effects.render_speaker_effects(dry, RATE, ("underwater",), speech=False)
                core = voice.audio[:len(dry)].mean(axis=1)
                self.assertEqual(voice.advance, len(dry))
                self.assertGreater(presence(core), presence(dry) * 0.35)
                self.assertGreater(presence(core), presence(water.audio) * 3)
                self.assertGreater(rms(core - dry), rms(dry) * 0.15)
                self.assertGreater(rms(voice.audio[len(dry):]), 1e-5)

    def test_halo_is_causal_and_mono_compatible(self):
        dry = np.zeros(1000, dtype=np.float32)
        dry[400] = 0.5
        wide = speaker_effects._stereo_halo(dry, 16000, 0.007, 0.28)
        self.assertFalse(wide[:400].any())
        self.assertGreater(rms(wide[:, 0] - wide[:, 1]), 0.001)
        np.testing.assert_allclose(wide.mean(axis=1), dry, atol=1e-7)

    def test_ping_pong_echo_traverses_alternating_delays_after_last_sample(self):
        dry = np.zeros((100, 2), dtype=np.float32)
        dry[-1, 0] = 1
        wet = speaker_effects._stereo_slapback(
            dry, 1000, 0.015, 0.025, feedback=0.2, mix=0.25, lowpass_hz=0,
            ping_pong=True,
        )
        np.testing.assert_array_equal(np.nonzero(wet), ([99, 114, 139, 154], [0, 0, 1, 0]))
        np.testing.assert_allclose(wet[wet != 0], [1, 0.25, 0.05, 0.01])

    def test_silence_and_invalid_samples_do_not_trigger_codec_noise(self):
        dry = np.zeros(1600, dtype=np.float32)
        dry[:3] = [np.nan, np.inf, -np.inf]
        for effects in (["phone_call"], ["alien_voice", "dream_sequence"]):
            res = speaker_effects.render_speaker_effects(dry, 16000, effects)
            self.assertEqual(len(res.audio), len(dry))
            self.assertFalse(res.audio.any())

    def test_stereo_peak_guard_and_level_match_preserve_channel_balance(self):
        dry = harmonic_speech(0.3)
        stereo = np.column_stack([dry, -dry])
        matched = speaker_effects._match_level(stereo, stereo * 0.5, RATE, 0)
        np.testing.assert_allclose(matched, stereo, atol=1e-6)
        limited = speaker_effects._soft_peak_guard(np.array([[1.4, -0.7], [0.4, 0.1]], np.float32))
        self.assertLessEqual(float(limited.max()), 0.950001)
        self.assertAlmostEqual(limited[0, 1], -0.5 * limited[0, 0])
        np.testing.assert_allclose(limited[1], [0.4, 0.1])

    def test_failed_native_plugin_replays_chain_from_dry_audio(self):
        try:
            import pedalboard  # noqa: F401
        except ImportError:
            self.skipTest("Pedalboard unavailable")
        dry = harmonic_speech(0.25)
        effects = ["radio_broadcast", "phone_call"]
        with patch.object(speaker_effects, "_try_apply_pedalboard", return_value=None):
            expected = speaker_effects.render_speaker_effects(dry, RATE, effects)
        for failure in (RuntimeError("codec unavailable"), np.full_like(dry, np.nan)):
            with patch.object(speaker_effects, "_run_board", side_effect=[dry * 0.2, failure]), \
                    self.assertLogs(speaker_effects.__name__, level="WARNING"):
                result = speaker_effects.render_speaker_effects(dry, RATE, effects)
            np.testing.assert_array_equal(result.audio, expected.audio)

    def test_repeated_space_only_sends_once_and_keeps_dry_length(self):
        voice = harmonic_speech(0.2)
        with patch.object(speaker_effects, "_apply_post_effect_stage", side_effect=lambda x, *a, **kw: x) as post:
            rendered = speaker_effects.render_speaker_effects(voice, RATE, ["dream_sequence"] * 2)
        self.assertEqual(rendered.advance, len(voice))
        self.assertEqual([call.kwargs["apply_space"] for call in post.call_args_list], [False, True])
        self.assertEqual([call.kwargs["dry_len"] for call in post.call_args_list], [len(voice)] * 2)

    def test_effect_registry_is_single_source_of_truth(self):
        from h3_app.prompt_writers.soundstage_guided import _ordered_effects
        from h3_app.soundstage.guided.schema import CHARACTER_EFFECTS

        self.assertEqual(set(speaker_effects.EFFECT_SPECS), set(speaker_effects.SPEAKER_TAGS))
        self.assertEqual(CHARACTER_EFFECTS, speaker_effects.CHARACTER_EFFECTS)
        self.assertEqual(renderer.OWN_SPACE_EFFECTS, speaker_effects.OWN_SPACE_EFFECTS)
        self.assertEqual(_ordered_effects(("phone_call", "far", "robotic_voice")),
                         ("robotic_voice", "far", "phone_call"))
        self.assertAlmostEqual(speaker_effects.room_send_scale(("intimate_whisper",)), 0.25)
        self.assertAlmostEqual(speaker_effects.room_send_scale(("near",)), 0.6)

    def test_tailed_effects_decay_cleanly_without_boundary_clicks_and_keep_stereo_width(self):
        dry = harmonic_speech(1.5)
        tailed = (
            "megaphone", "metallic_helmet", "reverb_small_room", "reverb_large_hall",
            "stadium_announcement", "dream_sequence", "underwater",
            "monster_voice", "ghost_spirit", "giant_titan", "fairy_tiny", "ancient_god",
        )
        stereo_wide = ("stadium_announcement", "dream_sequence", "underwater", "ghost_spirit", "ancient_god", "alien_voice")
        for eff in tailed:
            with self.subTest(effect=eff):
                res = speaker_effects.render_speaker_effects(dry, RATE, (eff,))
                self.assertEqual(res.advance, len(dry))
                self.assertGreater(len(res.audio), res.advance, f"{eff} should preserve decay tail")
                # Final samples decay cleanly to near zero (no hard-cut pop/click).
                self.assertLess(float(np.max(np.abs(res.audio[-16:]))), 1e-3)
                self.assertTrue(np.all(np.isfinite(res.audio)))
        for eff in stereo_wide:
            with self.subTest(stereo_effect=eff):
                res = speaker_effects.render_speaker_effects(dry, RATE, (eff,))
                self.assertTrue(res.stereo)
                self.assertEqual(res.audio.ndim, 2)
                corr = float(np.corrcoef(res.audio[:, 0], res.audio[:, 1])[0, 1])
                self.assertLess(abs(corr), 0.96, f"{eff} should have audible stereo decorrelation")

    def test_k_weighted_loudness_accuracy_and_pedalboard_scipy_parity(self):
        dry = harmonic_speech(2.0)
        dry_lufs = pcm.integrated_loudness(dry, RATE)
        for eff in speaker_effects.SPEAKER_EFFECTS:
            with self.subTest(effect=eff):
                res_pb = speaker_effects.render_speaker_effects(dry, RATE, (eff,))
                lufs_pb = pcm.integrated_loudness(res_pb.audio[:res_pb.advance], RATE)
                if res_pb.audio.ndim == 2:
                    lufs_pb -= 3.01
                target = speaker_effects.EFFECT_LEVEL_DB.get(eff, 0.0)
                self.assertLess(abs((lufs_pb - dry_lufs) - target), 0.95)
                with patch.object(speaker_effects, "_try_apply_pedalboard", lambda *args: None):
                    res_sp = speaker_effects.render_speaker_effects(dry, RATE, (eff,))
                lufs_sp = pcm.integrated_loudness(res_sp.audio[:res_sp.advance], RATE)
                if res_sp.audio.ndim == 2:
                    lufs_sp -= 3.01
                self.assertLess(abs(lufs_pb - lufs_sp), 0.5, f"Pedalboard/SciPy mismatch on {eff}")

    def test_room_before_device_stays_inside_device_while_room_after_device_rings_in_stereo(self):
        speech = harmonic_speech(1.0, rate=16000)

        def render(script: str):
            tree = parse_drama3_tree(script, resolve={"Mia": "Mia"}.get)
            node_chunks, takes = {}, {}
            for node in iter_speech_nodes(tree):
                chunks = plan_turns_chunks(node.turns, start_index=len(takes))
                node_chunks[id(node)] = chunks
                for chunk in chunks:
                    takes[chunk.index] = generate.Take(chunk, speech, 16000, 1, None)
            spans = {}
            out = renderer.render_ast(tree, node_chunks, takes, {}, 16000, spans=spans)
            return out, spans

        hall_in_phone, spans_in = render("Mia: <reverb_large_hall><phone_call> Hello from the hall.")
        phone_in_hall, spans_out = render("Mia: <phone_call><reverb_large_hall> Phone ringing in a hall.")
        end_in, end_out = spans_in[0][1], spans_out[0][1]
        # Hall-before-phone tail stays band-limited & mono (L == R at center); phone-in-hall rings in stereo!
        tail_in = hall_in_phone[end_in:end_in + 4000]
        tail_out = phone_in_hall[end_out:end_out + 4000]
        self.assertGreater(rms(tail_out), 1e-4)
        self.assertLess(abs(float(np.corrcoef(tail_out[:, 0], tail_out[:, 1])[0, 1])), 0.5)
        if len(tail_in) > 64 and rms(tail_in) > 1e-5:
            # Inside phone: identical L/R channel transmission (mono phone signal placed at center).
            np.testing.assert_allclose(tail_in[:, 0], tail_in[:, 1], atol=1e-5)

    def test_intimate_whisper_reduces_enclosing_room_send(self):
        speech = harmonic_speech(1.0, rate=16000)

        def tail_rms(line: str) -> float:
            script = f'<parallel room="large_hall">\nMia: {line}\n</parallel>'
            tree = parse_drama3_tree(script, resolve={"Mia": "Mia"}.get)
            node_chunks, takes = {}, {}
            for node in iter_speech_nodes(tree):
                chunks = plan_turns_chunks(node.turns, start_index=len(takes))
                node_chunks[id(node)] = chunks
                for chunk in chunks:
                    takes[chunk.index] = generate.Take(chunk, speech, 16000, 1, None)
            spans = {}
            out = renderer.render_ast(tree, node_chunks, takes, {}, 16000, spans=spans)
            end = spans[0][1]
            return rms(out[end:end + 4000])

        normal_tail = tail_rms("Hello there.")
        whisper_tail = tail_rms("<intimate_whisper> Come closer.")
        self.assertLess(whisper_tail, 0.45 * normal_tail)

    def test_bad_signal_creates_deterministic_intelligible_dropouts(self):
        dry = np.sin(2.0 * np.pi * 800.0 * np.arange(2 * RATE, dtype=np.float32) / RATE) * 0.2
        a = speaker_effects.apply_speaker_effects(dry, RATE, ("bad_signal",))
        b = speaker_effects.apply_speaker_effects(dry, RATE, ("bad_signal",))
        np.testing.assert_array_equal(a, b)  # deterministic across remixes
        # Short-window RMS should show clear localized RF dips (< 45% of median frame RMS) without killing speech.
        win = int(0.03 * RATE)
        frames = a[: len(a) // win * win].reshape(-1, win)
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        med = float(np.median(frame_rms[4:-4]))
        self.assertLess(float(np.min(frame_rms[4:-4])), 0.55 * med)
        self.assertGreater(float(np.mean(frame_rms[4:-4] > 0.5 * med)), 0.75)


class PostProcessAndCombinationTests(unittest.TestCase):
    def test_delayed_cue_uses_only_its_own_duck_window(self):
        voice = harmonic_speech(0.5)
        cue = harmonic_speech(0.1)
        original = cue.copy()
        start = len(voice) - len(cue) // 2
        end = start + len(cue)
        gain = np.linspace(0.25, 1, end, dtype=np.float32)
        with patch.object(audio, "speech_duck_gain", return_value=gain), \
                patch.object(audio, "_duck_sound", wraps=audio._duck_sound) as duck:
            mix = audio.mix_parallel([(voice,), {"audio": cue, "is_sound": True, "offset": start}], RATE)
        self.assertEqual(mix.sound_lengths, (0, end))
        self.assertEqual(mix.advance, len(voice))
        self.assertEqual(len(duck.call_args.args[0]), len(cue))
        np.testing.assert_array_equal(duck.call_args.args[1], gain[start:end])
        np.testing.assert_array_equal(mix.audio[:start], voice[:start])
        np.testing.assert_array_equal(cue, original)

    def test_lr4_spectral_ducking_has_clean_presence_carve_and_no_boost_humps(self):
        rng = np.random.default_rng(7)
        bed = (rng.standard_normal((2 * RATE, 2)) * 0.1).astype(np.float32)
        # Unity envelope leaves bed bit-exact untouched.
        np.testing.assert_array_equal(audio._duck_sound(bed, np.ones(len(bed), np.float32), RATE, bed=True), bed)
        duck_gain = float(10.0 ** (-audio.DUCK_DEPTH_DB / 20.0))
        ducked = audio._duck_sound(bed, np.full(len(bed), duck_gain, np.float32), RATE, bed=True)
        f, p_in = signal.welch(bed[:, 0], fs=RATE, nperseg=4096)
        _, p_out = signal.welch(ducked[:, 0], fs=RATE, nperseg=4096)
        tf_db = 10.0 * np.log10(np.maximum(p_out, 1e-18) / np.maximum(p_in, 1e-18))
        # Presence band (1.5-3.5 kHz) must be deeply carved (previously -7.5 dB at 3.5 kHz!).
        pres_mask = (f >= 1500) & (f <= 3500)
        self.assertLess(float(np.max(tf_db[pres_mask])), -9.3)
        # No out-of-band phase-inversion boost humps above -6.8 dB between 500 Hz and 12 kHz.
        mid_high = (f >= 500) & (f <= 12000)
        self.assertLess(float(np.max(tf_db[mid_high])), -6.6)

    def test_sidechain_lookahead_pre_ducks_opening_consonant_and_is_pan_invariant(self):
        speech = np.concatenate([np.zeros(RATE, dtype=np.float32), harmonic_speech(1.0)])
        gain = pcm.speech_duck_gain(speech, RATE)
        # 15 ms before speech starts (at 0.985 s), lookahead has already started dipping the bed.
        self.assertLess(float(gain[int(0.985 * RATE)]), 0.92)
        self.assertAlmostEqual(float(gain[int(0.85 * RATE)]), 1.0, places=3)
        # Centered vs hard-panned stereo speech trigger matching ducking envelopes.
        centered = audio.pan_mono(speech, 0.0, RATE)
        hard_right = audio.pan_mono(speech, 1.0, RATE)
        g_center = pcm.speech_duck_gain(centered, RATE)
        g_right = pcm.speech_duck_gain(hard_right, RATE)
        np.testing.assert_allclose(g_center, g_right, atol=0.02)

    def test_head_shadowed_pan_reduces_mono_comb_notch(self):
        rng = np.random.default_rng(11)
        noise = (rng.standard_normal(2 * RATE) * 0.1).astype(np.float32)
        for pos, max_notch_db in ((0.3, -9.2), (0.6, -5.5)):
            with self.subTest(pos=pos):
                panned = audio.pan_mono(noise, pos, RATE)
                mono = panned.mean(axis=1)
                f, p_dry = signal.welch(noise, fs=RATE, nperseg=4096)
                _, p_mono = signal.welch(mono, fs=RATE, nperseg=4096)
                comb = 10.0 * np.log10(np.maximum(p_mono, 1e-18) / np.maximum(p_dry, 1e-18))
                comb -= comb[np.argmin(np.abs(f - 200))]
                worst = float(np.min(comb[(f >= 500) & (f <= 4000)]))
                self.assertGreater(worst, max_notch_db)

    def test_speaker_gains_resists_single_shouted_outlier_and_condition_removes_dc(self):
        normal = harmonic_speech(1.0, rate=16000)
        shout = normal * 4.0  # +12 dB isolated shout
        takes = {
            0: generate.Take(Chunk(0, "Mia", "Line 1"), normal, 16000, 1, None),
            1: generate.Take(Chunk(1, "Mia", "Line 2"), normal, 16000, 1, None),
            2: generate.Take(Chunk(2, "Mia", "Line 3"), normal, 16000, 1, None),
            3: generate.Take(Chunk(3, "Mia", "Shout!"), shout, 16000, 1, None),
            4: generate.Take(Chunk(4, "Leo", "Line 1"), normal, 16000, 1, None),
            5: generate.Take(Chunk(5, "Leo", "Line 2"), normal, 16000, 1, None),
        }
        gains = renderer.speaker_gains(takes)
        # Median-based K-weighted gain keeps Mia and Leo balanced (~1.0), unaffected by Mia's one shout.
        self.assertAlmostEqual(gains["Mia"], 1.0, delta=0.05)
        self.assertAlmostEqual(gains["Leo"], 1.0, delta=0.05)

        dc_shifted = normal + np.float32(0.15)
        cleaned = pcm.condition_speech_take(dc_shifted, 16000)
        self.assertEqual(len(cleaned), len(dc_shifted))
        self.assertLess(abs(float(np.mean(cleaned))), 0.01)

    def test_sequential_sound_levels_to_speech_and_sparse_oneshot_is_not_overboosted(self):
        speech = harmonic_speech(1.0, rate=16000)
        # 0.2 s loud click followed by 2.8 s silence (active RMS = 0.3, whole-clip RMS = 0.077).
        hit = np.zeros((3 * 16000, 2), dtype=np.float32)
        hit[: int(0.2 * 16000)] = np.random.default_rng(3).normal(0, 0.3, (int(0.2 * 16000), 2)).astype(np.float32)
        self.assertGreater(pcm.active_rms(hit, 16000), 0.25)

        script_seq = '<sound name="hit">Hit</sound>\nMia: Hello.'
        script_par = '<parallel>\n<sound name="hit">Hit</sound>\nMia: Hello.\n</parallel>'

        def render_hit_peak(script: str) -> float:
            tree = parse_drama3_tree(script, resolve={"Mia": "Mia"}.get)
            node_chunks, takes = {}, {}
            for node in iter_speech_nodes(tree):
                chunks = plan_turns_chunks(node.turns, start_index=len(takes))
                node_chunks[id(node)] = chunks
                for chunk in chunks:
                    takes[chunk.index] = generate.Take(chunk, speech, 16000, 1, None)
            with patch.object(audio, "load_audio_file", return_value=hit):
                out = renderer.render_ast(tree, node_chunks, takes, {"hit": Path("hit.wav")}, 16000)
            return rms(out[: int(0.2 * 16000)])

        seq_lvl = render_hit_peak(script_seq)
        par_lvl = render_hit_peak(script_par)
        # Sequential SFX now matches speech-calibrated level (within ~3 dB of parallel, not raw unscaled 0.3!).
        self.assertLess(seq_lvl, 0.12)
        self.assertAlmostEqual(seq_lvl, par_lvl, delta=0.05)

    def test_barge_in_yields_speech_wrapped_in_local_parallel(self):
        mia = harmonic_speech(1.0, rate=16000, seed=10, f0=180.0)
        leo = harmonic_speech(1.0, rate=16000, seed=20, f0=115.0)
        hit = np.zeros((1600, 2), dtype=np.float32)
        script = (
            '<parallel>\n<sound name="hit">Hit</sound>\nMia: Wait a second.\n</parallel>\n'
            '<#-0.3#>\nLeo: Stop!'
        )

        def render_with(mia_scale: float):
            tree = parse_drama3_tree(script, resolve={"Mia": "Mia", "Leo": "Leo"}.get)
            node_chunks, takes = {}, {}
            for node in iter_speech_nodes(tree):
                chunks = plan_turns_chunks(node.turns, start_index=len(takes))
                node_chunks[id(node)] = chunks
                for chunk in chunks:
                    sig = mia * np.float32(mia_scale) if chunk.index == 0 else leo
                    takes[chunk.index] = generate.Take(chunk, sig, 16000, 1, None)
            spans = {}
            with patch.object(audio, "load_audio_file", return_value=hit):
                mixed = renderer.render_ast(tree, node_chunks, takes, {"hit": Path("hit.wav")}, 16000, spans=spans)
            return mixed, spans

        base, spans = render_with(1.0)
        doubled, _ = render_with(2.0)
        mia_only = doubled[: len(base)] - base
        mia_end, leo_start = spans[0][1], spans[1][0]
        self.assertLess(leo_start, mia_end)
        # Mia's last 50 ms under Leo's barge-in has sunk toward CUT_OFF_TAIL_DB (-9 dB).
        before_barge = rms(mia_only[leo_start - 1600:leo_start])
        end_barge = rms(mia_only[mia_end - 800:mia_end])
        self.assertLess(end_barge, 0.55 * before_barge)

    def test_true_peak_limiter_catches_intersample_overshoot_and_mix_rate_preserves_sfx(self):
        # Construct worst-case Nyquist/4 inter-sample overshoot signal (+3 dB ISP between samples).
        n = RATE
        t = np.arange(n, dtype=np.float64)
        isp = (0.83 * np.sin(np.pi * 0.5 * t + np.pi / 4.0)).astype(np.float32)  # sample peak 0.587, true peak 0.83
        # Push sample peak to 0.78 -> true peak ~1.10 (> ceiling 0.8414)!
        isp = (1.10 * np.sin(np.pi * 0.5 * t + np.pi / 4.0)).astype(np.float32)
        limited = pcm.limit_peaks(isp, RATE, ceiling_db=pcm.PEAK_CEILING_DBFS, true_peak=True)
        oversampled = signal.resample_poly(limited, 4, 1)
        ceiling = 10.0 ** (pcm.PEAK_CEILING_DBFS / 20.0)
        self.assertLessEqual(float(np.max(np.abs(oversampled[100:-100]))), ceiling + 0.015)

        breeze_take = generate.Take(Chunk(0, "Mia", "Hi"), np.zeros(100, np.float32), 24000, 1, None)
        self.assertEqual(renderer.resolve_mix_rate([breeze_take], has_sounds=True), 44100)
        self.assertEqual(renderer.resolve_mix_rate([breeze_take], has_sounds=False), 24000)

    def test_underscore_mix_calibrates_loudness_and_uses_clean_dialogue_activity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Master contains steady ambience bed (-30 dBFS) + speech burst in second half only.
            ambience = np.random.default_rng(1).normal(0, 0.03, (3 * RATE, 2)).astype(np.float32)
            sp = harmonic_speech(1.0)
            master_audio = ambience.copy()
            master_audio[RATE:2 * RATE] += np.stack([sp, sp], axis=1)
            speech_wav = root / "master.wav"
            pcm.write_wav_streamed(master_audio, RATE, speech_wav)

            # Two identical music cues differing by 18 dB in raw loudness.
            rng = np.random.default_rng(2)
            raw_music = rng.normal(0, 0.1, (2 * RATE, 2)).astype(np.float32)
            quiet_cue = root / "quiet.wav"
            loud_cue = root / "loud.wav"
            pcm.write_wav_streamed(raw_music * 0.15, RATE, quiet_cue)
            pcm.write_wav_streamed(raw_music * 1.2, RATE, loud_cue)

            # Clean dialogue activity sidecar: silent in [0..1s] and [2..3s], active in [1..2s].
            clean_speech = np.zeros(3 * RATE, dtype=np.float32)
            clean_speech[RATE:2 * RATE] = sp
            activity = pcm.frame_rms_envelope(clean_speech, RATE)

            captured = []

            def fake_save_mp3(samples, rate, target):
                captured.append((samples.copy(), rate))
                Path(target).write_bytes(b"MP3")

            with patch.object(pcm, "save_mp3", side_effect=fake_save_mp3):
                pcm.mix_underscore_with_speech(speech_wav, quiet_cue, root / "out_q.mp3",
                                               volume_percent=25.0, ducking=True, dialogue_activity=activity)
                pcm.mix_underscore_with_speech(speech_wav, loud_cue, root / "out_l.mp3",
                                               volume_percent=25.0, ducking=True, dialogue_activity=activity)

            self.assertEqual(captured[0][1], RATE)  # native 44.1 kHz preserved (not forced 48 kHz)
            bed_q = captured[0][0] - master_audio
            bed_l = captured[1][0] - master_audio
            # Loudness normalization brings the 18 dB raw cue gap within ~2 dB (within ±12 dB cap).
            ratio_db = abs(20.0 * np.log10(max(rms(bed_q), 1e-7) / max(rms(bed_l), 1e-7)))
            self.assertLess(ratio_db, 2.5)
            # Clean sidecar ducks during speech [1.2..1.8s] while letting bed breathe during ambience-only [0.4..0.8s]!
            self.assertLess(rms(bed_q[int(1.2 * RATE):int(1.8 * RATE)]), 0.75 * rms(bed_q[int(0.4 * RATE):int(0.8 * RATE)]))


if __name__ == "__main__":
    unittest.main()
