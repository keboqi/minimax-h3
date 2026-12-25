"""Tests for filling empty timeline gaps with original vocals (Dub step & CPU remix on Studio/Workshop)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np

from h3_app.audio import pcm as audio_pcm
from h3_app.dubbing import pipeline, session as sessions
from h3_app.dubbing.results import DUB_FAMILY, Player, load_player, player_folder, save_player
from h3_app.dubbing.text import empty_vocal_intervals
from h3_app.jobs import JOBS
from h3_app.provenance import read_snapshot, write_snapshot
from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
from h3_ui.dubbing.handlers import DubbingHandlers, DubbingServices
from h3_ui.dubbing.page import install_dubbing_page

API = "/dubbing/api"
RATE = pipeline.RATE


def _sine(freq: float, seconds: float, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(round(seconds * RATE)), dtype=np.float32) / RATE
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _decode_mp3(path: Path) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4")


def _rms(samples: np.ndarray, start: float, end: float) -> float:
    lo = int(round(start * RATE))
    hi = min(len(samples), int(round(end * RATE)))
    window = samples[lo:hi]
    return float(np.sqrt(np.mean(window ** 2))) if window.size else 0.0


class EmptyVocalIntervalsTests(unittest.TestCase):
    def test_excludes_original_spans_and_shifted_spoken_spans(self):
        lines = [
            {"start": 1.0, "end": 3.0, "speaker": "s1", "source": "Hi", "translation": "Hola", "dub": True},
            {"start": 5.0, "end": 6.0, "speaker": "s2", "source": "Oh", "translation": "Oh", "dub": False},
            {"start": 6.02, "end": 8.0, "speaker": "s1", "source": "Bye", "translation": "Adios", "dub": True},
        ]
        # Line 0 shifted slightly earlier & longer by Smart timing; Line 2 shorter than original.
        spoken = {0: (0.9, 3.2), 2: (6.02, 7.6)}
        gaps = empty_vocal_intervals(lines, spoken, 10.0, min_gap=0.04)
        self.assertEqual(gaps, [(0.0, 0.9), (3.2, 5.0), (8.0, 10.0)])

    def test_zero_duration_returns_empty(self):
        self.assertEqual(empty_vocal_intervals([], {}, 0.0), [])

    def test_defaults_and_gemini_prompt_rules(self):
        from h3_app.dubbing import gemini as dub_gemini

        self.assertTrue(pipeline.AnalyzeRequest("clip.mp4").drama3_tags)
        self.assertFalse(pipeline.DubRequest("a" * 32).fill_empty_with_original)

        plain_prompt = dub_gemini.transcribe_prompt(
            target_language="English", translate=True, ignore_non_speech=True, drama3_tags=False
        )
        self.assertIn("Omit standalone pure non-speech vocalizations", plain_prompt)
        self.assertIn("empty gaps between lines", plain_prompt)
        self.assertNotIn("drama3_text", plain_prompt)

        tagged_prompt = dub_gemini.transcribe_prompt(
            target_language="English", translate=True, ignore_non_speech=True, drama3_tags=True
        )
        self.assertIn("Omit standalone pure non-speech vocalizations", tagged_prompt)
        self.assertIn("Keep a continuous spoken turn as one segment", tagged_prompt)
        self.assertIn("Performance guidance:", tagged_prompt)
        self.assertIn("NEVER open a line with a [cue] or <tag>", tagged_prompt)
        self.assertIn("NEVER end a line with a delivery cue", tagged_prompt)
        self.assertIn("[chuckles]", tagged_prompt)
        self.assertIn("<whisper>", tagged_prompt)


class SpeechTrackGapFillTests(unittest.TestCase):
    def test_fill_empty_with_original_preserves_laugh_without_doubling_kept_or_leaking_voiced(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(outputs_dir=root / "outputs", output_dir=root / "outputs")
            with patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(root / "workspace")}):
                source = root / "src.wav"
                duration = 4.5
                vocals = np.zeros(int(round(duration * RATE)), dtype=np.float32)
                # 0.2..1.0: original speech for voiced line 0 (440 Hz)
                vocals[int(0.2 * RATE):int(1.0 * RATE)] = _sine(440.0, 0.8, 0.5)
                # 1.5..2.5: non-speech laugh in empty gap (880 Hz)
                vocals[int(1.5 * RATE):int(2.5 * RATE)] = _sine(880.0, 1.0, 0.5)
                # 3.0..4.0: original speech for unvoiced line 1 (330 Hz)
                vocals[int(3.0 * RATE):int(4.0 * RATE)] = _sine(330.0, 1.0, 0.5)

                audio_pcm.write_wav(vocals, RATE, source)
                session = sessions.create(runtime, source, video=False)
                vocals_path = session.root / "vocals.wav"
                audio_pcm.write_wav(vocals, RATE, vocals_path)
                session.set_file("vocals", vocals_path)
                session.data["duration"] = duration
                session.segments = [
                    {"start": 0.2, "end": 1.0, "speaker": "s1", "source": "Hello", "translation": "Hola", "dub": True},
                    {"start": 3.0, "end": 4.0, "speaker": "s2", "source": "Wait", "translation": "Wait", "dub": False},
                ]
                session.save()

                dub_take = _sine(220.0, 0.8, 0.2)
                planned = [pipeline._Line(0, session.segments[0], vocals_path, "Hello", take=dub_take)]

                req_off = pipeline.DubRequest(session.id, timing=pipeline.TIMING_MATCH, fill_empty_with_original=False)
                track_off, _, _ = pipeline._speech_track(session, planned, req_off, duration)
                self.assertLess(_rms(track_off, 1.6, 2.4), 1e-4)
                kept_rms_off = _rms(track_off, 3.1, 3.9)
                self.assertGreater(kept_rms_off, 0.25)

                req_on = pipeline.DubRequest(session.id, timing=pipeline.TIMING_MATCH, fill_empty_with_original=True)
                track_on, _, _ = pipeline._speech_track(session, planned, req_on, duration)
                # Laugh in gap is now present!
                self.assertGreater(_rms(track_on, 1.6, 2.4), 0.25)
                # Unvoiced line is NOT doubled!
                self.assertAlmostEqual(_rms(track_on, 3.1, 3.9), kept_rms_off, places=3)
                # Voiced line still has ONLY the dubbed take (amp 0.2 -> ~0.141 RMS, not 0.5 original).
                self.assertAlmostEqual(_rms(track_on, 0.3, 0.9), _rms(track_off, 0.3, 0.9), places=3)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
class RemixDubGapsTests(unittest.TestCase):
    def _build_completed_dub(self, root: Path, runtime, *, with_video: bool = True):
        duration = 4.5
        vocals = np.zeros(int(round(duration * RATE)), dtype=np.float32)
        vocals[int(0.2 * RATE):int(1.0 * RATE)] = _sine(440.0, 0.8, 0.5)
        vocals[int(1.5 * RATE):int(2.5 * RATE)] = _sine(880.0, 1.0, 0.5)  # laugh in gap
        vocals[int(3.0 * RATE):int(4.0 * RATE)] = _sine(330.0, 1.0, 0.5)  # unvoiced line
        backing = np.zeros(int(round(duration * RATE)), dtype=np.float32)

        src = root / ("clip.mp4" if with_video else "clip.wav")
        if with_video:
            raw_wav = root / "raw.wav"
            audio_pcm.write_wav(vocals, RATE, raw_wav)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=blue:s=96x64:r=24:d={duration}",
                 "-i", str(raw_wav), "-c:v", "libx264", "-c:a", "aac", str(src)],
                check=True,
            )
        else:
            audio_pcm.write_wav(vocals, RATE, src)

        session = sessions.create(runtime, src, video=with_video)
        vocals_path = session.root / "vocals.wav"
        backing_path = session.root / "backing.wav"
        audio_path = session.root / "audio.wav"
        audio_pcm.write_wav(vocals, RATE, vocals_path)
        audio_pcm.write_wav(backing, RATE, backing_path)
        audio_pcm.write_wav(vocals, RATE, audio_path)
        session.set_file("vocals", vocals_path)
        session.set_file("backing", backing_path)
        session.set_file("audio", audio_path)
        session.data["duration"] = duration
        session.data["target_language"] = "Spanish"
        session.data["source_language"] = "English"
        lines = [
            {"start": 0.2, "end": 1.0, "speaker": "s1", "source": "Hello", "translation": "Hola", "dub": True},
            {"start": 3.0, "end": 4.0, "speaker": "s2", "source": "Wait", "translation": "Wait", "dub": False},
        ]
        session.segments = lines
        session.save()

        out_dir = runtime.outputs_dir / "dubbing"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = "clip_spanish"
        dub_take = _sine(220.0, 0.8, 0.2)
        speech_track = np.zeros(int(round(duration * RATE)), dtype=np.float32)
        speech_track[int(0.2 * RATE):int(1.0 * RATE)] = dub_take
        speech_track[int(3.0 * RATE):int(4.0 * RATE)] = vocals[int(3.0 * RATE):int(4.0 * RATE)]

        speech_wav = root / "init_speech.wav"
        audio_pcm.write_wav(speech_track, RATE, speech_wav)
        audio_out = out_dir / f"{stem}.mp3"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(speech_wav), "-c:a", "libmp3lame", "-b:a", "192k", str(audio_out)], check=True)

        folder = player_folder(audio_out)
        folder.mkdir(parents=True, exist_ok=True)
        dub_mp3 = folder / "dub.mp3"
        music_mp3 = folder / "music.mp3"
        orig_mp3 = folder / "original.mp3"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(speech_wav), "-c:a", "libmp3lame", "-b:a", "128k", str(dub_mp3)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(backing_path), "-c:a", "libmp3lame", "-b:a", "128k", str(music_mp3)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(vocals_path), "-c:a", "libmp3lame", "-b:a", "128k", str(orig_mp3)], check=True)

        video_out = None
        lip_sync_out = None
        if with_video:
            srt = out_dir / f"{stem}.spanish.srt"
            srt.write_text("1\n00:00:00,200 --> 00:00:01,000\nHola\n", encoding="utf-8")
            video_out = out_dir / f"{stem}.mp4"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-i", str(speech_wav), "-i", str(audio_path), "-i", str(srt),
                 "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-map", "3:s:0",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text", str(video_out)],
                check=True,
            )
            lip_sync_out = out_dir / f"{stem}.lipsync.mp4"
            shutil.copy2(video_out, lip_sync_out)

        base_settings = {
            "separated": True, "speech_volume": 100.0, "background_volume": 100.0,
            "timing": pipeline.TIMING_MATCH, "preset": "Balance", "voice_mode": pipeline.VOICE_LINE,
            "word_timing": False, "fill_empty_with_original": False,
        }
        write_snapshot(audio_out, {"family": DUB_FAMILY, "settings": base_settings})
        if video_out is not None:
            write_snapshot(video_out, {"family": DUB_FAMILY, "settings": {**base_settings, "original_track": True}})
            write_snapshot(lip_sync_out, {"family": DUB_FAMILY, "settings": {**base_settings, "original_track": True}})

        player = Player(video_out, dub_mp3, orig_mp3, music_mp3, duration, [], "Spanish", "English",
                        word_timing=False, fill_empty_with_original=False)
        save_player(folder, player)
        np.savez_compressed(folder / "alignment.npz", **{"0": dub_take})
        (folder / "alignment.json").write_text(json.dumps({
            "lines": lines, "spoken": {"0": [0.2, 1.0]}, "files": dict(session.data["files"]), "language": "Spanish",
        }), encoding="utf-8")
        sessions.modify(session, lambda latest: latest.data.update(last_output=str(video_out or audio_out)))
        return session, audio_out, video_out, lip_sync_out, dub_mp3

    def test_cpu_remix_toggles_on_and_off_for_audio_video_and_lipsync(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = SimpleNamespace(outputs_dir=root / "outputs", output_dir=root / "outputs", generation_timeout=120)
            with patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(root / "workspace")}):
                session, audio_out, video_out, lip_sync_out, dub_mp3 = self._build_completed_dub(root, runtime, with_video=True)
                self.assertLess(_rms(_decode_mp3(dub_mp3), 1.6, 2.4), 0.01)

                # Toggle ON on CPU
                updates = list(pipeline.remix_dub_gaps(session.id, True, runtime=runtime))
                done = updates[-1]
                self.assertIsInstance(done, pipeline.Dub)
                self.assertTrue(done.player.fill_empty_with_original)
                self.assertTrue(load_player(video_out).fill_empty_with_original)
                self.assertTrue(read_snapshot(audio_out)["settings"]["fill_empty_with_original"])
                self.assertTrue(read_snapshot(video_out)["settings"]["fill_empty_with_original"])
                self.assertTrue(read_snapshot(lip_sync_out)["settings"]["fill_empty_with_original"])
                # Laugh in gap is now audible in dub.mp3 and clip.mp3!
                self.assertGreater(_rms(_decode_mp3(dub_mp3), 1.6, 2.4), 0.2)
                self.assertGreater(_rms(_decode_mp3(audio_out), 1.6, 2.4), 0.2)
                # Video still preserves video stream, both audio tracks, and subtitle track!
                probe = json.loads(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video_out)],
                ))
                types = [s["codec_type"] for s in probe["streams"]]
                self.assertEqual(types, ["video", "audio", "audio", "subtitle"])

                # Toggle OFF on CPU
                updates = list(pipeline.remix_dub_gaps(session.id, False, runtime=runtime))
                done = updates[-1]
                self.assertIsInstance(done, pipeline.Dub)
                self.assertFalse(done.player.fill_empty_with_original)
                self.assertFalse(load_player(video_out).fill_empty_with_original)
                self.assertFalse(read_snapshot(audio_out)["settings"]["fill_empty_with_original"])
                self.assertLess(_rms(_decode_mp3(dub_mp3), 1.6, 2.4), 0.01)

    def test_workshop_and_studio_page_api_toggle_gaps_without_gpu(self):
        for gpu in (False, True):
            with self.subTest(gpu=gpu), TemporaryDirectory() as tmp:
                root = Path(tmp)
                runtime = SimpleNamespace(outputs_dir=root / "outputs", output_dir=root / "outputs", generation_timeout=120)
                with patch.dict(os.environ, {"H3_WORKSPACE_DIR": str(root / "workspace")}):
                    store = WorkspaceStore(root / "store")
                    old_store = JOBS.store
                    JOBS.store = store
                    try:
                        session, audio_out, _video_out, _ls_out, dub_mp3 = self._build_completed_dub(
                            root, runtime, with_video=False,
                        )
                        handlers = DubbingHandlers(DubbingServices(
                            lambda: runtime, None, lambda _mode: [], gpu=gpu,
                        ))
                        app = FastAPI()
                        install_owner_cookie(app, store)
                        install_dubbing_page(app, handlers, gpu=gpu)
                        client = TestClient(app)

                        res = client.get(f"{API}/session", params={"id": session.id})
                        self.assertEqual(res.status_code, 200, res.text)
                        result = res.json()["session"]["result"]
                        self.assertTrue(result["can_fill_gaps"])
                        self.assertFalse(result["fill_empty_with_original"])

                        started = client.post(f"{API}/remix-gaps", json={
                            "session": session.id, "fill_empty_with_original": True,
                        })
                        self.assertEqual(started.status_code, 200, started.text)
                        for _ in range(200):
                            run = client.get(f"{API}/run", params={"session": session.id}).json()["runs"]["remix"]
                            if run and not run["active"]:
                                break
                            time.sleep(0.05)
                        self.assertIsNone(run["error"])
                        self.assertGreater(_rms(_decode_mp3(dub_mp3), 1.6, 2.4), 0.2)

                        after = client.get(f"{API}/session", params={"id": session.id}).json()["session"]["result"]
                        self.assertTrue(after["fill_empty_with_original"])
                        self.assertTrue(after["settings"]["fill_empty_with_original"])
                    finally:
                        JOBS.store = old_store


if __name__ == "__main__":
    unittest.main()
