"""Offline checks for Decision routing, concurrent dispatch and shared quota."""
from contextlib import ExitStack
import contextvars
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from h3_app.llm import decisions, gemma, gemini
from h3_app.soundstage.guided import fidelity


class ParallelDecisionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, H3_DECISION="1", GEMINI_API_KEY="paid-key",
                                      GEMINI_FREE_API_KEY="free-key"))
        stack.enter_context(patch.object(decisions, "session_key", return_value=""))
        self.settings = stack.enter_context(patch.object(decisions, "load_decision_settings"))
        self.settings.return_value = decisions.DecisionSettings(tier="paid")
        decisions.reset_budget()
        self.addCleanup(decisions.reset_budget)

    def test_source_and_effective_tier(self):
        self.assertEqual(decisions.key_or_none(), "paid-key")
        self.assertEqual(fidelity._decision_key(), "paid-key")
        with gemma.credentials("writer"):
            self.assertEqual(fidelity._decision_key(), "writer")
        self.assertEqual(decisions.decision_status()["key_source"], "env")
        self.assertEqual(decisions.processing_tier("free-key"), "free")
        del os.environ["GEMINI_API_KEY"]
        self.assertIsNone(decisions.key_or_none())
        self.assertFalse(decisions.decision_status()["key_ready"])
        with patch.object(decisions, "session_key", return_value="free-key"):
            self.assertEqual(decisions.decision_status()["effective_tier"], "free")
            self.assertEqual(decisions.key_or_none("explicit"), "explicit")
        self.settings.return_value = decisions.DecisionSettings(tier="free")
        self.assertEqual(decisions.key_or_none(), "free-key")

    def test_chunks_overlap_preserve_context_order_and_isolate_usage(self):
        owner = contextvars.ContextVar("owner")
        owner.set("example")
        for tier, workers in (("free", 2), ("paid", 8)):
            with self.subTest(tier=tier):
                self.settings.return_value = decisions.DecisionSettings(tier=tier)
                barrier = threading.Barrier(workers, timeout=5)
                questions = {f"bad key {i}": decisions.yes_no("Ok?") for i in range(workers)}

                def post(url, headers, json, timeout):
                    self.assertEqual(owner.get(), "example")
                    self.assertEqual(headers["x-goog-api-key"], tier + "-key")
                    barrier.wait()
                    reply = MagicMock(ok=True)
                    reply.json.return_value = {"answers": dict(json["questions"])}
                    return reply

                with patch.object(decisions.requests.Session, "post", side_effect=post):
                    answers = decisions.decide(questions, "input", key=decisions.key_or_none(), chunk=1)
                self.assertEqual(list(answers), list(questions))
                self.assertEqual(decisions.usage_stats()["requests"], workers)

    def test_quota_deadline_never_bypasses_window(self):
        budget = decisions._DecisionBudget()
        budget.reserve(50_000)
        with self.assertRaises(decisions.DecisionError):
            budget.reserve(50, deadline=time.monotonic() + 1)
        self.assertEqual(budget.stats()["requests"], 1)
        self.assertEqual(decisions._estimate_request_tokens({"input": decisions.text("x" * 1000)}), 250)

    def test_daily_quota_reset_is_independent_of_minute_and_session(self):
        budget = decisions._DecisionBudget()
        with (patch.dict(decisions.TIER_LIMITS, free=(200, 50_000, 1)),
              patch.object(decisions, "_quota_day", return_value="day one") as day):
            budget.rollback(budget.reserve(10))
            budget.reserve(30)
            budget.reset(counters_only=True)
            self.assertEqual(budget.stats()["requests"], 0)
            with self.assertRaisesRegex(decisions.DecisionError, "midnight"):
                budget.reserve(20)
            day.return_value = "day two"
            budget.reserve(20)
            self.assertEqual(budget.stats()["rpd_used"], 1)
            self.assertEqual(budget.stats()["tpm_used"], 50)

    def test_shared_input_is_billed_once_and_free_tracks_requests(self):
        questions = {str(i): decisions.yes_no("Blue?") for i in range(500)}
        for tier in ("free", "paid"):
            self.settings.return_value = decisions.DecisionSettings(tier=tier)
            http = MagicMock()
            http.post.return_value.json.return_value = {
                "answers": questions, "usage": {"total_input_tokens": 21_000},
            }
            decisions.decide(questions, "shared", key=decisions.key_or_none(), http=http)
            http.post.assert_called_once()
            stats = decisions.usage_stats()
            self.assertEqual(stats["rpd_used"], 1)
            self.assertEqual(stats["tpm_used"], 21_000)
            self.assertAlmostEqual(stats["estimated_cost_usd"], 0.0021 if tier == "paid" else 0)
            self.assertEqual((stats["rpm_limit"], stats["tpm_limit"], stats["rpd_limit"]),
                             (4500, 3_000_000, 150_000) if tier == "paid" else (200, 50_000, 10_000))

    def test_token_aware_packing_prioritizes_shared_inputs(self):
        items = [(str(i), decisions.yes_no("x" * 200)) for i in range(900)]
        free = list(decisions._pack_questions(items, 100, "free", 1000))
        paid = list(decisions._pack_questions(items, 100, "paid", 1000))
        self.assertEqual(len(free), 2)
        self.assertEqual(paid, [items])
        with self.assertRaises(decisions.DecisionError):
            list(decisions._pack_questions(items, 262_144, "paid", 1000))

    def test_parallel_sessions_are_exclusive_and_reused(self):
        barrier = threading.Barrier(2, timeout=5)
        seen = []

        def post(session, url, headers, json, timeout):
            seen.append(session)
            barrier.wait()
            reply = MagicMock(ok=True)
            reply.json.return_value = {"answers": json["questions"]}
            return reply

        with patch.object(decisions.requests.Session, "post", new=post):
            for _ in range(2):
                decisions.decide({"a": {}, "b": {}}, "shared", key="paid-key", chunk=1)
        self.assertIsNot(seen[0], seen[1])
        self.assertCountEqual(seen[:2], seen[2:])

    def test_parallel_refusal_splits_only_affected_chunk(self):
        questions = {name: decisions.yes_no("Ok?") for name in ("a", "bad", "c", "d")}

        def post(url, headers, json, timeout):
            batch = json["questions"]
            if "bad" in batch:
                raise decisions.DecisionError("blocked", 400)
            reply = MagicMock(ok=True)
            reply.json.return_value = {"answers": batch}
            return reply

        with patch.object(decisions.requests.Session, "post", side_effect=post):
            answers = decisions.decide(questions, "shared", key="paid-key", chunk=2)
        self.assertEqual(list(answers), ["a", "c", "d"])
        self.assertEqual(decisions.usage_stats()["requests"], 4)

    def test_concurrent_batches_reuse_upload(self):
        barrier = threading.Barrier(2, timeout=5)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.wav"
            path.write_bytes(b"abc")

            def prepare(_):
                barrier.wait()
                with ExitStack() as stack:
                    return decisions.prepare_input_blocks([path], key="paid-key", stack=stack)

            with (patch.object(decisions, "FILES_API_THRESHOLD_BYTES", 1),
                  patch.object(gemini.Session, "upload", return_value={}) as upload,
                  patch.object(gemini.Session, "wait_until_active",
                               return_value={"name": "files/ref", "uri": "https://example.org/ref"})):
                first, second = decisions.iter_batches(prepare, [1, 2])
                self.assertEqual(first, second)
                upload.assert_called_once()

    def test_media_batch_sizes_and_worker_limits(self):
        self.assertEqual(decisions.MEDIA_BATCH_SIZE, {"audio": 4, "image": 2, "video": 4})
        self.assertEqual(decisions.media_batch_size("audio"), 4)
        self.assertEqual(decisions.media_batch_size("image"), 2)
        self.assertEqual(decisions.media_batch_size("video"), 4)
        self.assertEqual(decisions.media_batch_size("unknown"), 1)

        self.settings.return_value = decisions.DecisionSettings(tier="free")
        self.assertEqual(decisions.media_workers("audio"), 4)
        self.assertEqual(decisions.media_workers("image"), 4)
        self.assertEqual(decisions.media_workers("video"), 2)
        self.assertEqual(decisions.media_workers("text"), 2)
        self.assertEqual(decisions.decision_status()["media_workers"], {"audio": 4, "image": 4, "video": 2})

        self.settings.return_value = decisions.DecisionSettings(tier="paid")
        self.assertEqual(decisions.media_workers("audio"), 8)
        self.assertEqual(decisions.media_workers("image"), 8)
        self.assertEqual(decisions.media_workers("video"), 4)
        self.assertEqual(decisions.media_workers("text"), 8)
        self.assertEqual(decisions.decision_status()["media_batch_size"], {"audio": 4, "image": 2, "video": 4})

    def test_free_media_batches_can_overlap_beyond_text_worker_cap(self):
        self.settings.return_value = decisions.DecisionSettings(tier="free")
        barrier = threading.Barrier(4, timeout=5)

        def post(url, headers, json, timeout):
            barrier.wait()
            reply = MagicMock(ok=True)
            reply.json.return_value = {"answers": dict(json["questions"])}
            return reply

        def call_one(idx):
            return decisions.decide({f"q{idx}": decisions.yes_no("Ok?")}, "clip", key="free-key")

        with patch.object(decisions.requests.Session, "post", side_effect=post):
            out = list(decisions.iter_batches(call_one, [0, 1, 2, 3], key="free-key", media_kind="audio"))
        self.assertEqual([list(item) for item in out], [["q0"], ["q1"], ["q2"], ["q3"]])

    def test_audit_sfx_clips_groups_by_audio_media_batch_size(self):
        from h3_app.audio import decision_qc

        seen_groups = []

        def fake_decide(questions, blocks, *, key, timeout=90):
            seen_groups.append(sorted(questions))
            return {
                k: ({"type": "score", "score": 3.0, "legend": {"0": "a", "1": "b", "2": "c", "3": "d"}}
                    if k.startswith("fit_") else {"type": "noul", "noul": 0.9})
                for k in questions
            }

        with TemporaryDirectory() as tmp:
            clips = []
            for i in range(6):
                p = Path(tmp) / f"c{i}.wav"
                p.write_bytes(b"RIFF0000WAVE")
                clips.append((f"cue_{i}", p, f"desc {i}"))
            with (
                patch.object(decision_qc, "write_compact_audio", side_effect=lambda src, dst, **kw: src),
                patch.object(decisions, "prepare_input_blocks", return_value=[decisions.text("stub")]),
                patch.object(decisions, "decide", side_effect=fake_decide),
            ):
                report = decision_qc.audit_sfx_clips(clips, key="free-key")

        self.assertIsNotNone(report)
        self.assertEqual(len(seen_groups), 2)
        self.assertEqual(len(seen_groups[0]), 8)  # 4 clips * 2 questions
        self.assertEqual(len(seen_groups[1]), 4)  # 2 clips * 2 questions
        self.assertEqual([item["key"] for item in report["items"]], [f"cue_{i}" for i in range(6)])
