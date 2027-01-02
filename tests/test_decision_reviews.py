"""Gemini Decision checks: the client, source-change labels, dub translation checks, combine
suggestions, and prompt-fit reviews with library tags. No request leaves the machine."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import MagicMock, patch

from h3_app.dubbing import review_checks
from h3_app.errors import H3Error
from h3_app.llm import decisions

from tests.test_dub_page import API, PageTests


def response(status=200, payload=None):
    reply = MagicMock()
    reply.ok = status < 400
    reply.status_code = status
    reply.json.return_value = payload if payload is not None else {}
    reply.text = json.dumps(payload or {})
    return reply


class DecisionClientTests(unittest.TestCase):
    def test_questions_are_chunked_and_answers_merged(self):
        http = MagicMock()
        sent = []

        def post(url, headers, json, timeout):
            sent.append(json)
            return response(payload={"answers": {name: {"type": "noul", "noul": 0.9, "confidence": 0.9}
                                                 for name in json["questions"]}})

        http.post.side_effect = post
        questions = {f"q{i}": decisions.yes_no(f"Question {i}?") for i in range(5)}
        answers = decisions.decide(questions, "shared input", key="k", chunk=2, http=http)
        self.assertEqual(len(sent), 3)
        self.assertEqual(sent[0]["model"], decisions.MODEL)
        self.assertEqual(sent[0]["input"], "shared input")
        self.assertEqual(set(answers), set(questions))
        self.assertEqual(decisions.yes_probability(answers["q3"]), 0.9)

    def test_a_refused_chunk_is_split_and_the_blocked_question_skipped(self):
        http = MagicMock()

        def post(url, headers, json, timeout):
            if "bad" in json["questions"]:
                return response(400, {"error": {"code": "safety", "message": "blocked"}})
            return response(payload={"answers": {name: {"type": "noul", "noul": 0.2} for name in json["questions"]}})

        http.post.side_effect = post
        questions = {"a": decisions.yes_no("A?"), "bad": decisions.yes_no("B?"), "c": decisions.yes_no("C?")}
        self.assertEqual(set(decisions.decide(questions, "x", key="k", http=http)), {"a", "c"})
        # The blocked question first: the others are still answered.
        first = {"bad": decisions.yes_no("B?"), "a": decisions.yes_no("A?"), "c": decisions.yes_no("C?")}
        self.assertEqual(set(decisions.decide(first, "x", key="k", http=http)), {"a", "c"})

    def test_a_dropped_connection_is_retried(self):
        import requests

        http = MagicMock()
        http.post.side_effect = [requests.ConnectionError("reset"),
                                 response(payload={"answers": {"q": {"type": "noul", "noul": 0.7}}})]
        with patch.object(decisions.time, "sleep"):
            answers = decisions.decide({"q": decisions.yes_no("?")}, "x", key="k", http=http)
        self.assertEqual(decisions.yes_probability(answers["q"]), 0.7)

    def test_a_blocked_input_is_not_retried_for_every_question(self):
        http = MagicMock()
        http.post.return_value = response(400, {"error": {"code": "image_safety", "message": "blocked"}})
        with self.assertRaisesRegex(H3Error, "HTTP 400"):
            decisions.decide({f"q{i}": decisions.yes_no("?") for i in range(200)}, "x", key="k", http=http)
        self.assertLessEqual(http.post.call_count, 10)

    def test_a_bad_key_stops_at_once(self):
        http = MagicMock()
        http.post.return_value = response(403, {"error": {"message": "API key not valid"}})
        with self.assertRaisesRegex(H3Error, "HTTP 403"):
            decisions.decide({f"q{i}": decisions.yes_no("?") for i in range(8)}, "x", key="k", http=http)
        self.assertEqual(http.post.call_count, 1)

    def test_score_fraction_and_key_switch(self):
        answer = {"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}}
        self.assertEqual(decisions.score_fraction(answer), 0.75)
        self.assertIsNone(decisions.score_fraction({"type": "noul", "noul": 0.5}))
        with patch.dict(os.environ, {"H3_DECISION": "1", "GEMINI_API_KEY": "env"}):
            self.assertEqual(decisions.key_or_none(""), "env")
            self.assertEqual(decisions.key_or_none("typed"), "typed")
        with patch.dict(os.environ, {"H3_DECISION": "0", "GEMINI_API_KEY": "env"}):
            self.assertIsNone(decisions.key_or_none("typed"))


class SourceChangeLabelTests(unittest.TestCase):
    SOURCE = "She walked to the old mill and opened the heavy door."
    SCRIPT = "Speaker 1: She walked to the old mill and closed the heavy door."

    def test_meaning_changes_are_named_before_typo_fixes(self):
        from h3_app.soundstage.guided import fidelity

        changes = [("words", "opened", "closed", 0.05), ("words", "teh", "the", 0.97)]
        note = fidelity.source_change_note(changes)
        self.assertIn("1 may change the meaning (opened → closed)", note)
        self.assertIn("1 looks like typo fixes (teh → the)", note)
        self.assertIn("Review them", fidelity.source_change_note([("words", "a", "b")]))

    def test_labels_come_from_one_decision_request(self):
        from h3_app.soundstage.guided import fidelity

        with patch.object(fidelity, "_decision_key", return_value="k"), \
                patch.object(decisions, "decide", return_value={"change_0": {"type": "noul", "noul": 0.1}}) as asked:
            changes = fidelity.source_changes(self.SOURCE, self.SCRIPT, label=True)
        self.assertEqual(asked.call_count, 1)
        self.assertEqual(changes[0][0], "words")
        self.assertAlmostEqual(changes[0][3], 0.1)

    def test_strict_check_accepts_only_confident_repairs(self):
        from h3_app.soundstage.guided import fidelity

        source, script = "I will recieve it.", "Speaker 1: I will receeve it."
        for probability, accepted in ((0.95, True), (0.4, False)):
            with self.subTest(probability=probability), patch.object(fidelity, "_decision_key", return_value="k"), \
                    patch.object(decisions, "decide", return_value={"change_0": {"type": "noul", "noul": probability}}):
                if accepted:
                    self.assertTrue(fidelity.validate_source_fidelity(source, script))
                else:
                    with self.assertRaises(H3Error):
                        fidelity.validate_source_fidelity(source, script)


class CombineSuggestionTests(unittest.TestCase):
    def line(self, start, end, source, speaker="speaker1", **extra):
        return {"start": start, "end": end, "speaker": speaker, "source": source, "translation": "", **extra}

    def test_split_sentences_and_fragments_of_one_speaker(self):
        lines = [
            self.line(0.0, 1.8, "When we got to the station"),
            self.line(2.0, 3.6, "the train had already left."),
            self.line(5.0, 7.0, "That was a long day for everyone."),
            self.line(7.2, 7.8, "Yes."),
            self.line(8.0, 9.5, "Who are you?", speaker="speaker2"),
            self.line(9.6, 11.0, "Nobody you know.", speaker="speaker2"),
        ]
        self.assertEqual(review_checks.combine_suggestions(lines), [[0, 1], [2, 3]])

    def test_limits_keep_lines_apart(self):
        long = [self.line(i * 2.0, i * 2.0 + 1.9, "and then") for i in range(8)]
        groups = review_checks.combine_suggestions(long)
        self.assertTrue(all(long[g[-1]]["end"] - long[g[0]]["start"] <= review_checks.COMBINE_MAX_SECONDS
                            for g in groups))
        gap = [self.line(0, 1, "and then"), self.line(2.5, 3, "we left")]
        self.assertEqual(review_checks.combine_suggestions(gap), [])
        mixed = [self.line(0, 1, "and then"), self.line(1.1, 2, "we left", dub=False)]
        self.assertEqual(review_checks.combine_suggestions(mixed), [])


class DubReviewPageTests(PageTests):
    LINES = [
        {"start": 0.0, "end": 1.5, "speaker": "speaker1", "source": "Quand on est arrivés", "translation": "When we got there"},
        {"start": 1.6, "end": 3.0, "speaker": "speaker1", "source": "le train était parti.", "translation": "the train had left."},
        {"start": 5.0, "end": 7.0, "speaker": "speaker2", "source": "Il fait froid.", "translation": "It is hot."},
        {"start": 7.1, "end": 7.6, "speaker": "speaker2", "source": "Oui.", "translation": "Yes."},
    ]

    def test_detect_then_combine_several_groups(self):
        created = self.session([dict(line) for line in self.LINES], target_language="English")
        detected = self.client.post(f"{API}/combine-suggestions", json={"session": created.id, "context": False}).json()
        groups = detected["groups"]
        self.assertEqual(groups, [[0, 1], [2, 3]])
        self.assertFalse(detected["context"])
        merged = self.client.post(f"{API}/line/merge-groups", json={"session": created.id, "groups": groups}).json()
        lines = merged["session"]["board"]["lines"]
        self.assertEqual([line["translation"] for line in lines], ["When we got there the train had left.", "It is hot. Yes."])
        self.assertIn("Combined 4 lines into 2", merged["status"])
        refused = self.client.post(f"{API}/line/merge-groups", json={"session": created.id, "groups": [[0, 1]]}).json()
        self.assertIn("more than one speaker", refused["error"])

    def test_context_check_joins_lines_whatever_their_speaker_labels(self):
        lines = [dict(line) for line in self.LINES]
        lines[1]["speaker"] = "speaker2"  # the separation split one sentence between two voices
        created = self.session(lines, target_language="English")
        asked = {}

        def decide(questions, context, *, key, **kwargs):
            asked.update(questions)
            return {name: {"type": "noul", "noul": 0.9 if name == "join_0" else 0.2} for name in questions}

        with patch.object(decisions, "key_or_none", return_value="k"), patch.object(decisions, "decide", side_effect=decide):
            detected = self.client.post(f"{API}/combine-suggestions", json={"session": created.id}).json()
        self.assertEqual(set(asked), {"join_0", "join_2"})  # only pairs close in time are asked
        self.assertIn("line 1 (speaker1", asked["join_0"]["instructions"])
        self.assertEqual(detected["groups"], [[0, 1]])
        self.assertTrue(detected["context"])
        refused = self.client.post(f"{API}/line/merge-groups", json={"session": created.id, "groups": [[0, 1]]}).json()
        self.assertIn("more than one speaker", refused["error"])
        merged = self.client.post(f"{API}/line/merge-groups",
                                  json={"session": created.id, "groups": [[0, 1]], "relabel": True}).json()
        first = merged["session"]["board"]["lines"][0]
        self.assertEqual(first["translation"], "When we got there the train had left.")
        self.assertEqual(first["speakerId"], "speaker1")  # heard longest in the group

    def test_context_check_falls_back_to_rules_without_a_key(self):
        created = self.session([dict(line) for line in self.LINES], target_language="English")
        with patch.object(decisions, "key_or_none", return_value=None):
            detected = self.client.post(f"{API}/combine-suggestions", json={"session": created.id}).json()
        self.assertEqual(detected["groups"], [[0, 1], [2, 3]])
        self.assertFalse(detected["context"])
        self.assertIn("No Gemini key", detected["status"])

    def test_translation_check_flags_lines_until_edited(self):
        created = self.session([dict(line) for line in self.LINES], target_language="English")

        def decide(questions, context, *, key, **kwargs):
            return {name: {"type": "noul", "noul": 0.1 if name == "meaning_2" else 0.9} for name in questions}

        with patch.object(decisions, "key_or_none", return_value="k"), patch.object(decisions, "decide", side_effect=decide):
            checked = self.client.post(f"{API}/check-translations", json={"session": created.id}).json()
        self.assertIn("1 to review (line 3)", checked["status"])
        lines = checked["session"]["board"]["lines"]
        self.assertIn("translation", lines[2]["flags"])
        self.assertIn("meaning may differ", lines[2]["check"])
        self.assertEqual(lines[0]["check"], "")
        self.assertIn(2, checked["session"]["readiness"]["issues"])
        line = lines[2]
        saved = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": {"index": 2, "start": line["s"], "speaker": line["speakerId"], "source": line["source"]},
            "start": "0:05.000", "end": "0:07.000", "speaker": line["speakerId"], "original": line["source"],
            "translation": "It is cold.", "dub": True}).json()
        self.assertEqual(saved["session"]["board"]["lines"][2]["check"], "")

    def test_fixing_the_original_clears_a_translation_check(self):
        created = self.session([dict(line) for line in self.LINES], target_language="English")
        decide = lambda questions, context, *, key, **kwargs: {
            name: {"type": "noul", "noul": 0.1 if name == "meaning_2" else 0.9} for name in questions}
        with patch.object(decisions, "key_or_none", return_value="k"), patch.object(decisions, "decide", side_effect=decide):
            line = self.client.post(f"{API}/check-translations", json={"session": created.id}).json()["session"]["board"]["lines"][2]
        saved = self.client.patch(f"{API}/line", json={
            "session": created.id, "key": {"index": 2, "start": line["s"], "speaker": line["speakerId"], "source": line["source"]},
            "start": "0:05.000", "end": "0:07.000", "speaker": line["speakerId"], "original": "Il fait chaud.",
            "translation": line["translation"], "dub": True}).json()
        self.assertEqual(saved["session"]["board"]["lines"][2]["check"], "")

    def test_translation_check_needs_a_key(self):
        created = self.session([dict(line) for line in self.LINES], target_language="English")
        with patch.object(decisions, "key_or_none", return_value=None):
            refused = self.client.post(f"{API}/check-translations", json={"session": created.id}).json()
        self.assertIn("GEMINI_API_KEY", refused["error"])

    def test_check_drama3_cues_route_flags_bad_markup_via_decision(self):
        lines = [dict(line) for line in self.LINES]
        lines[0]["drama3_text"] = "When [laughing wildly] we got there"
        created = self.session(lines, target_language="English")
        with patch.object(decisions, "key_or_none", return_value="k"),                 patch.object(decisions, "decide", return_value={"cue_ok_0": {"type": "noul", "noul": 0.2}}):
            res = self.client.post(f"{API}/check-drama3-cues", json={"session": created.id}).json()
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["issues"][0]["index"], 0)


class MediaReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "result.png"
        self.image.write_bytes(b"\x89PNG fake")

    def answers(self, questions, blocks, *, key, **kwargs):
        found = {"fit": {"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}}}
        for name, question in questions.items():
            if question["type"] == "choice":
                first = next(iter(question["criteria"]))
                found[name] = {"type": "choice", "choice": "none" if name == "tag_mood" else first,
                               "probabilities": {first: 0.8, "none": 0.9}}
            elif question["type"] == "noul":
                found[name] = {"type": "noul", "noul": 0.9 if name == "tag_animals" else 0.1}
        return found

    def test_one_request_scores_and_tags(self):
        from h3_app import media_review

        with patch.object(decisions, "decide", side_effect=self.answers) as asked:
            payload = media_review.review(self.image, "A close-up of a cat", key="k")
        self.assertEqual(asked.call_count, 1)
        questions, blocks = asked.call_args.args
        self.assertIn("fit", questions)
        self.assertEqual(blocks[1]["type"], "image")
        self.assertEqual((payload["fit"], payload["label"]), (75, "Good fit"))
        self.assertIn("close-up", payload["tags"])
        self.assertIn("animals", payload["tags"])
        self.assertNotIn("text", payload["tags"])
        self.assertNotIn("none", payload["tags"])

    def test_schedule_runs_in_the_background_and_tags_the_library(self):
        from h3_app import media_review

        store = MagicMock()
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", side_effect=self.answers), \
                patch("h3_app.media_catalog.get_media_catalog", return_value=MagicMock(store=store)):
            self.assertTrue(media_review.schedule(self.image, "A cat"))
            for _ in range(100):
                if (media_review.read(self.image) or {}).get("status") == media_review.DONE:
                    break
                time.sleep(0.02)
        shown = media_review.public(self.image)
        self.assertEqual(shown["status"], "done")
        self.assertEqual(shown["fit"], 75)
        store.add_tags.assert_called_once()

    def test_nothing_starts_when_off_or_without_a_key(self):
        from h3_app import media_review

        self.assertFalse(media_review.schedule(self.image, "A cat", enabled=False))
        with patch.object(decisions, "key_or_none", return_value=None):
            self.assertFalse(media_review.schedule(self.image, "A cat"))
        self.assertFalse(media_review.schedule(self.image, "   "))
        self.assertIsNone(media_review.public(self.image))

    def test_a_lost_pending_review_reads_as_failed(self):
        from h3_app import media_review

        media_review._write(self.image, {"status": "pending", "started": time.time() - 3600})
        self.assertEqual(media_review.public(self.image)["status"], "failed")

    def test_library_tags_merge_with_the_viewers_own(self):
        from h3_app.workspace_store import WorkspaceStore

        store = WorkspaceStore(self.root / "store")
        asset_id = store.index_asset(self.image, "Image", {"_media": {}})
        store.annotate(asset_id, tags=["mine"], favorite=True)
        self.assertTrue(store.add_tags(self.image, ["night", "mine"]))
        found = store.search_assets(query="night")
        self.assertEqual(found[0]["tags"], ["mine", "night"])
        self.assertEqual(found[0]["favorite"], 1)
        self.assertFalse(store.add_tags(self.root / "other.png", ["x"]))


class DecisionClientExtendedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        from h3_app.jobs import JOBS
        from h3_app.workspace_store import WorkspaceStore

        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        JOBS.store = WorkspaceStore(self.root / "store")
        decisions.reset_budget()
        self.addCleanup(decisions.reset_budget)

    def test_persistent_settings_and_env_kill_switch(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("H3_DECISION", None)
            os.environ.pop("GEMINI_API_KEY", None)
            saved = decisions.save_decision_settings(
                decisions.DecisionSettings(enabled=False, tier=decisions.TIER_PAID)
            )
            self.assertFalse(saved.enabled)
            self.assertEqual(saved.tier, decisions.TIER_PAID)
            loaded = decisions.load_decision_settings()
            self.assertFalse(loaded.enabled)
            self.assertEqual(loaded.tier, decisions.TIER_PAID)
            self.assertFalse(decisions.enabled())
            decisions.save_decision_settings(
                decisions.DecisionSettings(enabled=True, tier=decisions.TIER_FREE)
            )
            self.assertTrue(decisions.enabled())
        with patch.dict(os.environ, {"H3_DECISION": "0"}):
            self.assertFalse(decisions.enabled())
            self.assertIsNone(decisions.key_or_none("secret-key"))

    def test_retry_after_on_429_immediate_401_and_key_redaction(self):
        secret = "AIzaTestSecretKey12345"
        http = MagicMock()
        r429 = response(429, {"error": {"message": f"rate limited {secret}"}})
        r429.headers = {"Retry-After": "0"}
        r200 = response(200, {"answers": {"q": {"type": "noul", "noul": 0.8, "confidence": 0.9}},
                              "usage": {"total_input_tokens": 120}})
        r200.headers = {}
        http.post.side_effect = [r429, r200]
        with patch.object(decisions.time, "sleep") as sleep_mock:
            out = decisions.decide({"q": decisions.yes_no("Ok?")}, "prompt", key=secret, http=http)
        self.assertEqual(decisions.yes_probability(out["q"]), 0.8)
        sleep_mock.assert_called()
        stats = decisions.usage_stats()
        self.assertGreaterEqual(stats["requests"], 1)
        self.assertGreaterEqual(stats["input_tokens"], 120)

        sent_keys: list[str] = []
        http_san = MagicMock()

        def echo_post(url, headers, json, timeout):
            sent_keys.extend(json["questions"].keys())
            return response(200, {"answers": {k: {"type": "noul", "noul": 0.65} for k in json["questions"]}})

        http_san.post.side_effect = echo_post
        san_out = decisions.decide({"bad key! (1)": decisions.yes_no("Ok?")}, "prompt", key=secret, http=http_san)
        self.assertRegex(sent_keys[0], decisions._VALID_KEY_RE)
        self.assertIn("bad key! (1)", san_out)

        http_401 = MagicMock()
        r401 = response(401, {"error": {"message": f"Invalid key {secret}"}})
        r401.headers = {}
        http_401.post.return_value = r401
        with self.assertRaises(decisions.DecisionError) as ctx:
            decisions.decide({"q": decisions.yes_no("Ok?")}, "prompt", key=secret, http=http_401)
        self.assertEqual(http_401.post.call_count, 1)
        self.assertEqual(ctx.exception.status, 401)
        self.assertNotIn(secret, str(ctx.exception))
        self.assertNotIn(secret, decisions.usage_stats()["last_error"])

        r_zero = response(429, {})
        r_zero.headers = {"Retry-After": 0}
        self.assertEqual(decisions._retry_after_seconds(r_zero), 0.0)
        r_huge = response(429, {})
        r_huge.headers = {"Retry-After": "86400"}
        self.assertEqual(decisions._retry_after_seconds(r_huge), decisions.MAX_RETRY_AFTER_SECONDS)
        r_date = response(429, {})
        r_date.headers = {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}
        self.assertEqual(decisions._retry_after_seconds(r_date), 0.0)

    def test_math_helpers_and_normalize_input(self):
        norm = decisions._normalize_input([
            decisions.text("First line"),
            decisions.text("Second line"),
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc"}},
            decisions.text("Third line"),
        ])
        self.assertEqual(len(norm), 3)
        self.assertEqual(norm[0]["text"], "First line\n\nSecond line")

        score_ans = {
            "type": "score",
            "score": 2.4,
            "probabilities": {"0": 0.0, "1": 0.1, "2": 0.45, "3": 0.4, "4": 0.05},
        }
        dist = decisions.score_distribution(score_ans)
        self.assertIsNotNone(dist)
        self.assertAlmostEqual(dist["adjacent_mass"], 0.85, places=4)
        self.assertAlmostEqual(decisions.score_tail_probability(score_ans, 2), 0.9, places=4)

        choice_ans = {
            "type": "choice",
            "choice": "a",
            "confidence": 0.82,
            "probabilities": {"a": 0.72, "b": 0.25, "tie": 0.03},
        }
        picked, prob, margin, conf = decisions.choice_result(choice_ans)
        self.assertEqual(picked, "a")
        self.assertAlmostEqual(prob, 0.72)
        self.assertAlmostEqual(margin, 0.47)
        self.assertAlmostEqual(conf, 0.82)

        self.assertIsNone(decisions.yes_probability({"type": "noul", "noul": float("nan")}))
        self.assertIsNone(decisions.score_fraction({"type": "score", "score": float("nan"), "probabilities": {"0": 0.5, "1": 0.5}}))
        _p, _tp, _m, c_nan = decisions.choice_result({
            "type": "choice", "choice": "a", "confidence": float("nan"), "probabilities": {"a": 0.7, "b": 0.3},
        })
        self.assertAlmostEqual(c_nan, 0.7)

    def test_prepare_input_blocks_upgrades_large_media_to_files_api(self):
        from contextlib import ExitStack

        big = self.root / "large.mp4"
        big.write_bytes(b"\x00" * 32)
        spec = decisions.media_spec(big, resolution="low")
        mock_session = MagicMock()
        mock_session.__enter__.return_value = mock_session
        mock_session.upload.return_value = {"uri": "https://files/x", "mimeType": "video/mp4"}
        mock_session.wait_until_active.side_effect = lambda info: info
        with patch.object(decisions, "FILES_API_THRESHOLD_BYTES", 8), \
                patch("h3_app.llm.gemini.Session", return_value=mock_session):
            with ExitStack() as stack:
                blocks = decisions.prepare_input_blocks(
                    [decisions.text("Check"), spec],
                    key="k",
                    stack=stack,
                    default_resolution="low",
                )
        self.assertEqual(blocks[0], {"type": "text", "text": "Check"})
        self.assertEqual(blocks[1]["type"], "video")
        self.assertEqual(blocks[1]["uri"], "https://files/x")
        self.assertEqual(blocks[1]["mime_type"], "video/mp4")
        mock_session.__exit__.assert_called_once()

    def test_retries_count_requests_and_settle_only_successful_tokens(self):
        decisions.reset_budget()
        http = MagicMock()
        r503_a = response(503, {"error": {"message": "busy 1"}})
        r503_a.headers = {}
        r503_b = response(503, {"error": {"message": "busy 2"}})
        r503_b.headers = {}
        r200 = response(200, {
            "answers": {"q": {"type": "noul", "noul": 0.9}},
            "usage": {"total_input_tokens": 345},
        })
        r200.headers = {}
        http.post.side_effect = [r503_a, r503_b, r200]
        with patch.object(decisions.time, "sleep"):
            out = decisions.decide({"q": decisions.yes_no("Ok?")}, "shared text", key="k", http=http)
        self.assertEqual(decisions.yes_probability(out["q"]), 0.9)
        stats = decisions.usage_stats()
        self.assertEqual(stats["requests"], 3)
        self.assertEqual(stats["rpm_used"], 3)
        self.assertEqual(stats["rpd_used"], 3)
        self.assertEqual(stats["input_tokens"], 345)
        self.assertEqual(stats["tpm_used"], 345)

    def test_duration_and_resolution_aware_token_estimates_and_helpers(self):
        from contextlib import ExitStack

        vid = self.root / "clip.mp4"
        vid.write_bytes(b"\x00" * 4096)
        with ExitStack() as stack:
            low_blocks = decisions.prepare_input_blocks(
                [decisions.media_spec(vid, resolution="low", duration_s=10.0)],
                key="k",
                stack=stack,
            )
            med_blocks = decisions.prepare_input_blocks(
                [decisions.media_spec(vid, resolution="medium", duration_s=30.0)],
                key="k",
                stack=stack,
            )
        low_est = decisions._estimate_request_tokens({"input": low_blocks, "questions": {"q": decisions.yes_no("?")}})
        med_est = decisions._estimate_request_tokens({"input": med_blocks, "questions": {"q": decisions.yes_no("?")}})
        self.assertGreater(med_est, low_est * 4)
        self.assertEqual(
            decisions.score_pct({"type": "score", "score": 3.0, "legend": {str(i): "" for i in range(5)}}),
            75,
        )
        with patch.dict(os.environ, {"H3_DECISION": "0"}):
            with self.assertRaisesRegex(H3Error, "H3_DECISION=0"):
                decisions.resolve_decision_key("k", required=True, action="Custom check")

    def test_settings_cache_avoids_repeated_store_reads_and_invalidates_on_save(self):
        from h3_app.jobs import JOBS

        decisions.reset_budget()
        decisions.save_decision_settings(decisions.DecisionSettings(enabled=True, tier=decisions.TIER_PAID))
        with patch.object(JOBS.store, "get_setting", wraps=JOBS.store.get_setting) as spy:
            for _ in range(10):
                cfg = decisions.load_decision_settings()
                self.assertEqual(cfg.tier, decisions.TIER_PAID)
            self.assertEqual(spy.call_count, 0)
            decisions._invalidate_settings_cache()
            self.assertEqual(decisions.load_decision_settings().tier, decisions.TIER_PAID)
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(decisions.load_decision_settings().tier, decisions.TIER_PAID)
            self.assertEqual(spy.call_count, 1)

    def test_files_api_short_ttl_cache_reuses_unchanged_uploads_and_multi_chunk_threshold(self):
        from contextlib import ExitStack
        from h3_app.llm import gemini

        decisions.reset_budget()
        big = self.root / "cached_ref.mp4"
        big.write_bytes(b"\x00" * 64)
        upload_calls = []
        delete_calls = []

        def fake_upload(sess, path):
            idx = len(upload_calls) + 1
            upload_calls.append(Path(path).name)
            name = f"files/up_{idx}"
            sess._uploaded.append(name)
            return {"name": name, "uri": f"https://files/{idx}", "mimeType": "video/mp4", "state": "ACTIVE"}

        with patch.object(decisions, "MULTI_CHUNK_FILES_THRESHOLD_BYTES", 16),                 patch.object(gemini.Session, "upload", autospec=True, side_effect=fake_upload),                 patch("h3_app.llm.decisions.delete_uploaded_file", side_effect=lambda k, n: delete_calls.append(n)):
            with ExitStack() as stack1:
                b1 = decisions.prepare_input_blocks(
                    [decisions.media_spec(big, resolution="low")],
                    key="k1",
                    stack=stack1,
                    question_count=250,
                    chunk=200,
                )
            with ExitStack() as stack2:
                b2 = decisions.prepare_input_blocks(
                    [decisions.media_spec(big, resolution="low")],
                    key="k1",
                    stack=stack2,
                    question_count=250,
                    chunk=200,
                )
            self.assertEqual(len(upload_calls), 1)
            self.assertEqual(b1[0]["uri"], "https://files/1")
            self.assertEqual(b2[0]["uri"], "https://files/1")
            self.assertEqual(decisions.usage_stats()["cached_files"], 1)

            # Mutating file size invalidates cache key and uploads fresh copy.
            big.write_bytes(b"\x00" * 96)
            with ExitStack() as stack3:
                b3 = decisions.prepare_input_blocks(
                    [decisions.media_spec(big, resolution="low")],
                    key="k1",
                    stack=stack3,
                    question_count=250,
                    chunk=200,
                )
            self.assertEqual(len(upload_calls), 2)
            self.assertEqual(b3[0]["uri"], "https://files/2")
            decisions.clear_file_cache(delete_remote=True)
            self.assertEqual(sorted(delete_calls), ["files/up_1", "files/up_2"])


class SystemDecisionRouteTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from h3_app.config import RuntimeConfig
        from h3_app.jobs import JOBS
        from h3_app.workspace_store import WorkspaceStore, install_owner_cookie
        from h3_ui.system.page import SystemPageServices, SystemPageState, install_system_page

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setattr, JOBS, "store", JOBS.store)
        store = JOBS.store = WorkspaceStore(self.root / "store")
        runtime = RuntimeConfig.from_environment(self.root / "app")
        services = SystemPageServices(
            backend_status=lambda: "Connected",
            unload_all_models=lambda: ("Unloaded", ""),
            store=store,
            runtime_config=lambda: runtime,
            model_specs={},
        )
        app = FastAPI()
        install_owner_cookie(app, store)
        install_system_page(app, pages=SystemPageState(services))
        self.client = TestClient(app)

    def test_get_and_post_decision_settings_and_reset(self):
        with patch.dict(os.environ, {"H3_DECISION": "1"}):
            r0 = self.client.get("/system/api/decision")
            self.assertEqual(r0.status_code, 200)
            d0 = r0.json()["decision"]
            self.assertIn("enabled", d0)
            self.assertIn("usage", d0)

            r1 = self.client.post("/system/api/decision", json={"enabled": False, "tier": "paid"})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()["decision"]
            self.assertFalse(d1["enabled"])
            self.assertEqual(d1["tier"], "paid")

            r2 = self.client.post("/system/api/decision", json={"enabled": True, "tier": "free", "reset_usage": True})
            self.assertEqual(r2.status_code, 200)
            d2 = r2.json()["decision"]
            self.assertTrue(d2["enabled"])
            self.assertEqual(d2["usage"]["requests"], 0)

            bad_tier = self.client.post("/system/api/decision", json={"tier": "enterprise"})
            self.assertEqual(bad_tier.status_code, 400)
            bad_enabled = self.client.post("/system/api/decision", json={"enabled": "maybe"})
            self.assertEqual(bad_enabled.status_code, 400)


class LipSyncReviewExtendedTests(unittest.TestCase):
    def test_adjacent_mass_calibrates_uncertain_score_and_roi_crops_hd(self):
        from types import SimpleNamespace
        from h3_app.dubbing import lip_sync, lip_sync_review

        answers = {
            "mouth_fit": {
                "type": "score", "score": 3.0, "confidence": 0.45,
                "probabilities": {"0": 0.0, "1": 0.05, "2": 0.35, "3": 0.50, "4": 0.10},
            },
            "face_preservation": {"type": "score", "score": 3.0, "confidence": 0.8},
            "visual_quality": {"type": "score", "score": 3.0, "confidence": 0.8},
            "assessable": {"type": "noul", "noul": 0.9, "confidence": 0.9},
            "target_face": {"type": "noul", "noul": 0.9, "confidence": 0.9},
        }
        res = lip_sync_review._review_result(answers, 2, 2)
        self.assertEqual(res["status"], "scored")
        self.assertTrue(res["passes"])
        self.assertGreaterEqual(res["metrics"]["mouth_fit"]["adjacent_mass"], 0.78)

        win = lip_sync.LipSyncWindow(
            speaker="S1", start=0.0, end=1.0, active_start=0.0, active_end=1.0,
            first_frame=0, source_frames=25, render_frames=25,
            active_start_frame=0, active_end_frame=24,
            face_target=(960, 400, 120), shot_index=0,
        )
        crop = lip_sync_review._roi_crop_box(win, SimpleNamespace(width=1920, height=1080))
        self.assertIsNotNone(crop)
        self.assertLess(crop[2], 1920)
        self.assertLess(crop[3], 1080)

    def test_compare_top_takes_tiebreaker(self):
        from dataclasses import asdict
        from types import SimpleNamespace
        from h3_app.dubbing import lip_sync, lip_sync_review

        with TemporaryDirectory() as tmp:
            dub = Path(tmp) / "dub.mp4"
            dub.write_bytes(b"mp4")
            win = lip_sync.LipSyncWindow(
                speaker="S1", start=0.0, end=1.0, active_start=0.0, active_end=1.0,
                first_frame=0, source_frames=25, render_frames=25,
                active_start_frame=0, active_end_frame=24,
                face_target=None, shot_index=0,
            )
            shot = lip_sync_review.ReviewShot(
                track_id=1,
                windows=(win,),
                turns=({"speaker": "S1", "start": 0.0, "end": 1.0, "text": "Hello."},),
            )
            win_dict = asdict(win)
            takes = [
                {"id": "t1", "coverage": "complete",
                 "review": {"status": "scored", "passes": True, "overall": 0.76},
                 "windows": [{"window": win_dict, "cache_file": "a.mp4"}]},
                {"id": "t2", "coverage": "complete",
                 "review": {"status": "scored", "passes": True, "overall": 0.74},
                 "windows": [{"window": win_dict, "cache_file": "b.mp4"}]},
            ]
            with patch.object(lip_sync_review, "probe_video_metadata", return_value=SimpleNamespace(width=640, height=360, fps="25")), \
                    patch.object(lip_sync_review, "_pair_clip", side_effect=lambda dub, w, ra, rb, dest, *a, **kw: dest.write_bytes(b"mp4")), \
                    patch.object(decisions, "decide", return_value={
                        "winner": {"type": "choice", "choice": "take_b", "confidence": 0.85,
                                   "probabilities": {"take_a": 0.15, "take_b": 0.8, "tie": 0.05}}
                    }):
                picked = lip_sync_review.compare_top_takes(dub, shot, takes, key="k")
        self.assertEqual(picked, "t2")

    def test_score_shot_takes_runs_automatic_tiebreak_and_recommended_take_resolves_tie(self):
        from dataclasses import asdict
        from h3_app.dubbing import lip_sync, lip_sync_review

        win = lip_sync.LipSyncWindow(
            speaker="S1", start=0.0, end=1.0, active_start=0.0, active_end=1.0,
            first_frame=0, source_frames=25, render_frames=25,
            active_start_frame=0, active_end_frame=24,
            face_target=None, shot_index=0,
        )
        shot = lip_sync_review.ReviewShot(
            track_id=1,
            windows=(win,),
            turns=({"speaker": "S1", "start": 0.0, "end": 1.0, "text": "Hello."},),
        )
        win_dict = asdict(win)
        candidates = [
            {"id": "t1", "number": 1, "track_id": 1, "windows": [{"window": win_dict, "cache_file": "a.mp4"}]},
            {"id": "t2", "number": 2, "track_id": 1, "windows": [{"window": win_dict, "cache_file": "b.mp4"}]},
        ]
        rev_key = lip_sync_review._review_key(shot, candidates[0])
        s1 = {"key": rev_key, "status": "scored", "passes": True, "overall": 0.80}
        s2 = {"key": rev_key, "status": "scored", "passes": True, "overall": 0.77}
        with TemporaryDirectory() as tmp,                 patch.object(lip_sync_review, "score_take", side_effect=[s1, s2]),                 patch.object(lip_sync_review, "compare_top_takes", return_value="t2") as cmp_mock:
            dub = Path(tmp) / "dub.mp4"
            dub.write_bytes(b"mp4")
            emitted = list(lip_sync_review.score_shot_takes(dub, shot, candidates, key="k"))
        cmp_mock.assert_called_once()
        saved_by_id = {item[0]["id"]: item[1] for item in emitted if isinstance(item, tuple)}
        self.assertTrue(saved_by_id["t2"].get("tiebreak_winner"))
        enriched = [
            {"id": "t1", "coverage": "complete", "review": saved_by_id["t1"]},
            {"id": "t2", "coverage": "complete", "review": saved_by_id["t2"]},
        ]
        self.assertEqual(lip_sync_review.recommended_take(enriched), "t2")


class MediaAndTakeReviewExtendedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.img_a = self.root / "a.png"
        self.img_b = self.root / "b.png"
        self.song = self.root / "s.mp3"
        self.vid = self.root / "v.mp4"
        self.img_a.write_bytes(b"\x89PNGfakeA")
        self.img_b.write_bytes(b"\x89PNGfakeB")
        self.song.write_bytes(b"ID3fake")
        self.vid.write_bytes(b"mp4fake")

    def test_tag_only_mode_song_aspects_compare_and_rerank(self):
        from h3_app import media_review

        self.assertEqual(media_review.label_for(85, media_review.OVERALL_LABELS), "Good take")
        self.assertEqual(media_review.label_for(95, media_review.OVERALL_LABELS), "Strong take")

        def tag_answers(questions, blocks, *, key, **kwargs):
            self.assertNotIn("fit", questions)
            return {
                "tag_shot": {"type": "choice", "choice": "portrait", "probabilities": {"portrait": 0.9}},
                "tag_animals": {"type": "noul", "noul": 0.1},
            }

        with patch.object(decisions, "decide", side_effect=tag_answers):
            payload = media_review.review(self.img_a, "", key="k", tag_only=True)
        self.assertEqual(payload["status"], media_review.DONE)
        self.assertIsNone(payload["fit"])
        self.assertIn("portrait", payload["tags"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", side_effect=tag_answers):
            self.assertTrue(media_review.schedule(self.img_a, "", tag_only=True))
            for _ in range(50):
                if (media_review.read(self.img_a) or {}).get("status") == media_review.DONE:
                    break
                time.sleep(0.02)

        def song_answers(questions, blocks, *, key, **kwargs):
            self.assertIn("unwanted_vocals", questions)
            legend = {str(i): "" for i in range(5)}
            return {
                "fit": {"type": "score", "score": 3.5, "legend": legend},
                "unwanted_vocals": {"type": "score", "score": 4.0, "legend": legend},
                "audio_quality": {"type": "score", "score": 3.5, "legend": legend},
                "style_consistency": {"type": "score", "score": 3.0, "legend": legend},
            }

        with patch.object(decisions, "decide", side_effect=song_answers):
            song_res = media_review.review(self.song, "upbeat acoustic pop", key="k", detailed=True)
        self.assertIn("vocal_discipline", song_res["scores"])
        self.assertIn("mix", song_res["scores"])
        self.assertIn("style", song_res["scores"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
            "winner": {"type": "choice", "choice": "b", "confidence": 0.88,
                       "probabilities": {"a": 0.1, "b": 0.85, "tie": 0.05}},
            "fidelity": {"type": "choice", "choice": "b", "confidence": 0.8, "probabilities": {"b": 0.8, "a": 0.2}},
            "quality": {"type": "choice", "choice": "b", "confidence": 0.8, "probabilities": {"b": 0.8, "a": 0.2}},
        }):
            comp = media_review.compare_media_pair(self.img_a, self.img_b, prompt="red panda", key="k")
        self.assertEqual(comp["winner"], "b")
        self.assertAlmostEqual(comp["probability"], 0.85)

        legend = {str(i): "" for i in range(5)}
        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
                    "rel_0": {"type": "score", "score": 1.0, "legend": legend},
                    "rel_1": {"type": "score", "score": 4.0, "legend": legend},
                }):
            ranked = media_review.rerank_media_by_query([("id0", "rainy street"), ("id1", "sunny beach")], "sunny ocean", key="k")
        self.assertEqual(ranked[0][0], "id1")

    def test_take_review_brief_prescores_rank_takes_and_continuity(self):
        from h3_app import media_review, take_review

        media_review.save_decision(self.vid, {
            "status": media_review.DONE,
            "score": 68,
            "fit": 70,
            "scores": {"visuals": 82, "speech": 45},
            "tags": [],
        })
        inp = take_review.TakeReviewInput(
            take_path=self.vid,
            prompt="Mei talks softly by the lantern.",
            mode="First / last frame",
            duration=5.0,
            width=832,
            height=480,
            references=(),
            advice="Fix speech.",
        )
        brief = take_review._build_review_brief(inp, [])
        self.assertIn("Automated Gemini Decision pre-scores", brief)
        self.assertIn("low dimensions (<70)", brief)
        self.assertIn("speech=45", brief)

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
                    "winner": {"type": "choice", "choice": "take_1", "confidence": 0.9,
                               "probabilities": {"take_0": 0.1, "take_1": 0.85}},
                    "pass_0": {"type": "noul", "noul": 0.4},
                    "pass_1": {"type": "noul", "noul": 0.9},
                }):
            ranked = take_review.rank_takes_comparative([self.img_a, self.img_b], prompt="portrait", key="k")
        self.assertEqual(ranked["winner_index"], 1)
        self.assertEqual(ranked["winner_path"], str(self.img_b))
        self.assertTrue(ranked["passes"])

        with patch.object(decisions, "key_or_none", return_value="k"), \
                patch.object(decisions, "decide", return_value={
                    "identity_0": {"type": "noul", "noul": 0.9},
                    "lighting_0": {"type": "noul", "noul": 0.3},
                    "wardrobe_0": {"type": "noul", "noul": 0.8},
                    "transition_0": {"type": "noul", "noul": 0.85},
                }):
            audit = take_review.audit_storyboard_continuity([self.vid, self.img_a], scene_context="Night pier", key="k")
        self.assertFalse(audit["overall_ok"])
        self.assertEqual(audit["pairs"][0]["issues"], ["lighting"])


if __name__ == "__main__":
    unittest.main()
