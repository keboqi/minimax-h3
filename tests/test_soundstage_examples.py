"""Verify that all four Soundstage examples are ready, locally staged and executable."""

import re
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from h3_app.soundstage import voice_looks
from h3_app.soundstage.cast import parse_script_cast_and_sounds, voices_without_sex
from h3_app.soundstage.example_story import example_story, example_story_reply_json
from h3_app.soundstage.example_visuals import example_visual_plan
from h3_app.soundstage.guided.local_staging import localize_existing_cues, phrase_count
from h3_app.soundstage.lint import lint_drama3_script, needs_direction
from h3_app.drama3.serving import audio, generate
from h3_app.drama3.serving.planner import plan_turns_chunks, spoken_text
from h3_app.drama3.serving.tree import (
    ParallelNode,
    iter_sound_nodes,
    iter_speech_nodes,
    parse_drama3_tree,
)
from h3_app.soundstage.sound_policy import PERSPECTIVES, SOUND_ROLES
from h3_app.soundstage.sound_report import sound_density_report
from h3_app.soundstage.visual_plan import compile_plan
from h3_app.soundstage.visual_timing import anchor_plan, bind_plan, preview_settings

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def _iter_parallels(node):
    if isinstance(node, ParallelNode):
        yield node
    for child in getattr(node, "children", ()):
        yield from _iter_parallels(child)


def _is_scene_master(node):
    return isinstance(node, ParallelNode) and (
        bool(node.room or node.stage)
        or any(
            child in node.children and getattr(child, "loop", False) and not getattr(child, "anchor", "")
            for child in node.children
        )
    )


def _node_speech(node):
    return "\n".join(turn.text for speech in iter_speech_nodes(node) for turn in speech.turns)


def _render_example(raw_script, *, rate=8000):
    tree = parse_drama3_tree(raw_script)
    chunks_by_node, takes = {}, {}
    for speech in iter_speech_nodes(tree):
        chunks = plan_turns_chunks(speech.turns, start_index=len(takes))
        chunks_by_node[id(speech)] = chunks
        for chunk in chunks:
            bounds, words, cursor = [], [], 0
            for line in chunk.lines:
                spoken = spoken_text(line)
                tokens = list("".join(spoken.split())) if _CJK_RE.search(spoken) else spoken.split()
                start = cursor
                timed = []
                for token in tokens:
                    step = 320 if _CJK_RE.search(token) else 1600
                    timed.append((token, cursor / rate, (cursor + step) / rate))
                    cursor += step
                bounds.append((start, cursor))
                words.append(timed)
            samples = 0.03 * np.sin(2 * np.pi * 220 * np.arange(cursor) / rate)
            takes[chunk.index] = generate.Take(
                chunk,
                samples.astype(np.float32),
                rate,
                1,
                None,
                line_bounds=bounds,
                line_words=words,
            )

    sounds = {node.name: node for node in iter_sound_nodes(tree)}
    clips = {name: Path(f"{name}.wav") for name in sounds}

    def load_sound(path, _rate, *, stereo=False):
        length = sounds[Path(path).stem].duration * rate
        tone = 0.01 * np.sin(2 * np.pi * 110 * np.arange(length) / rate)
        return np.column_stack((tone, tone)).astype(np.float32)

    spans = {}
    with patch.object(audio, "load_audio_file", side_effect=load_sound):
        mixed = generate._render_ast(tree, chunks_by_node, takes, clips, rate, spans=spans)
    return mixed, spans, takes, sounds


class SoundstageExamplesTests(unittest.TestCase):
    EXAMPLES = (
        ("en", 6, 12, 4),
        ("zh", 6, 12, 4),
        ("zh-latest", 5, 9, 3),
        ("en-showcase", 8, 16, 5),
    )

    def test_all_examples_are_ready_for_generation(self):
        for lang, speaker_count, sound_count, _scene_count in self.EXAMPLES:
            with self.subTest(lang=lang):
                _title, raw_script, _speakers = example_story(lang)
                script, cast, sounds = parse_script_cast_and_sounds(example_story_reply_json(lang))
                self.assertEqual(len(cast), speaker_count)
                self.assertEqual(len(sounds), sound_count)
                self.assertEqual(voices_without_sex(cast), [])
                for entry in cast:
                    preview = entry["preview_text"]
                    self.assertFalse(any(ch in preview for ch in "<>[]{}"), entry["name"])
                    if lang.startswith("en"):
                        self.assertGreaterEqual(len(preview.split()), 30, entry["name"])
                    else:
                        self.assertGreaterEqual(len(_CJK_RE.findall(preview)), 55, entry["name"])
                self.assertEqual(lint_drama3_script(script), (script, []))
                self.assertFalse(needs_direction(script))
                normalized_lines = "\n".join(line.strip() for line in raw_script.splitlines() if line.strip())
                self.assertEqual(localize_existing_cues(raw_script), normalized_lines)
                tree = parse_drama3_tree(raw_script)
                names = {turn.speaker for node in iter_speech_nodes(tree) for turn in node.turns}
                self.assertEqual(names, {entry["name"] for entry in cast})

    def test_sound_roles_local_anchors_holds_and_reused_assets(self):
        for lang, _speaker_count, _sound_count, scene_count in self.EXAMPLES:
            with self.subTest(lang=lang):
                _title, raw_script, _speakers = example_story(lang)
                tree = parse_drama3_tree(raw_script)
                report = sound_density_report(raw_script)
                self.assertEqual(sum(s["roles"].get("unlabelled", 0) for s in report["scenes"]), 0)

                masters = [node for node in tree.children if _is_scene_master(node)]
                self.assertEqual(len(masters), scene_count)

                assets = {}
                for sound in iter_sound_nodes(tree):
                    self.assertIn(sound.role, SOUND_ROLES, sound.name)
                    self.assertIn(sound.perspective, PERSPECTIVES, sound.name)
                    identity = (sound.description, sound.duration, sound.loop)
                    self.assertEqual(assets.setdefault(sound.name, identity), identity)

                for scene in masters:
                    loops = [node for node in scene.children if getattr(node, "loop", False)]
                    self.assertLessEqual(len(loops), 2)
                    for child in scene.children:
                        if hasattr(child, "anchor"):
                            self.assertFalse(child.anchor, f"anchored cue {child.name} belongs in a local block")
                    self.assertEqual(scene.holds, ())

                for parallel in _iter_parallels(tree):
                    speech = _node_speech(parallel)
                    plain = "".join(spoken_text(turn.text) for s in iter_speech_nodes(parallel) for turn in s.turns)
                    for phrase, seconds in parallel.holds:
                        self.assertGreater(seconds, 0)
                        self.assertEqual(phrase_count(phrase, speech), 1, phrase)
                        self.assertEqual(plain.count(phrase), 1, phrase)
                    for child in parallel.children:
                        if not getattr(child, "anchor", ""):
                            continue
                        self.assertFalse(_is_scene_master(parallel), child.name)
                        self.assertEqual(phrase_count(child.anchor, speech), 1, child.anchor)
                        if child.end_anchor:
                            self.assertEqual(phrase_count(child.end_anchor, speech), 1, child.end_anchor)
                            self.assertLess(plain.index(child.anchor), plain.index(child.end_anchor))

    def test_visual_cast_matches_voice_and_reaches_the_image_prompts(self):
        for lang, *_ in self.EXAMPLES:
            with self.subTest(lang=lang):
                title, script, speakers = example_story(lang)
                voices = {speaker["name"]: speaker["description"] for speaker in speakers}
                settings = preview_settings(script, title, voices)
                plan = bind_plan(anchor_plan(example_visual_plan(lang), settings), settings)
                shots = compile_plan(plan, settings["duration"], "", len(plan["shots"]))
                for key, anchor in plan["characters"].items():
                    voice = voices[anchor.split(",", 1)[0]]
                    self.assertIsNotNone(voice_looks.gender(anchor), key)
                    self.assertEqual(voice_looks.gender(anchor), voice_looks.gender(voice), key)
                    self.assertIsNotNone(voice_looks.age(anchor), key)
                    self.assertEqual(voice_looks.age(anchor), voice_looks.age(voice), key)
                    tagged_shots = [shot for shot in shots if key in shot.references]
                    self.assertTrue(tagged_shots, key)
                    for shot in tagged_shots:
                        self.assertIn(anchor, shot.prompt)

    def test_kunlun_dial_dialogue_stages_the_two_cast_members_inside_the_outpost(self):
        title, script, _ = example_story("zh")
        settings = preview_settings(script, title)
        plan = bind_plan(anchor_plan(example_visual_plan("zh"), settings), settings)
        shots = compile_plan(plan, settings["duration"], "", len(plan["shots"]))
        index = next(i for i, row in enumerate(plan["shots"])
                     if "你看石盘上的刻度" in settings["script_cues"][row["cue"]]["text"])
        shot = shots[index]
        self.assertEqual(tuple(key for key in shot.references if key in plan["characters"]), ("xinghe", "yuchi"))
        self.assertIn("outpost", shot.references)
        self.assertIn("woman in her late twenties", shot.prompt)
        self.assertIn("rust-red insulated jacket", shot.prompt)
        self.assertIn("man in his late forties", shot.prompt)
        self.assertIn("dark indigo expedition coat", shot.prompt)

    def test_zh_latest_keeps_dry_dialogue_and_reused_score(self):
        _title, raw_script, _speakers = example_story("zh-latest")
        tree = parse_drama3_tree(raw_script)
        masters = [node for node in tree.children if _is_scene_master(node)]
        self.assertTrue(all(not scene.room for scene in masters))
        scores = [node for node in iter_sound_nodes(tree) if node.name == "homeward_piano"]
        self.assertEqual(len(scores), 2)
        self.assertTrue(scores[0].end_anchor)
        self.assertTrue(scores[1].resume)
        self.assertTrue(all(node.envelope and node.perspective == "editorial" for node in scores))

    def test_full_mix_zh_latest_keeps_confession_unscored_and_withdraws_music_before_clock(self):
        rate = 8000
        _title, raw_script, _speakers = example_story("zh-latest")
        mixed, spans, takes, sounds = _render_example(raw_script, rate=rate)
        self.assertEqual(mixed.shape[1], 2)
        self.assertTrue(np.isfinite(mixed).all())
        sound_spans = [(start, end, info) for key, (start, end, info) in spans.items() if not isinstance(key, int)]
        self.assertEqual({info["name"] for _, _, info in sound_spans}, set(sounds))
        scores = sorted((start, end) for start, end, info in sound_spans if info["name"] == "homeward_piano")
        self.assertEqual(len(scores), 2)
        confession = next(t for t in takes.values() if "我没敢答应" in t.chunk.text)
        self.assertLess(spans[confession.chunk.index][1], scores[0][0])
        self.assertLess(scores[0][1], scores[1][0])
        clock_start = next(start for start, _, info in sound_spans if info["name"] == "clock_restart")
        self.assertLessEqual(scores[1][1], clock_start)

    def test_full_mix_en_and_zh_render_scoped_scores_and_stingers(self):
        rate = 8000
        cases = (
            ("en", "noir_cello", "Look at the voltmeter", "Listen to the casing", "revelation_sting", "Ignition sequence"),
            ("zh", "guqin_mystery", "石盘上的刻度", "底座下面", "starlight_sting", "浑天星图校准完毕"),
        )
        for lang, score_name, entry_phrase, after_phrase, sting_name, ignite_phrase in cases:
            with self.subTest(lang=lang):
                _title, raw_script, _speakers = example_story(lang)
                mixed, spans, takes, sounds = _render_example(raw_script, rate=rate)
                self.assertEqual(mixed.shape[1], 2)
                self.assertTrue(np.isfinite(mixed).all())
                sound_spans = [
                    (start, end, info) for key, (start, end, info) in spans.items() if not isinstance(key, int)
                ]
                self.assertEqual({info["name"] for _, _, info in sound_spans}, set(sounds))
                score_start, score_end = next(
                    (start, end) for start, end, info in sound_spans if info["name"] == score_name
                )
                entry_take = next(t for t in takes.values() if entry_phrase in t.chunk.text)
                after_take = next(t for t in takes.values() if after_phrase in t.chunk.text)
                self.assertGreaterEqual(score_start, spans[entry_take.chunk.index][0])
                # The bed withdraws at end_anchor before the whispered line, fading out over LOOP_TAIL_SECONDS.
                self.assertLessEqual(score_end - int(audio.LOOP_TAIL_SECONDS * rate), spans[after_take.chunk.index][0])
                self.assertLess(score_end, spans[after_take.chunk.index][1])
                sting_start = next(start for start, _, info in sound_spans if info["name"] == sting_name)
                ignite_take = next(t for t in takes.values() if ignite_phrase in t.chunk.text)
                self.assertGreater(sting_start, spans[ignite_take.chunk.index][1])

    def test_showcase_example_leaves_visual_effects_for_runtime_enhancement(self):
        title, raw_script, speakers = example_story("en-showcase")
        voices = {speaker["name"]: speaker["description"] for speaker in speakers}
        settings = preview_settings(raw_script, title, voices)
        plan = bind_plan(anchor_plan(example_visual_plan("en-showcase"), settings), settings)
        self.assertEqual(len(plan["shots"]), 22)
        self.assertTrue(all(row["effects"] == [] for row in plan["shots"]))
        self.assertEqual(
            {row["transition"] for row in plan["shots"]},
            {"cut", "dissolve", "depth_dissolve", "rack_dissolve", "whip_pan"},
        )
        # Verify all five languages (EN, ZH, JA, KO, ES) and rich overlapping dialogue are present.
        self.assertRegex(raw_script, r"[\u4e00-\u9fff]")  # Chinese
        self.assertRegex(raw_script, r"[\u3040-\u30ff]")  # Japanese kana
        self.assertRegex(raw_script, r"[\uac00-\ud7af]")  # Korean Hangul
        self.assertIn("Cuarenta inviernos", raw_script)   # Spanish
        self.assertGreaterEqual(raw_script.count('reaction="true"'), 4)
        self.assertGreaterEqual(raw_script.count("<#-0.3#>"), 4)
        shots = compile_plan(plan, settings["duration"], "", len(plan["shots"]))
        self.assertEqual(len(shots), 22)

    def test_full_mix_showcase_renders_bounded_score_reused_bed_and_stinger(self):
        rate = 8000
        _title, raw_script, _speakers = example_story("en-showcase")
        mixed, spans, takes, sounds = _render_example(raw_script, rate=rate)
        self.assertEqual(mixed.shape[1], 2)
        self.assertTrue(np.isfinite(mixed).all())
        sound_spans = [
            (start, end, info) for key, (start, end, info) in spans.items() if not isinstance(key, int)
        ]
        self.assertEqual({info["name"] for _, _, info in sound_spans}, set(sounds))
        # Bounded score enters at five meridians and withdraws before the whispered waveform line.
        score_start, score_end = next(
            (start, end) for start, end, info in sound_spans if info["name"] == "archive_cello"
        )
        entry_take = next(t for t in takes.values() if "Five meridians" in t.chunk.text)
        after_take = next(t for t in takes.values() if "Look at the waveform" in t.chunk.text)
        self.assertGreaterEqual(score_start, spans[entry_take.chunk.index][0])
        self.assertLessEqual(score_end - int(audio.LOOP_TAIL_SECONDS * rate), spans[after_take.chunk.index][0])
        self.assertLess(score_end, spans[after_take.chunk.index][1])
        # Reused rain bed appears twice (opening and outdoor epilogue with resume="true").
        rain_spans = [item for item in sound_spans if item[2]["name"] == "viaduct_rain"]
        self.assertEqual(len(rain_spans), 2)
        # Reused iron_gate SFX appears twice in the atrium scene.
        gate_spans = [item for item in sound_spans if item[2]["name"] == "iron_gate"]
        self.assertEqual(len(gate_spans), 2)
        # Finale stinger fires after Vesper's alignment announcement.
        sting_start = next(start for start, _, info in sound_spans if info["name"] == "meridian_sting")
        align_take = next(t for t in takes.values() if "Meridian alignment complete" in t.chunk.text)
        self.assertGreater(sting_start, spans[align_take.chunk.index][1])


if __name__ == "__main__":
    unittest.main()
