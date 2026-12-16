"""Tests for PR 7: Dependency-aware surgical regeneration DAG (P1.1)."""

from __future__ import annotations

import unittest

from h3_app.soundstage.dependencies import compute_invalidation_plan


def _base_fixture():
    draft = {
        "text": "Mia: The lighthouse beam swept the harbor.\nLeo: Stay low until the fog lifts.",
        "music_enabled": True,
        "music_volume": 30,
        "music_ducking": True,
        "background_music": "harbor_bed.wav",
        "applied_music": {
            "music_enabled": True,
            "music_volume": 30,
            "music_ducking": True,
            "background_music": "harbor_bed.wav",
        },
        "video_subtitle_style": "rpg",
        "video_avatar_size": 100,
        "visual_plan": {
            "style": "Gouache",
            "limit": 2,
            "plan": {
                "art_style": "Gouache",
                "characters": {
                    "mia": "young woman in yellow raincoat",
                    "leo": "bearded sailor in wool cap",
                },
                "shots": [
                    {
                        "id": "shot_1",
                        "beat": "Lighthouse beam",
                        "prompt": "@mia watches the lighthouse beam sweep the harbor",
                        "mode": "hybrid",
                        "hyperframe": {"revision": 2, "custom": True},
                        "video": {"enabled": True, "state": "ready", "media_file": "broll_1.mp4"},
                    },
                    {
                        "id": "shot_2",
                        "beat": "Fog lifts",
                        "prompt": "@leo crouches behind wooden crates in mist",
                        "mode": "image",
                    },
                ],
            },
        },
    }
    mix_settings = {
        "text": draft["text"],
        "duration": 8.0,
        "chunks": [
            {
                "name": "Mia",
                "take": "t_mia",
                "start": 0.0,
                "end": 4.0,
                "lines": [{"text": "The lighthouse beam swept the harbor.", "start": 0.0, "end": 4.0}],
            },
            {
                "name": "Leo",
                "take": "t_leo",
                "start": 4.0,
                "end": 8.0,
                "lines": [{"text": "Stay low until the fog lifts.", "start": 4.0, "end": 8.0}],
            },
        ],
    }
    stills_record = {
        "revision": "rev1",
        "portraits": {
            "mia": {"image": "p_mia.png", "anchor": "young woman in yellow raincoat"},
            "leo": {"image": "p_leo.png", "anchor": "bearded sailor in wool cap"},
        },
        "shots": [
            {
                "id": "shot_1",
                "image": "shot_1.png",
                "prompt": "@mia watches the lighthouse beam sweep the harbor",
                "hyperframe_revision": 2,
            },
            {
                "id": "shot_2",
                "image": "shot_2.png",
                "prompt": "@leo crouches behind wooden crates in mist",
            },
        ],
    }
    export_meta = {"video_subtitle_style": "rpg", "video_avatar_size": 100}
    return draft, mix_settings, stills_record, export_meta


class SoundstageDependenciesTests(unittest.TestCase):
    def test_clean_project_requires_zero_work(self):
        draft, mix, stills, exp = _base_fixture()
        plan = compute_invalidation_plan(draft, mix_settings=mix, stills_record=stills, export_meta=exp)
        self.assertTrue(plan.is_clean)
        self.assertEqual(plan.gpu_jobs_required, [])

    def test_single_sentence_edit_rebuilds_only_one_take_and_preserves_all_visuals(self):
        draft, mix, stills, exp = _base_fixture()
        draft["text"] = "Mia: The lighthouse beam swept the dark harbor.\nLeo: Stay low until the fog lifts."
        plan = compute_invalidation_plan(draft, mix_settings=mix, stills_record=stills, export_meta=exp)
        self.assertEqual(plan.speech_takes_stale, [0])
        self.assertEqual(plan.speech_alignments_stale, [0])
        self.assertEqual(plan.preserved["speech_takes"], [1])
        self.assertTrue(plan.cpu_remix_needed)
        self.assertTrue(plan.retime_stills_needed)
        self.assertTrue(plan.avatar_tracks_stale)
        # 0 image, depth, normal, SAM, portrait, or B-roll GPU jobs triggered!
        self.assertEqual(plan.shots_redraw_stale, [])
        self.assertEqual(plan.shots_geometry_stale, [])
        self.assertEqual(plan.portraits_stale, [])
        self.assertEqual(plan.preserved["stills"], ["shot_1", "shot_2"])
        self.assertEqual(plan.preserved["videos"], ["shot_1"])
        self.assertEqual(plan.gpu_jobs_required, ["speech_takes"])

    def test_bgm_volume_change_touches_only_music_mix_not_takes_avatars_or_stills(self):
        draft, mix, stills, exp = _base_fixture()
        draft["music_volume"] = 55
        plan = compute_invalidation_plan(draft, mix_settings=mix, stills_record=stills, export_meta=exp)
        self.assertTrue(plan.music_mix_needed)
        self.assertEqual(plan.speech_takes_stale, [])
        self.assertFalse(plan.avatar_tracks_stale)
        self.assertFalse(plan.retime_stills_needed)
        self.assertEqual(plan.shots_redraw_stale, [])
        self.assertEqual(plan.gpu_jobs_required, [])

    def test_single_shot_prompt_edit_invalidates_only_that_shot_and_preserves_broll(self):
        draft, mix, stills, exp = _base_fixture()
        draft["visual_plan"]["plan"]["shots"][0]["prompt"] = "@mia watches a red flare above the harbor"
        plan = compute_invalidation_plan(draft, mix_settings=mix, stills_record=stills, export_meta=exp)
        self.assertEqual(plan.shots_redraw_stale, ["shot_1"])
        self.assertEqual(plan.shots_geometry_stale, ["shot_1"])
        self.assertEqual(plan.shots_vfx_stale, ["shot_1"])
        self.assertEqual(plan.preserved["stills"], ["shot_2"])
        self.assertEqual(plan.preserved["videos"], ["shot_1"])
        self.assertEqual(plan.speech_takes_stale, [])
        self.assertEqual(plan.portraits_stale, [])

    def test_character_anchor_edit_invalidates_only_referencing_shots_and_portrait(self):
        draft, mix, stills, exp = _base_fixture()
        draft["visual_plan"]["plan"]["characters"]["mia"] = "young woman in crimson raincoat"
        plan = compute_invalidation_plan(draft, mix_settings=mix, stills_record=stills, export_meta=exp)
        self.assertEqual(plan.portraits_stale, ["mia"])
        self.assertEqual(plan.shots_redraw_stale, ["shot_1"])
        self.assertEqual(plan.preserved["stills"], ["shot_2"])
        self.assertEqual(plan.speech_takes_stale, [])

    def test_hyperframe_or_subtitle_style_edit_requires_zero_gpu_work(self):
        draft, mix, stills, exp = _base_fixture()
        draft["visual_plan"]["plan"]["shots"][0]["hyperframe"]["revision"] = 3
        draft["video_subtitle_style"] = "cinema"
        plan = compute_invalidation_plan(draft, mix_settings=mix, stills_record=stills, export_meta=exp)
        self.assertEqual(plan.shots_hyperframe_changed, ["shot_1"])
        self.assertTrue(plan.export_stale)
        self.assertEqual(plan.gpu_jobs_required, [])
        self.assertEqual(plan.shots_redraw_stale, [])
        self.assertEqual(plan.speech_takes_stale, [])


if __name__ == "__main__":
    unittest.main()
