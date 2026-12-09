"""Tests for GEMINI_FREE_API_KEY priority and light-model routing."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from h3_app import catalog
from h3_app.errors import H3Error
from h3_app.llm import decisions, gemini, gemma


class GeminiFreeKeyTests(unittest.TestCase):
    def test_light_model_catalog_membership(self):
        self.assertIn(decisions.MODEL, gemini.LIGHT_MODELS)
        for model in gemma.MODELS:
            self.assertIn(model, gemini.LIGHT_MODELS)
        self.assertIn("gemini-3.5-flash-lite", gemini.LIGHT_MODELS)
        self.assertIn("gemini-3.5-flash-lite", catalog.GEMINI_PROMPT_MODELS)
        self.assertTrue(gemini.is_light_model("models/GEMINI-3.5-FLASH-LITE"))
        self.assertFalse(gemini.is_light_model("gemini-3.5-pro"))
        self.assertFalse(gemini.is_light_model("gemini-3.1-flash-lite-image"))

    def test_light_model_uses_free_key_over_paid_and_lowercase_env(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_FREE_API_KEY", None)
            os.environ.pop("gemini_free_api_key", None)
            os.environ["GEMINI_API_KEY"] = "PAID_KEY"
            os.environ["GEMINI_FREE_API_KEY"] = "FREE_KEY"
            for model in ("gemini-3.5-flash-lite", decisions.MODEL, *gemma.MODELS):
                self.assertEqual(gemini.api_key(model=model), "FREE_KEY")
            self.assertEqual(gemini.api_key(model="gemini-3.5-pro"), "PAID_KEY")

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_FREE_API_KEY", None)
            os.environ.pop("gemini_free_api_key", None)
            os.environ["GEMINI_API_KEY"] = "PAID_KEY"
            os.environ["gemini_free_api_key"] = "FREE_LOWER"
            self.assertEqual(gemini.api_key(model="gemini-3.5-flash-lite"), "FREE_LOWER")
            self.assertEqual(gemini.api_key(model="gemini-3.5-pro"), "PAID_KEY")

    def test_non_light_model_with_only_free_key_raises(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("GEMINI_FREE_API_KEY", None)
            os.environ.pop("gemini_free_api_key", None)
            os.environ["GEMINI_FREE_API_KEY"] = "FREE_ONLY"
            self.assertEqual(gemini.api_key(model="gemini-3.5-flash-lite"), "FREE_ONLY")
            with self.assertRaises(H3Error):
                gemini.api_key(model="gemini-3.5-pro")
            with self.assertRaises(H3Error):
                gemini.api_key()

    def test_session_and_explicit_priority(self):
        owner = "owner-free-key-test"
        self.addCleanup(gemini.clear_session_key, owner)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "PAID_KEY", "GEMINI_FREE_API_KEY": "FREE_KEY"}, clear=False):
            gemini.set_session_key(owner, "SESSION_KEY")
            with gemini.owner_context(owner):
                self.assertEqual(gemini.api_key(model="gemini-3.5-flash-lite"), "SESSION_KEY")
                self.assertEqual(gemini.api_key(model="gemini-3.5-pro"), "SESSION_KEY")
                self.assertEqual(gemini.api_key("EXPLICIT_KEY", model="gemini-3.5-flash-lite"), "EXPLICIT_KEY")
                self.assertEqual(gemini.api_key("EXPLICIT_KEY", model="gemini-3.5-pro"), "EXPLICIT_KEY")

    def test_decisions_and_gemma_use_free_key_and_respect_session_priority(self):
        owner = "owner-decisions-gemma-test"
        self.addCleanup(gemini.clear_session_key, owner)
        with patch.dict(os.environ, {}, clear=False), \
                patch.object(decisions, "enabled", return_value=True):
            os.environ.pop("GEMINI_FREE_API_KEY", None)
            os.environ.pop("gemini_free_api_key", None)
            os.environ["GEMINI_API_KEY"] = "PAID_KEY"
            os.environ["GEMINI_FREE_API_KEY"] = "FREE_KEY"
            self.assertEqual(decisions.key_or_none(""), "FREE_KEY")
            self.assertEqual(gemma.current_key(), "FREE_KEY")
            with gemma.credentials("EXPLICIT_GEMMA"):
                self.assertEqual(gemma.current_key(), "EXPLICIT_GEMMA")

            gemini.set_session_key(owner, "SESSION_KEY")
            with gemini.owner_context(owner):
                self.assertEqual(decisions.key_or_none(""), "SESSION_KEY")
                self.assertEqual(decisions.key_or_none("EXPLICIT_DEC"), "EXPLICIT_DEC")
                self.assertEqual(gemma.current_key(), "SESSION_KEY")
                with gemma.credentials("EXPLICIT_GEMMA"):
                    self.assertEqual(gemma.current_key(), "EXPLICIT_GEMMA")

    def test_session_key_status_reports_free_env(self):
        owner = "owner-status-test"
        self.addCleanup(gemini.clear_session_key, owner)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            os.environ.pop("GEMINI_FREE_API_KEY", None)
            os.environ.pop("gemini_free_api_key", None)
            os.environ["GEMINI_FREE_API_KEY"] = "FREE_KEY"
            st = gemini.session_key_status(owner)
            self.assertFalse(st["session_set"])
            self.assertFalse(st["env_set"])
            self.assertTrue(st["free_env_set"])
            self.assertEqual(st["active_source"], "free_env")

            os.environ["GEMINI_API_KEY"] = "PAID_KEY"
            st_paid = gemini.session_key_status(owner)
            self.assertTrue(st_paid["env_set"])
            self.assertTrue(st_paid["free_env_set"])
            self.assertEqual(st_paid["active_source"], "env")

            gemini.set_session_key(owner, "SESSION_KEY")
            st_sess = gemini.session_key_status(owner)
            self.assertTrue(st_sess["session_set"])
            self.assertEqual(st_sess["active_source"], "session")


if __name__ == "__main__":
    unittest.main()
