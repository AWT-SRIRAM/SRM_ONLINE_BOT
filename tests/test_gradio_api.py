"""Unit tests for Gradio api_name endpoints, X-Mica-Key auth, cache hit/miss, and ENABLE_TELEGRAM_BOT."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _ensure_gradio_stub():
    if "gradio" in sys.modules:
        return sys.modules["gradio"]
    try:
        import gradio as gr
        return gr
    except ImportError:
        stub = types.ModuleType("gradio")

        class _Error(Exception):
            pass

        class _Request:
            def __init__(self, headers=None):
                self.headers = headers or {}

        class _Dummy:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def click(self, *args, **kwargs):
                return None

        stub.Error = _Error
        stub.Request = _Request
        stub.Blocks = _Dummy
        stub.Row = _Dummy
        stub.Markdown = _Dummy
        stub.File = _Dummy
        stub.Radio = _Dummy
        stub.Button = _Dummy
        stub.Textbox = _Dummy
        sys.modules["gradio"] = stub
        return stub


gr = _ensure_gradio_stub()
if "pyrogram" not in sys.modules:
    try:
        import pyrogram  # noqa: F401
    except ImportError:
        # Stub srm_bot.bot only if pyrogram isn't installed locally
        bot_stub = types.ModuleType("srm_bot.bot")
        bot_stub.run_bot = lambda: None
        sys.modules["srm_bot.bot"] = bot_stub

import app as space_app


class TestGradioApi(unittest.TestCase):
    def setUp(self):
        self._old_token = os.environ.get("MICA_API_TOKEN")
        os.environ["MICA_API_TOKEN"] = "gradio-secret-key"

    def tearDown(self):
        if self._old_token is None:
            os.environ.pop("MICA_API_TOKEN", None)
        else:
            os.environ["MICA_API_TOKEN"] = self._old_token

    def _req(self, key: str | None = None):
        headers = {"x-mica-key": key} if key is not None else {}
        return types.SimpleNamespace(headers=headers)

    def test_auth_header_rejection_and_acceptance(self):
        fake_sha = "b" * 64
        with self.assertRaises(gr.Error):
            space_app.mica_cache_check(fake_sha, "ass", request=self._req(None))
        with self.assertRaises(gr.Error):
            space_app.mica_cache_check(fake_sha, "ass", request=self._req("wrong-key"))

        miss = json.loads(space_app.mica_cache_check(fake_sha, "ass", request=self._req("gradio-secret-key")))
        self.assertFalse(miss["hit"])
        self.assertIsNone(miss["subtitle"])

    def test_cache_hit_and_vtt(self):
        fake_sha = "c" * 64
        ass_sample = (
            "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
            "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\i1}Hello world!{\\i0}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"{fake_sha}.ass"
            p.write_text(ass_sample, encoding="utf-8")
            with patch("app.get_cached_ass", return_value=p):
                hit_ass = json.loads(
                    space_app.mica_cache_check(fake_sha, "ass", request=self._req("gradio-secret-key"))
                )
                self.assertTrue(hit_ass["hit"])
                self.assertIn("Dialogue: 0", hit_ass["subtitle"])

                hit_vtt = json.loads(
                    space_app.mica_cache_check(fake_sha, "vtt", request=self._req("gradio-secret-key"))
                )
                self.assertTrue(hit_vtt["hit"])
                self.assertIn("WEBVTT", hit_vtt["subtitle"])
                self.assertIn("<i>Hello world!</i>", hit_vtt["subtitle"])

    def test_enable_telegram_bot_flag(self):
        with patch.object(space_app, "ENABLE_TELEGRAM_BOT", False), patch("app.threading.Thread") as mock_thread:
            space_app._start_telegram_bot_thread()
            mock_thread.assert_not_called()

    def test_mica_transcribe_rejects_bad_auth(self):
        with self.assertRaises(gr.Error):
            space_app.mica_transcribe("missing.flac", request=self._req("wrong"))


if __name__ == "__main__":
    unittest.main()
