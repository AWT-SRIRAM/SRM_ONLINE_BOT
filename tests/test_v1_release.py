"""v1.0 release verification tests for phonetic noun guard, ASS styles, and FastAPI microservice."""

import os
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

import srm_bot.api_server as api_server
from srm_bot.subtitle_utils import build_ass_styles, guard_proper_noun_edits


class TestV1Release(unittest.TestCase):
    def setUp(self):
        self._old_token = os.environ.get("MICA_API_TOKEN")
        os.environ["MICA_API_TOKEN"] = "test-secret-token"
        app = FastAPI()
        app.include_router(api_server.health_router)
        app.include_router(api_server.router)
        self.client = TestClient(app)

    def tearDown(self):
        if self._old_token is None:
            os.environ.pop("MICA_API_TOKEN", None)
        else:
            os.environ["MICA_API_TOKEN"] = self._old_token

    def test_guard_proper_noun_edits(self):
        # Block unrelated swaps
        self.assertEqual(
            guard_proper_noun_edits("Damn me, Illumi.", "Damn me, Ikalgo."),
            "Damn me, Illumi.",
        )
        self.assertEqual(
            guard_proper_noun_edits("Wait, News is here.", "Wait, Meleoron is here."),
            "Wait, News is here.",
        )
        # Allow valid phonetic repairs
        self.assertEqual(
            guard_proper_noun_edits("Master Morau said wait.", "Master Morel said wait."),
            "Master Morel said wait.",
        )
        self.assertEqual(
            guard_proper_noun_edits("Stop Kinoa now!", "Stop Killua now!"),
            "Stop Killua now!",
        )

    def test_build_ass_styles(self):
        no_signs = build_ass_styles(include_signs=False)
        self.assertEqual(len(no_signs), 1)
        self.assertTrue(no_signs[0].startswith("Style: Default,"))
        self.assertFalse(any("Style: Signs" in s for s in no_signs))

        with_signs = build_ass_styles(include_signs=True)
        self.assertEqual(len(with_signs), 2)
        self.assertTrue(with_signs[1].startswith("Style: Signs,"))

    def test_health_and_auth_and_ssrf(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok", "version": "1.0"})

        # Missing/invalid X-Mica-Key -> 401
        fake_sha = "a" * 64
        self.assertEqual(self.client.get(f"/api/v1/cache/{fake_sha}").status_code, 401)
        self.assertEqual(
            self.client.get(f"/api/v1/cache/{fake_sha}", headers={"X-Mica-Key": "wrong"}).status_code,
            401,
        )

        # Valid token passes auth
        r_ok = self.client.get(
            f"/api/v1/cache/{fake_sha}",
            headers={"X-Mica-Key": "test-secret-token"},
        )
        self.assertEqual(r_ok.status_code, 200)

        # SSRF private/link-local URLs rejected with 400
        for bad_url in ("http://127.0.0.1/test.mp4", "http://169.254.169.254/latest"):
            r_bad = self.client.post(
                "/api/v1/jobs/url",
                json={"stream_url": bad_url, "filename": "test.mp4"},
                headers={"X-Mica-Key": "test-secret-token"},
            )
            self.assertEqual(r_bad.status_code, 400, bad_url)


if __name__ == "__main__":
    unittest.main()
