"""Unit tests for Deepgram diarization telemetry, boundary guards, and Netflix QC."""

import os
import tempfile
import unittest

from srm_bot.asr_engine import _summarize_diarization
from srm_bot.media_utils import get_sign_scan_timestamps, is_valid_sign_frame
from srm_bot.qc_audit import audit_ass_cues, format_audit_comment
from srm_bot.subtitle_utils import (
    _CREDIT_SIGN_RE,
    WordItem,
    _normalize_dual_speaker,
    _sanitize_ass_text,
    borrow_lead_in_and_snap_starts,
    format_speaker_turns,
    is_echo_duplicate,
    protect_cue_boundaries,
    repair_orphan_splits,
    sanitize_after_gemini,
    write_ass_file,
)


class TestDeepgramQC(unittest.TestCase):
    def test_summarize_diarization(self):
        words = [
            WordItem("Hello", 0.0, 0.3, speaker=0),
            WordItem("there.", 0.3, 0.6, speaker=0),
            WordItem("Hi!", 0.7, 1.0, speaker=1),
            WordItem("Okay.", 1.1, 1.4, speaker=0),
        ]
        spk, turns = _summarize_diarization(words)
        self.assertEqual(spk, 2)
        self.assertEqual(turns, 2)

    def test_protect_cue_boundaries_honorific_and_shut_up(self):
        b1 = [WordItem("First", 0.0, 0.2), WordItem("things", 0.2, 0.4), WordItem("Ms.", 0.4, 0.6)]
        b2 = [WordItem("Palm.", 0.65, 0.9), WordItem("Yes.", 0.95, 1.2)]
        res = protect_cue_boundaries([b1, b2])
        self.assertEqual([w.word for w in res[0]], ["First", "things"])
        self.assertEqual([w.word for w in res[1]], ["Ms.", "Palm.", "Yes."])

        s1 = [WordItem("Hey", 0.0, 0.2), WordItem("Shut", 0.2, 0.4)]
        s2 = [WordItem("up!", 0.45, 0.7)]
        res2 = protect_cue_boundaries([s1, s2])
        self.assertEqual([w.word for w in res2[0]], ["Hey"])
        self.assertEqual([w.word for w in res2[1]], ["Shut", "up!"])

    def test_format_speaker_turns_hyphen_vs_split(self):
        rapid = [
            WordItem("Are", 0.0, 0.2, speaker=0),
            WordItem("you", 0.2, 0.4, speaker=0),
            WordItem("sure?", 0.4, 0.6, speaker=0),
            WordItem("Yeah.", 0.75, 1.0, speaker=1),
        ]
        cues_rapid = format_speaker_turns(rapid, hard_split_pause=0.35)
        self.assertEqual(len(cues_rapid), 1)
        self.assertEqual(cues_rapid[0][2], "- Are you sure?\\N- Yeah.")

        paused = [
            WordItem("Wait.", 0.0, 0.3, speaker=0),
            WordItem("Yes.", 0.85, 1.2, speaker=1),
        ]
        cues_paused = format_speaker_turns(paused, hard_split_pause=0.35)
        self.assertEqual(len(cues_paused), 2)
        self.assertEqual(cues_paused[0][2], "Wait.")
        self.assertEqual(cues_paused[1][2], "Yes.")

    def test_orphan_repair_and_lead_in_and_audit(self):
        merged = repair_orphan_splits([(0.0, 1.0, "I'm"), (1.4, 3.0, "not going to die.")])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0][2], "I'm not going to die.")

        dotted = repair_orphan_splits([(0.0, 0.5, "Did"), (5.0, 6.5, "something happen?")])
        self.assertEqual(len(dotted), 2)
        self.assertEqual(dotted[0][2], "Did...")

        snapped = borrow_lead_in_and_snap_starts([(0.90, 2.50, "Hello there friend.")], [1.0])
        self.assertEqual(snapped[0][0], 1.0)

        au = audit_ass_cues(snapped)
        self.assertEqual(au["layout_pct"], 100.0)
        self.assertEqual(au["cps_pct"], 100.0)
        self.assertIn("QC: Layout 100.0%", format_audit_comment(au))

    def test_credit_wall_rejection_and_italics_signs_ass(self):
        credit_wall = [[[10, i * 30], [100, i * 30], [100, i * 30 + 20], [10, i * 30 + 20]] for i in range(6)]
        self.assertFalse(is_valid_sign_frame(credit_wall, frame_h=360))

        title_card = [[[20, 40], [160, 40], [160, 70], [20, 70]]]
        self.assertTrue(is_valid_sign_frame(title_card, frame_h=360))

        ital_cues = [(0.0, 2.0, "{\\i1}Killua prepares for a fight.{\\i0}")]
        au_ital = audit_ass_cues(ital_cues)
        self.assertEqual(au_ital["cps_pct"], 100.0)

        p = os.path.join(tempfile.gettempdir(), "test_sprint_b.ass")
        try:
            write_ass_file(ital_cues, p, sign_blocks=[(1.0, 3.0, "Tri-Orb Hotel")])
            with open(p, encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("Style: Signs,", txt)
            self.assertIn("{\\i1}Killua prepares for a fight.{\\i0}", txt)
            self.assertIn("Dialogue: 1,0:00:01.00,0:00:03.00,Signs,,0,0,0,,Tri-Orb Hotel", txt)
            self.assertEqual(_sanitize_ass_text("{\\i1}Lock your doors.{\\i1}"), "{\\i1}Lock your doors.{\\i0}")
            self.assertEqual(_sanitize_ass_text("{\\i1}Lock your doors."), "{\\i1}Lock your doors.{\\i0}")
            self.assertEqual(_sanitize_ass_text("{\\i1}(\\q1)It's Knuckle.{\\i0}"), "{\\i1}It's Knuckle.{\\i0}")
            self.assertEqual(_sanitize_ass_text("{\\i1}{\\q1}Hello?{\\i0}"), "{\\i1}Hello?{\\i0}")
            self.assertEqual(
                _normalize_dual_speaker("Where is he? -Captain, above you!"),
                "- Where is he?\\N- Captain, above you!",
            )
            scans = get_sign_scan_timestamps([10.0, 25.0, 100.0, 110.0], video_dur=200.0)
            self.assertFalse(any(x[0] < 85.0 for x in scans))
            self.assertEqual(scans[0][0], 90.0)
            post_op = [x for x in scans if 90.0 <= x[0] < 140.0 and x[2] == 6]
            self.assertTrue(len(post_op) >= 24)
            self.assertTrue(bool(_CREDIT_SIGN_RE.match("Animation Production: Madhouse")))
            self.assertFalse(bool(_CREDIT_SIGN_RE.match("Friend × and × Departure")))
            self.assertTrue(is_echo_duplicate("Look, we have to call Knuckle", "Call Knuckle to change our spot") is False)
            self.assertTrue(is_echo_duplicate("She's gonna stab you in the back!", "She's gonna stab you in the back."))
            san = sanitize_after_gemini([(0.0, 2.0, "chimera ants are strong.")], ["Chimera Ants"])
            self.assertEqual(san[0][2], "Chimera Ants are strong.")
        finally:
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    unittest.main()
