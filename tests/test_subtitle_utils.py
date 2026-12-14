"""Unit tests for subtitle formatting, timing rules, language detection, and ASS/SRT/VTT generation."""

import os
import tempfile
import unittest

from srm_bot.subtitle_utils import (
    SegmentItem,
    WordItem,
    apply_timing_rules,
    create_balanced_blocks,
    detect_subtitle_language,
    format_ass_timestamp,
    format_srt_timestamp,
    format_vtt_timestamp,
    parse_ass,
    parse_srt,
    parse_srt_text,
    parse_vtt,
    write_ass_file,
    write_srt_file,
    write_vtt_file,
)


class TestSubtitleUtils(unittest.TestCase):
    def test_timestamps(self):
        self.assertEqual(format_ass_timestamp(3661.25), "1:01:01.25")
        self.assertEqual(format_srt_timestamp(3661.256), "01:01:01,256")
        self.assertEqual(format_vtt_timestamp(3661.256), "01:01:01.256")
        self.assertEqual(format_ass_timestamp(-1.0), "0:00:00.00")

    def test_oversized_word_and_blocks(self):
        long_word = "supercalifragilisticexpialidociousandmorecharacters"
        seg = SegmentItem(
            text=long_word,
            start=1.0,
            end=3.0,
            words=[WordItem(long_word, 1.0, 3.0)],
        )
        blocks = create_balanced_blocks([seg], max_chars_per_line=38)
        self.assertGreaterEqual(len(blocks), 1)
        for _, _, text in blocks:
            for line in text.split("\\N"):
                self.assertLessEqual(len(line), 38)

    def test_timing_rules_gap_and_bounds(self):
        raw = [
            (1.0, 1.2, "Hi"),
            (1.4, 15.0, "This is a very long duration subtitle block."),
        ]
        timed = apply_timing_rules(raw)
        self.assertEqual(len(timed), 2)
        self.assertLessEqual(timed[0][1], timed[1][0])
        self.assertLessEqual(timed[1][1] - timed[1][0], 7.0 + 1e-6)

    def test_timing_rules_no_overlap_on_tight_cues(self):
        raw = [
            (1.0, 1.1, "First"),
            (1.2, 2.0, "Second"),
        ]
        timed = apply_timing_rules(raw)
        self.assertLess(timed[0][1], timed[1][0])

    def test_flexible_srt_and_vtt_parsing(self):
        vtt_sample = (
            "WEBVTT\n\n"
            "00:01.50 --> 00:03.250\n"
            "<i>Hello</i> from WebVTT!\n\n"
            "NOTE skip this comment\n\n"
            "00:00:04.000 --> 00:00:06.500\n"
            "Second cue\n"
        )
        cues = parse_srt_text(vtt_sample)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0][0], 1.5, places=2)
        self.assertAlmostEqual(cues[0][1], 3.25, places=2)
        self.assertEqual(cues[0][2], "Hello from WebVTT!")

        # ASS vector drawing commands should be filtered out
        drawing_srt = "1\n00:00:01,000 --> 00:00:02,000\nm 36 38 b 36 50 30 55 23 57 l 16 59\n\n"
        self.assertEqual(parse_srt_text(drawing_srt), [])

    def test_script_language_detection(self):
        self.assertEqual(detect_subtitle_language("வணக்கம் நண்பர்களே"), "ta")
        self.assertEqual(detect_subtitle_language("こんにちは世界"), "ja")
        self.assertEqual(detect_subtitle_language("안녕하세요"), "ko")
        self.assertEqual(detect_subtitle_language("नमस्ते दुनिया"), "hi")

    def test_watermark_always_included(self):
        with tempfile.TemporaryDirectory() as tmp:
            early_path = os.path.join(tmp, "early.srt")
            late_path = os.path.join(tmp, "late.srt")

            write_srt_file([(0.5, 2.5, "Immediate line")], early_path, watermark=True)
            early_cues = parse_srt(early_path)
            self.assertEqual(len(early_cues), 3)
            self.assertEqual(early_cues[0][2], "The_Shadow_Society")
            self.assertEqual(early_cues[-1][2], "SRIRAM007")

            write_srt_file([(8.0, 10.0, "Later line")], late_path, watermark=True)
            late_cues = parse_srt(late_path)
            self.assertEqual(len(late_cues), 3)
            self.assertEqual(late_cues[0][2], "The_Shadow_Society")
            self.assertEqual(late_cues[-1][2], "SRIRAM007")

    def test_write_and_parse_roundtrip(self):
        blocks = [(1.0, 3.0, "Hello world\\NSecond line")]
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = os.path.join(tmp, "test.srt")
            ass_path = os.path.join(tmp, "test.ass")
            vtt_path = os.path.join(tmp, "test.vtt")

            write_srt_file(blocks, srt_path, watermark=False)
            parsed_srt = parse_srt(srt_path)
            self.assertEqual(len(parsed_srt), 1)
            self.assertEqual(parsed_srt[0][2], "Hello world Second line")

            write_ass_file(blocks, ass_path)
            parsed_ass = parse_ass(ass_path)
            self.assertEqual(len(parsed_ass), 1)
            self.assertEqual(parsed_ass[0][2], "Hello world Second line")

            write_vtt_file(blocks, vtt_path)
            parsed_vtt = parse_vtt(vtt_path)
            self.assertEqual(len(parsed_vtt), 1)
            self.assertEqual(parsed_vtt[0][2], "Hello world Second line")


if __name__ == "__main__":
    unittest.main()
