"""Unit tests for subtitle formatting, timing rules, and ASS/SRT generation."""

import os
import tempfile
import unittest

from srm_bot.subtitle_utils import (
    SegmentItem,
    WordItem,
    apply_timing_rules,
    create_balanced_blocks,
    format_ass_timestamp,
    format_srt_timestamp,
    parse_ass,
    parse_srt,
    write_ass_file,
    write_srt_file,
)


class TestSubtitleUtils(unittest.TestCase):
    def test_timestamps(self):
        self.assertEqual(format_ass_timestamp(3661.25), "1:01:01.25")
        self.assertEqual(format_srt_timestamp(3661.256), "01:01:01,256")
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
        # Inter-block gap enforced
        self.assertLessEqual(timed[0][1], timed[1][0])
        # Max duration enforced (7.0s)
        self.assertLessEqual(timed[1][1] - timed[1][0], 7.0 + 1e-6)

    def test_write_and_parse_roundtrip(self):
        blocks = [(1.0, 3.0, "Hello world\\NSecond line")]
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = os.path.join(tmp, "test.srt")
            ass_path = os.path.join(tmp, "test.ass")

            write_srt_file(blocks, srt_path, watermark=False)
            parsed_srt = parse_srt(srt_path)
            self.assertEqual(len(parsed_srt), 1)
            self.assertEqual(parsed_srt[0][2], "Hello world Second line")

            write_ass_file(blocks, ass_path)
            parsed_ass = parse_ass(ass_path)
            self.assertEqual(len(parsed_ass), 1)
            self.assertEqual(parsed_ass[0][2], "Hello world Second line")


if __name__ == "__main__":
    unittest.main()
