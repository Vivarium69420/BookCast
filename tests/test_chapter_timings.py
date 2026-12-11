"""Tests for the chapter start/end timing sidecar."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from btlib.audio import (chapter_display_title, chapter_timing_lines,
                         format_timestamp, write_chapter_timings)


class ChapterTimingTests(unittest.TestCase):
    def test_timestamp_keeps_hours_beyond_a_day(self):
        self.assertEqual(format_timestamp(0), "00:00:00")
        self.assertEqual(format_timestamp(3661.7), "01:01:02")
        self.assertEqual(format_timestamp(90000), "25:00:00")

    def test_generic_chapter_title_is_omitted(self):
        self.assertEqual(
            chapter_display_title("Chapter 6", "Just body text.", 1),
            "",
        )

    def test_heading_is_lifted_from_chapter_text(self):
        self.assertEqual(
            chapter_display_title(
                "Chapter 6",
                "PART ONE\n\nUNDERGROUND\n\nI*\n\nI am a sick man...",
                1,
            ),
            "PART ONE UNDERGROUND",
        )
        self.assertEqual(
            chapter_display_title(
                "Chapter 5",
                "PREFACE TO\nTHE 1992 EDITION\n\nT\nHIS BOOK...",
                1,
            ),
            "PREFACE TO THE 1992 EDITION",
        )

    def test_timing_lines_include_gap_before_next_chapter(self):
        entries = [
            {"title": "Chapter 1", "text": "Body.", "duration": 10.0},
            {"title": "Chapter 2", "text": "Body.", "duration": 20.0},
        ]
        self.assertEqual(
            chapter_timing_lines(entries, 1000),
            [
                "Chapter 1 - 00:00:00 ~ 00:00:10",
                "Chapter 2 - 00:00:11 ~ 00:00:31",
            ],
        )

    def test_write_timing_file_with_checked_durations(self):
        entries = [
            {"title": "Chapter 1", "text": "Body.", "audio": "a.mp3"},
            {
                "title": "Chapter 5",
                "text": "PREFACE TO\nTHE 1992 EDITION\n\nT\nHIS BOOK...",
                "audio": "b.mp3",
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "book.chapters.txt"
            with patch("btlib.audio.probe_duration", side_effect=[10.0, 20.0]):
                write_chapter_timings(entries, out, 1000)
            self.assertEqual(
                out.read_text(encoding="utf-8").splitlines(),
                [
                    "Chapter 1 - 00:00:00 ~ 00:00:10",
                    "Chapter 2 - PREFACE TO THE 1992 EDITION - "
                    "00:00:11 ~ 00:00:31",
                ],
            )


if __name__ == "__main__":
    unittest.main()
