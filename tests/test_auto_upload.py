"""Tests for the Drive watcher's sidecar path handling."""
from __future__ import annotations

import unittest
from pathlib import Path

from auto_upload_to_drive import (chapter_timing_path, remote_chapter_timing_path,
                                  remote_path)


class AutoUploadPathTests(unittest.TestCase):
    def test_local_sidecar_uses_mp3_stem(self):
        self.assertEqual(
            chapter_timing_path(Path("runs/book/My Book.mp3")),
            Path("runs/book/My Book.chapters.txt"),
        )

    def test_remote_sidecar_uses_mp3_stem(self):
        self.assertEqual(
            remote_chapter_timing_path(
                "maihaidanga6:Audiobooks/My Book.mp3"),
            "maihaidanga6:Audiobooks/My Book.chapters.txt",
        )
        self.assertEqual(
            remote_chapter_timing_path(
                "maihaidanga6:Audiobooks/My Book.MP3"),
            "maihaidanga6:Audiobooks/My Book.chapters.txt",
        )

    def test_remote_name_comes_from_job(self):
        self.assertEqual(
            remote_path(
                {"remote": "maihaidanga6:Audiobooks"},
                {"workspace": "runs/foo", "remote_name": "Title.mp3"},
            ),
            "maihaidanga6:Audiobooks/Title.mp3",
        )


if __name__ == "__main__":
    unittest.main()
