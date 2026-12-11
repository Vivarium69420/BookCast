"""Regression tests for the cast preflight audit.

Run with:

    ./.venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from btlib.models import Book, Chapter
from cast_qa import _DIRECT_NARRATOR_RE, _context_paragraphs, audit
from btlib.extract import split_dialogue_narration


def _book(text: str) -> Book:
    return Book(title="Test", chapters=[Chapter(title="Chapter 1", text=text)])


def _cast(assignments: dict[int, str]) -> dict:
    return {
        "characters": [
            {"id": "narrator", "name": "Narrator (I)", "aliases": [],
             "gender": "male", "narrator": True, "line_count": 0},
            {"id": "c1", "name": "Carver", "aliases": ["Carver"],
             "gender": "male", "narrator": False, "line_count": 1},
            {"id": "c2", "name": "Ava", "aliases": ["Ava"],
             "gender": "female", "narrator": False, "line_count": 1},
            {"id": "c3", "name": "Mary Beth", "aliases": ["Mary Beth", "Mary"],
             "gender": "female", "narrator": False, "line_count": 1},
            {"id": "c4", "name": "Jenny", "aliases": ["Jenny"],
             "gender": "female", "narrator": False, "line_count": 1},
        ],
        "attribution": {
            "1": [{"seg_idx": i, "character_id": cid}
                  for i, cid in assignments.items()],
        },
    }


class CastQATests(unittest.TestCase):
    def test_direct_narrator_speech_tag_is_high(self):
        findings = audit(
            _book("“I know, I know. It’s Saturday.”\n\nI said, wiping the counter."),
            _cast({0: "c3"}),
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].confidence, "high")
        self.assertEqual(findings[0].suggested, "narrator")

    def test_reported_action_is_not_a_direct_speech_tag(self):
        self.assertIsNone(_DIRECT_NARRATOR_RE.search("I called her on Saturdays."))
        self.assertIsNone(_DIRECT_NARRATOR_RE.search("I told him about August."))
        findings = audit(
            _book("“I know, I know. It’s Saturday.”\n\n"
                  "I called her on Saturdays, every week."),
            _cast({0: "c3"}),
        )
        self.assertEqual(findings, [])

    def test_name_tag_contradiction_is_high(self):
        findings = audit(
            _book("“You’re going to be fine.”\n\nJenny said."),
            _cast({0: "c3"}),
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].confidence, "high")
        self.assertEqual(findings[0].suggested, "c4")

    def test_pronoun_gender_conflict_is_medium(self):
        findings = audit(
            _book("“I’m fine.”\n\nShe said."),
            _cast({0: "c1"}),
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].confidence, "medium")
        self.assertEqual(findings[0].reason, "pronoun gender is female")

    def test_pronoun_with_one_local_name_suggests_that_character(self):
        findings = audit(
            _book("“I’m fine.”\n\nAva smiled as she said it."),
            _cast({0: "narrator"}),
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].confidence, "medium")
        self.assertEqual(findings[0].suggested, "c2")

    def test_narrator_tag_on_narrator_line_is_clean(self):
        findings = audit(
            _book("“I’m fine.”\n\nI said, smiling."),
            _cast({0: "narrator"}),
        )
        self.assertEqual(findings, [])

    def test_narrator_can_have_a_generated_character_id(self):
        cast = _cast({0: "c1"})
        cast["characters"][0] = {
            "id": "c1", "name": "Narrator (I)", "aliases": [],
            "gender": "male", "narrator": True, "line_count": 1,
        }
        findings = audit(
            _book("“I’m fine.”\n\nI said, smiling."),
            cast,
        )
        self.assertEqual(findings, [])

    def test_relative_clause_contains_i_said_is_not_a_tag(self):
        findings = audit(
            _book("“I’m fine.”\n\nI refrained from saying a word, knowing "
                  "anything I said would only make things worse."),
            _cast({0: "c3"}),
        )
        self.assertFalse(any(f.confidence in ("high", "medium")
                             for f in findings))

    def test_reaction_verb_is_not_a_name_speech_tag(self):
        findings = audit(
            _book("“I’m fine.”\n\nAva sighed."),
            _cast({0: "narrator"}),
        )
        self.assertFalse(any(f.confidence == "high" for f in findings))

    def test_late_name_in_after_sentence_is_not_a_post_quote_tag(self):
        findings = audit(
            _book("“No idea.”\n\nThe three of us searched the house until "
                  "Elliot called out from the third floor."),
            _cast({0: "narrator"}),
        )
        self.assertFalse(any(f.confidence == "high" for f in findings))

    def test_complete_tag_before_quote_does_not_tag_next_quote(self):
        # "I said." follows the previous quote; it is not a lead-in to the
        # next speaker's reply.  This was the Chapter 6 "I called her on
        # Saturdays" false positive in a different form.
        findings = audit(
            _book("“I’m fine.”\n\nI said.\n\n“Come in.”"),
            _cast({0: "narrator", 2: "c3"}),
        )
        self.assertEqual(findings, [])

    def test_trailing_comma_after_quote_does_not_tag_current_quote(self):
        # "I said," ends with a comma, so it introduces the *next* quote,
        # not the quote it follows.
        findings = audit(
            _book("“I’m fine.”\n\nI said, “Come in.”"),
            _cast({0: "c3"}),
        )
        self.assertEqual(findings, [])

    def test_cli_requires_multi_voice(self):
        root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, str(root / "book_to_audio.py"), "--qa-cast"],
            cwd=root, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--qa-cast requires --multi-voice", result.stderr)

    def test_context_skips_blank_paragraphs(self):
        segments = split_dialogue_narration(
            "“I’m fine.”\n\n\nShe said.")  # leading blank paragraph
        context = _context_paragraphs(segments, 0)
        self.assertEqual(len(context), 1)
        self.assertEqual(context[0][1], "She said.")


if __name__ == "__main__":
    unittest.main()
