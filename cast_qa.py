#!/usr/bin/env python3
"""Preflight audit for multi-voice speaker attribution.

The scene engine is good at turn-taking, but a pronoun or a missed speech verb
can still put a character's line on the narrator (or on the wrong character).
This script reads a cast file and the source book, then reports dialogue lines
whose adjacent narration points at a different speaker.

It never edits the cast. Run it before rendering:

    python cast_qa.py "books/My Book.epub" --cast-file runs/my-book/cast.json

Exit status is 1 when a finding at or above ``--fail-on`` is present
(default: ``high``), so a render script can stop before producing bad audio.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

from btlib import cast as base
from btlib.extract import extract_epub, split_dialogue_narration


@dataclass
class Finding:
    chapter: int
    chapter_title: str
    seg_idx: int
    quote: str
    assigned: str
    suggested: Optional[str]
    confidence: str
    reason: str
    snippet: str


def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


class CastIndex:
    """Resolve raw names and tokens to cast character ids."""

    def __init__(self, cast: dict):
        self.by_id = {c["id"]: c for c in cast.get("characters", [])}
        self.alias_map: dict[str, str] = {}
        self.token_map: dict[str, Optional[str]] = {}
        for c in self.by_id.values():
            cid = c["id"]
            if cid == "narrator":
                continue
            aliases = [c.get("name", "")] + list(c.get("aliases") or [])
            for alias in aliases:
                if not alias:
                    continue
                self.alias_map.setdefault(_norm(alias), cid)
                for tok in base._name_tokens(alias):
                    tok = tok.lower()
                    if len(tok) < 2:
                        continue
                    prev = self.token_map.get(tok)
                    if prev is None and tok in self.token_map:
                        continue  # already ambiguous
                    if prev and prev != cid:
                        self.token_map[tok] = None
                    else:
                        self.token_map[tok] = cid

    def resolve(self, raw: Optional[str]) -> Optional[str]:
        if not raw:
            return None
        key = _norm(raw)
        if key in self.alias_map:
            return self.alias_map[key]
        toks = [t for t in re.findall(r"[A-Za-z]+", raw)
                if t.lower() not in base._HONORIFICS_LOWER]
        if not toks:
            return None
        key = _norm(" ".join(toks))
        if key in self.alias_map:
            return self.alias_map[key]
        return self.token_map.get(toks[-1].lower())

    def gender(self, cid: Optional[str]) -> Optional[str]:
        return (self.by_id.get(cid or "") or {}).get("gender")


def _context_paragraphs(segments: list[tuple], seg_idx: int):
    """The first/last non-empty paragraph around a quote, not a 160-char clip.

    ``split_dialogue_narration`` keeps the blank lines around a quote in the
    adjacent narration segment, so the raw first/last split can be empty.
    """
    out = []
    if seg_idx + 1 < len(segments) and segments[seg_idx + 1][0] == "narration":
        after = [p.strip() for p in re.split(
            r"\n[ \t]*\n", segments[seg_idx + 1][1]) if p.strip()]
        if after:
            out.append((seg_idx + 1, after[0], False))
    if seg_idx - 1 >= 0 and segments[seg_idx - 1][0] == "narration":
        before = [p.strip() for p in re.split(
            r"\n[ \t]*\n", segments[seg_idx - 1][1]) if p.strip()]
        if before:
            out.append((seg_idx - 1, before[-1], True))
    return out


def _nearest_sentence(snippet: str, before: bool) -> str:
    parts = [p.strip() for p in base._SENT_SPLIT_RE.split(snippet.strip()) if p.strip()]
    if not parts:
        return ""
    return parts[-1] if before else parts[0]


_LEAD_IN_END = (",", "—", "–", "-", ":", ";", "...")


def _is_lead_in(sentence: str) -> bool:
    """True when narration trails off into the quote ("..., Jenny said,").

    A complete sentence after a quote (``I said.``) tags the *previous* line;
    a complete sentence before a quote (``I asked.``) tags the *previous* line
    too.  Using punctuation to decide direction removes the most common false
    positive in first-person novels.
    """
    return sentence.rstrip().endswith(_LEAD_IN_END)


_QA_NAME_VERB_SET = {
    # Conservative: a name tag must contain a genuine speech verb.  Reaction
    # verbs ("Ava sighed", "Elliot laughed") are not speaker tags.
    "said", "says", "say", "asked", "asks", "ask", "replied", "replies",
    "reply", "answered", "answers", "answer", "whispered", "whispers",
    "shouted", "shouts", "muttered", "mutters", "murmured", "murmurs",
    "yelled", "yells", "called", "calls", "cried", "cries", "exclaimed",
    "exclaims", "explained", "explains", "admitted", "admits", "confessed",
    "confesses", "insisted", "insists", "suggested", "suggests", "warned",
    "warns", "stammered", "stammers", "pleaded", "pleads", "begged", "begs",
    "added", "adds", "continued", "continues", "began", "begins",
    "responded", "responds", "announced", "announces", "declared",
    "declares", "demanded", "demands", "observed", "observes", "remarked",
    "remarks", "snapped", "snaps", "grumbled", "grumbles", "mumbled",
    "mumbles", "teased", "teases", "joked", "jokes", "agreed", "agrees",
    "told", "tells", "repeated", "repeats", "interrupted", "interrupts",
}


def _iter_name_tags(text: str):
    for m in _QA_TAG_RE.finditer(text):
        verb = (m.group("verb1") or m.group("verb2") or "").lower()
        if verb not in _QA_NAME_VERB_SET:
            continue
        name = (m.group("name1") or m.group("name2") or "").strip()
        if m.group("name2") and base._SUBJECT_BEFORE_VERB_RE.search(text[:m.start()]):
            continue
        name = base._strip_interjection(name)
        if name and base._valid_name(name):
            yield name, m.start()


def _name_tag(sentence: str, before: bool) -> Optional[tuple[str, int]]:
    tags = list(_iter_name_tags(sentence))
    if not tags:
        return None
    return tags[-1] if before else tags[0]


_SPEECH_VERB_RE = "|".join(
    re.escape(v) for v in sorted(base._SPEECH_VERB_SET, key=len, reverse=True))
_EXTRA_SPEECH_VERBS = (
    "elaborated|ventured|volunteered|articulated|informed|recalled|"
    "admonished|argued|chastised|upbraided|interjected|"
    "went on|carried on|spoke up|chimed in"
)

_QA_TAG_RE = re.compile(
    rf'(?P<name1>{base._NAME})\s+(?P<verb1>{base._VERBS}|{_EXTRA_SPEECH_VERBS})\b'
    rf'|\b(?P<verb2>{base._VERBS}|{_EXTRA_SPEECH_VERBS})\s+(?P<name2>{base._NAME})'
)


_PRONOUN_SPEECH_RE = re.compile(
    rf"\b(he|she)\b[^.!?]{{0,80}}?\b(?:{_SPEECH_VERB_RE}|{_EXTRA_SPEECH_VERBS})\b",
    re.IGNORECASE)


def _pronoun_tag(sentence: str) -> Optional[tuple[str, int]]:
    # Allow adverbs between the pronoun and the speech verb:
    # "she breathlessly pleaded", "he quietly added".
    m = _PRONOUN_SPEECH_RE.search(sentence)
    if not m:
        return None
    return ("female" if m.group(1).lower() == "she" else "male"), m.start()


def _pronoun_gender(sentence: str) -> Optional[str]:
    tag = _pronoun_tag(sentence)
    return tag[0] if tag else None


# Conservative direct-speech tags for QA.  Broad engine verbs such as
# "began" and "continued" are excellent attribution clues but make poor audit
# evidence ("I began to clean up" is not a speech tag).
_DIRECT_NARRATOR_RE = re.compile(
    # "called" and "told" are deliberately absent: "I called her on Saturdays"
    # and "I told him in August" are reported actions, not direct speech tags.
    r"\bI\s+(?:said|asked|replied|whispered|shouted|muttered|answered|"
    r"explained|admitted|confessed|insisted|suggested|warned|yelled|"
    r"murmured|stammered|pleaded|begged)\b"
    r"|\b(?:said|asked|replied|whispered|shouted|muttered|answered|explained|"
    r"admitted|confessed|insisted|suggested|warned|yelled|murmured|"
    r"stammered|pleaded|begged)\s+I\b",
    re.IGNORECASE)


_RELATIVE_BEFORE_I_RE = re.compile(
    r"\b(?:anything|everything|nothing|something|what|that|all)\s+$",
    re.IGNORECASE)


def _last_clause_start(sentence: str) -> int:
    # Ignore a trailing comma/dash: it introduces the quote, not a new clause.
    trimmed = sentence.rstrip(" \t\n,;—")
    return max(trimmed.rfind(","), trimmed.rfind(";"), trimmed.rfind("—")) + 1


def _local_names(sentence: str, index: CastIndex, gender: str) -> list[str]:
    found: list[str] = []
    for raw in base.BARE_NAME_RE.findall(sentence):
        if not base._valid_name(raw):
            continue
        cid = index.resolve(raw)
        if cid and index.gender(cid) == gender and cid not in found:
            found.append(cid)
    return found


_REPORTED_ACTION_RE = re.compile(
    r"\bI\s+(?:called|told|phoned|texted|emailed|messaged|contacted|wrote)\b",
    re.IGNORECASE)


def _first_person_action(sentence: str) -> bool:
    # "I held it toward Jenny." / "I did my best..." / "I said..."
    # "I called her on Saturdays" reports an action; it is not a beat that
    # introduces the adjacent quote, so it must not make the quote suspicious.
    if _REPORTED_ACTION_RE.search(sentence):
        return False
    return bool(re.search(r"\bI\s+[a-z]+", sentence))


def _valid_narrator_tag(sentence: str, token_map: dict) -> bool:
    """Reject 'I' in a sentence whose subject is a named character."""
    first = re.match(r"([A-Z][a-z]+)\b", sentence.strip())
    return not (first and first.group(1).lower() in token_map)


def _narrator_id(cast: dict) -> str:
    for c in cast.get("characters", []):
        if c.get("narrator"):
            return str(c.get("id") or "narrator")
    return "narrator"


def audit_chapter(book, cast: dict, chapter_num: int, index: CastIndex,
                  narrator_id: str = "narrator") -> list[Finding]:
    chapter = book.chapters[chapter_num - 1]
    segs = split_dialogue_narration(chapter.text)
    attr = {e["seg_idx"]: e["character_id"]
            for e in (cast.get("attribution") or {}).get(str(chapter_num), [])}
    findings: list[Finding] = []

    for seg_idx, (kind, quote) in enumerate(segs):
        if kind != "dialogue":
            continue
        assigned = attr.get(seg_idx)
        if not assigned:
            continue
        snippets = _context_paragraphs(segs, seg_idx)
        finding: Optional[Finding] = None

        for _narr_idx, snippet, before in snippets:
            sentence = _nearest_sentence(snippet, before)
            if not sentence:
                continue
            # Direction matters: terminal punctuation means the sentence tags
            # the quote on its other side.  A comma/dash means it leads into
            # this quote.  This is the main guard against "...," I said.
            # being read as a tag for the next speaker's reply.
            if _is_lead_in(sentence) != before:
                continue

            # A tag in the first clause of narration *before* a quote usually
            # belongs to the previous quote ("(quote)," I said, trying...).
            # Only the last clause is treated as a lead-in to this quote.
            clause_start = _last_clause_start(sentence) if before else 0

            name_tag = _name_tag(sentence, before)
            # A post-quote tag normally starts the sentence ("Ava said.").
            # A name buried halfway through a long after-sentence is usually a
            # later mention ("...until Elliot called out from upstairs.").
            if name_tag and not before and name_tag[1] > 20:
                name_tag = None
            if name_tag and name_tag[1] >= clause_start:
                raw, _pos = name_tag
                cid = index.resolve(raw)
                if cid and cid != assigned:
                    finding = Finding(
                        chapter_num, chapter.title, seg_idx, quote, assigned, cid,
                        "high", f"name tag: {raw}", sentence)
                break

            narrator_match = _DIRECT_NARRATOR_RE.search(sentence)
            if (narrator_match and narrator_match.start() >= clause_start
                    and not _RELATIVE_BEFORE_I_RE.search(
                        sentence[:narrator_match.start()])
                    and _valid_narrator_tag(sentence, index.token_map)):
                if assigned != narrator_id:
                    finding = Finding(
                        chapter_num, chapter.title, seg_idx, quote, assigned,
                        narrator_id, "high", "first-person speech tag", sentence)
                break

            pronoun = _pronoun_tag(sentence)
            if pronoun and pronoun[1] >= clause_start:
                gender = pronoun[0]
                # A pronoun in the last sentence often refers to a name in the
                # sentence just before it ("I met Jenny ... as she pleaded").
                local = _local_names(snippet, index, gender)
                if len(local) == 1 and local[0] != assigned:
                    finding = Finding(
                        chapter_num, chapter.title, seg_idx, quote, assigned,
                        local[0], "medium", f"pronoun tag + local name ({gender})",
                        sentence)
                elif index.gender(assigned) not in (None, "", gender):
                    finding = Finding(
                        chapter_num, chapter.title, seg_idx, quote, assigned,
                        None, "medium", f"pronoun gender is {gender}", sentence)
                break

        if finding is None:
            # Softer review signal: a non-narrator line whose only nearby
            # narration is a first-person action, with no tag naming that
            # character.  This is where "I held it toward Jenny" followed by a
            # Carver line can otherwise land on the previous speaker.
            if assigned != narrator_id and snippets:
                for _narr_idx, snippet, before in snippets:
                    sentence = _nearest_sentence(snippet, before)
                    if _is_lead_in(sentence) != before:
                        continue
                    if (_first_person_action(sentence)
                            and not _name_tag(sentence, before)
                            and not _pronoun_gender(sentence)
                            and assigned not in _local_names(sentence, index, "female")
                            and assigned not in _local_names(sentence, index, "male")):
                        finding = Finding(
                            chapter_num, chapter.title, seg_idx, quote, assigned,
                            narrator_id, "review",
                            "first-person action, no tag for assigned speaker",
                            sentence)
                        break

        if finding is not None:
            findings.append(finding)
    return findings


def audit(book, cast: dict, chapters: Optional[Iterable[int]] = None) -> list[Finding]:
    index = CastIndex(cast)
    narrator_id = _narrator_id(cast)
    wanted = set(chapters) if chapters else None
    findings: list[Finding] = []
    for ch_num in range(1, len(book.chapters) + 1):
        if wanted and ch_num not in wanted:
            continue
        findings.extend(audit_chapter(book, cast, ch_num, index, narrator_id))
    return findings


def _assigned_name(cast: dict, cid: str) -> str:
    for c in cast.get("characters", []):
        if c["id"] == cid:
            return c.get("name", cid)
    return cid


def _print_findings(findings: list[Finding], cast: dict, limit: int = 80) -> None:
    if not findings:
        print("cast QA: no suspicious lines")
        return
    rank = {"high": 0, "medium": 1, "review": 2}
    findings = sorted(findings, key=lambda f: (rank.get(f.confidence, 3), f.chapter, f.seg_idx))
    counts: dict[str, int] = {}
    for f in findings:
        counts[f.confidence] = counts.get(f.confidence, 0) + 1
    print(f"cast QA: {len(findings)} suspicious line(s) "
          f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items()))})")
    for f in findings[:limit]:
        assigned = _assigned_name(cast, f.assigned)
        suggested = _assigned_name(cast, f.suggested) if f.suggested else "?"
        print(f"\n[{f.confidence}] ch{f.chapter} ({f.chapter_title}) seg {f.seg_idx:03d}")
        print(f"  assigned : {assigned}")
        print(f"  suggested: {suggested}  ({f.reason})")
        print(f"  quote    : {f.quote[:180]}")
        print(f"  context  : {f.snippet[:180]}")
    if len(findings) > limit:
        print(f"\n... {len(findings) - limit} more; use --json for the full list")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Source .epub/.pdf used for the cast")
    ap.add_argument("--cast-file", required=True, help="cast.json to audit")
    ap.add_argument("--chapter", type=int, action="append", dest="chapters",
                    help="Limit to one or more 1-based chapter numbers")
    ap.add_argument("--json", dest="json_path", help="Write the full report as JSON")
    ap.add_argument("--fail-on", choices=["high", "medium", "review", "none"],
                    default="high", help="Exit 1 at or above this confidence (default: high)")
    ap.add_argument("--limit", type=int, default=80, help="Maximum findings to print")
    args = ap.parse_args(argv)

    book = extract_epub(Path(args.input))
    cast = json.loads(Path(args.cast_file).read_text(encoding="utf-8"))
    findings = audit(book, cast, args.chapters)
    _print_findings(findings, cast, limit=args.limit)

    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"\nwrote {args.json_path}")

    if args.fail_on == "none":
        return 0
    rank = {"high": 0, "medium": 1, "review": 2}
    threshold = rank[args.fail_on]
    return 1 if any(rank.get(f.confidence, 3) <= threshold for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
