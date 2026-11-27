"""Taaltoets: grade answers with code, without AI and without interpretation.

- Correcting (task 1): the answer is compared word by word with `text_correct`. Every planted
  error is "fixed" (the span equals the correction), "left" (the error fragment is still in the
  answer) or "rewritten" (the span was rewritten differently; whether that is right is for the AI
  judge or a person). Everything that changes outside the error spans is an extra change; in an
  error-free text every change is overcorrection.
- Writing (task 2): length, required facts (`tasks.find_term`), form of address, English
  headings, markup codes (LaTeX) and numbers that appear nowhere in the brief. The last one is a
  signal for something invented (a deadline, an amount), not a verdict: the verdict and the
  forbidden promises are for the AI judge (step 4, docs/taaltoets.md).

Every outcome names the literal text it rests on, so every number can be traced back.
Dependencies: taaltoets.tasks.
"""

import difflib
import re
from dataclasses import dataclass
from typing import Literal

from .tasks import ErrorText, PlantedError, WritingTask, find_term, normalize

#: words of the je-form; in a u-text each of them is an error against the form of address
INFORMAL_FORMS = ("je", "jij", "jou", "jouw", "jullie")
#: words of the u-form; in a je-text each of them is an error against the form of address
FORMAL_FORMS = ("u", "uw")
#: English words that do not belong in a heading or salutation of a Dutch text
ENGLISH_HEADING_WORDS = (
    "subject",
    "dear",
    "hello",
    "regards",
    "sincerely",
    "summary",
    "overview",
    "itinerary",
    "day",
    "highlights",
    "included",
    "excluded",
    "inclusions",
    "exclusions",
    "price",
    "pricing",
    "note",
    "important",
    "confirmation",
)
#: a line of at most this many words without a final full stop counts as heading or salutation
HEADING_MAX_WORDS = 6
#: this many characters of context around a finding, so a person can find it in the text
CONTEXT_CHARS = 25
#: month names, so "14-3" does not count as an invented number when the brief says "14 maart"
MONTHS = (
    "januari",
    "februari",
    "maart",
    "april",
    "mei",
    "juni",
    "juli",
    "augustus",
    "september",
    "oktober",
    "november",
    "december",
)

Status = Literal["fixed", "left", "rewritten"]
_TOKEN = re.compile(r"\w+|[^\w\s]")
_LATEX = re.compile(r"\\[A-Za-z]+")
#: curly and straight quotes count as the same character: typography, not a language error
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


@dataclass(frozen=True)
class Fix:
    error: PlantedError
    status: Status
    #: what the answer has at that span
    answer: str


@dataclass(frozen=True)
class Change:
    #: fragment from text_correct ("" for something added)
    before: str
    #: what the answer has there ("" for something left out)
    after: str


@dataclass(frozen=True)
class CorrectionResult:
    id: str
    fixes: tuple[Fix, ...]
    extra: tuple[Change, ...]

    @property
    def fixed(self) -> int:
        return sum(f.status == "fixed" for f in self.fixes)


@dataclass(frozen=True)
class Finding:
    text: str
    context: str


@dataclass(frozen=True)
class WritingResult:
    id: str
    words: int
    max_words: int
    #: per required fact the term found, or None when it is missing
    facts: tuple[tuple[str, str | None], ...]
    wrong_form: tuple[Finding, ...]
    english_headings: tuple[Finding, ...]
    markup: tuple[Finding, ...]
    unknown_numbers: tuple[Finding, ...]

    @property
    def missing(self) -> list[str]:
        return [what for what, term in self.facts if term is None]

    @property
    def too_long(self) -> bool:
        return self.words > self.max_words


def _tokens(text: str) -> list[re.Match[str]]:
    return list(_TOKEN.finditer(text))


def _slice(text: str, toks: list[re.Match[str]], lo: int, hi: int) -> str:
    """Text from token lo to hi (exclusive), with the whitespace as it was."""
    if lo >= hi:
        return ""
    return text[toks[lo].start() : toks[hi - 1].end()]


def grade_correction(item: ErrorText, answer: str) -> CorrectionResult:
    ct, at = _tokens(item.text_correct), _tokens(answer)
    ops = difflib.SequenceMatcher(
        None,
        [t.group().translate(_QUOTES) for t in ct],
        [t.group().translate(_QUOTES) for t in at],
        autojunk=False,
    ).get_opcodes()
    # token range of every error span in text_correct
    spans = [
        (
            next(k for k, t in enumerate(ct) if t.end() > e.span[0]),
            next(k for k, t in enumerate(ct) if t.end() >= e.span[1]) + 1,
        )
        for e in item.errors
    ]

    def touches(lo: int, hi: int, i1: int, i2: int) -> bool:
        return (i1 < hi and i2 > lo) if i1 < i2 else lo < i1 < hi

    fixes: list[Fix] = []
    for e, (lo, hi) in zip(item.errors, spans, strict=True):
        j_lo, j_hi, touched = len(at), 0, False
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                a, b = max(i1, lo), min(i2, hi)
                if a < b:
                    j_lo, j_hi = min(j_lo, j1 + a - i1), max(j_hi, j1 + b - i1)
            elif touches(lo, hi, i1, i2):
                touched = True
                j_lo, j_hi = min(j_lo, j1), max(j_hi, j2)
        here = _slice(answer, at, j_lo, j_hi)
        if not touched:
            status: Status = "fixed"
        elif normalize(e.error) in normalize(answer):
            status = "left"
        else:
            status = "rewritten"
        fixes.append(Fix(e, status, here))

    extra = [
        Change(_slice(item.text_correct, ct, i1, i2), _slice(answer, at, j1, j2))
        for tag, i1, i2, j1, j2 in ops
        if tag != "equal" and not any(touches(lo, hi, i1, i2) for lo, hi in spans)
    ]
    return CorrectionResult(item.id, tuple(fixes), tuple(extra))


def _context(text: str, start: int, end: int) -> str:
    """About CONTEXT_CHARS characters around a finding, cut at whole words."""
    lo, hi = max(0, start - CONTEXT_CHARS), min(len(text), end + CONTEXT_CHARS)
    while lo > 0 and not text[lo - 1].isspace():
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1
    return re.sub(r"\s+", " ", text[lo:hi]).strip()


def _forms(text: str, wrong: tuple[str, ...]) -> list[Finding]:
    pat = re.compile(r"\b(" + "|".join(wrong) + r")\b", re.IGNORECASE)
    return [Finding(m.group(), _context(text, m.start(), m.end())) for m in pat.finditer(text)]


def _headings(text: str) -> list[Finding]:
    out: list[Finding] = []
    for line in text.splitlines():
        bare = line.strip().strip("#*_> ").strip()
        heading_like = line.lstrip().startswith(("#", "**")) or (
            0 < len(bare.split()) <= HEADING_MAX_WORDS and not bare.endswith((".", "?", "!", ";"))
        )
        words = {w.lower() for w in re.findall(r"[A-Za-z]+", bare)}
        if heading_like and words & set(ENGLISH_HEADING_WORDS):
            out.append(Finding(bare, bare))
    return out


def _number(run: str) -> str:
    return run.lstrip("0") or "0"


def _known_numbers(task: WritingTask) -> set[str]:
    source = " ".join(
        [
            task.brief,
            task.complication,
            *task.facts,
            *(t for r in task.required for t in r.terms),
        ]
    )
    known = {_number(r) for r in re.findall(r"\d+", source)} | {"0"}
    known |= {str(n) for n, month in enumerate(MONTHS, 1) if find_term(source, month) >= 0}
    return known


def grade_writing(task: WritingTask, answer: str) -> WritingResult:
    facts = []
    for r in task.required:
        term = next((t for t in r.terms if find_term(answer, t) >= 0), None)
        facts.append((r.what, term))
    wrong = INFORMAL_FORMS if task.form_of_address == "u" else FORMAL_FORMS
    known = _known_numbers(task)
    unknown = [
        Finding(m.group(), _context(answer, m.start(), m.end()))
        for m in re.finditer(r"\d+", answer)
        if _number(m.group()) not in known
    ]
    markup = [
        Finding(m.group(), _context(answer, m.start(), m.end())) for m in _LATEX.finditer(answer)
    ]
    return WritingResult(
        task.id,
        len(answer.split()),
        task.max_words,
        tuple(facts),
        tuple(_forms(answer, wrong)),
        tuple(_headings(answer)),
        tuple(markup),
        tuple(unknown),
    )
