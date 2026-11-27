"""Taaltoets: read and check the fixed task sets before any model runs on them.

The sets were written with Claude and checked by a person. They live per version in
config/taaltoets/<version>/ and do not change afterwards; a new version gets its own directory, so
old results stay recognisable.

- Error texts (task 1, correcting): the model gets `text_with_errors` and must return
  `text_correct`. Code requires that the two differ only at the planted errors: every error
  fragment occurs exactly once in the text, the fragments do not overlap, and replacing fragment
  by fragment with the correction gives `text_correct` literally. Only then can grading
  (grading.py) say without interpretation which error was fixed and what else changed.
- Writing tasks (task 2): a brief with fixed facts. Code must be able to find every required term
  in an answer; a term that appears nowhere in the facts or the brief is suspect (typo).

A `Notice` with severity "error" blocks the item; "warning" is for a person to look at.
The task-set files are Dutch test data; their keys and values are read as they are.
Dependencies: core.config.

    uv run python -m aigent.taaltoets.tasks          # checks the current version
"""

import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..core.config import settings

#: directory in config/ with the task sets, one subdirectory per version
TASKS_DIR = "taaltoets"
#: the version of the task sets that runs use now
VERSION = "v1"
#: extra sets next to the main one, each with its own runs and its own table: "data1" asks
#: questions about given Dutch data (only writing tasks, no error texts)
EXTRA_SETS = ("data1",)
#: file name of the error texts (task 1)
ERROR_TEXTS_FILE = "foutteksten.json"
#: file name of the writing tasks (task 2)
WRITING_TASKS_FILE = "schrijftaken.json"
#: allowed difficulty of an error text
LEVELS = ("makkelijk", "middel", "moeilijk")
#: categories from the brief to Claude; another category is a warning, not an error
CATEGORIES = (
    "dt",
    "hun/hen/zij",
    "als/dan",
    "aaneen/los",
    "anglicisme",
    "uitdrukking",
    "congruentie",
    "voorzetsel",
    "spelling",
    "de/het-die/dat",
)
#: length (words) of an error text according to the brief; outside it is a warning
ERROR_TEXT_WORDS = (100, 200)
#: the forms of address of a writing task
FORMS_OF_ADDRESS = ("u", "je")
#: bounds on max_words of a writing task; outside them it is almost certainly a typo
MAX_WORDS_RANGE = (20, 400)
#: a term this short easily fits by accident inside another word: warning
SHORT_TERM = 3

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Notice:
    id: str
    severity: Severity
    text: str


@dataclass(frozen=True)
class PlantedError:
    error: str
    correction: str
    category: str
    note: str
    #: position of the correction in text_correct (start, end), computed while checking
    span: tuple[int, int]


@dataclass(frozen=True)
class ErrorText:
    id: str
    kind: str
    level: str
    text_with_errors: str
    text_correct: str
    errors: tuple[PlantedError, ...]


@dataclass(frozen=True)
class Required:
    what: str
    terms: tuple[str, ...]


@dataclass(frozen=True)
class WritingTask:
    id: str
    kind: str
    brief: str
    form_of_address: str
    max_words: int
    facts: tuple[str, ...]
    complication: str
    required: tuple[Required, ...]
    not_given: tuple[str, ...]
    forbidden: tuple[str, ...]


@dataclass
class TaskSet:
    version: str
    error_texts: list[ErrorText] = field(default_factory=list)
    writing_tasks: list[WritingTask] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return not any(m.severity == "error" for m in self.notices)


def normalize(text: str) -> str:
    """For searching: NFC, lower case, every run of whitespace (also no-break space) as one
    space."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().lower()


def _word_start(term: str) -> bool:
    """Must the term be at the start of a word? Yes for names ("Lima" not in "klimaat"),
    numbers ("500" not in "1500") and short terms ("pp" not in "app"). An ordinary word may sit
    at the end of a compound ("verzekering" in "annuleringsverzekering")."""
    t = term.strip()
    return t[:1].isupper() or t[:1].isdigit() or len(normalize(t)) <= SHORT_TERM


def find_term(text: str, term: str) -> int:
    """Position of `term` in `text` (both normalized), or -1. A term may always continue into a
    compound ("Kruger" in "Krugergebied"); a number not into a larger number."""
    t, n = normalize(term), normalize(text)
    if not t:
        return -1
    at_start, number = _word_start(term), t[-1].isdigit()
    start = 0
    while (i := n.find(t, start)) >= 0:
        j = i + len(t)
        left = not at_start or i == 0 or not n[i - 1].isalnum()
        right = not number or j == len(n) or not n[j].isdigit()
        if left and right:
            return i
        start = i + 1
    return -1


def word_count(text: str) -> int:
    return len(text.split())


def _str(item: dict[str, Any], key: str, iid: str, out: list[Notice]) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        out.append(Notice(iid, "error", f"field '{key}' is missing or empty"))
        return ""
    return value


def _strs(item: dict[str, Any], key: str, iid: str, out: list[Notice]) -> tuple[str, ...]:
    value = item.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        out.append(Notice(iid, "error", f"field '{key}' is not a list of text"))
        return ()
    return tuple(value)


def _difference(a: str, b: str) -> str:
    """First place where two texts diverge, with some context, for a readable notice."""
    i = next((k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    lo = max(0, i - 25)
    return f"…{a[lo : i + 25]!r} versus …{b[lo : i + 25]!r}"


def check_error_text(item: Any, out: list[Notice]) -> ErrorText | None:
    if not isinstance(item, dict):
        out.append(Notice("?", "error", "item is not an object"))
        return None
    iid = str(item.get("id") or "?")
    before = len(out)
    kind = _str(item, "soort", iid, out)
    level = _str(item, "niveau", iid, out)
    with_errors = _str(item, "tekst_met_fouten", iid, out)
    correct = _str(item, "tekst_correct", iid, out)
    raw = item.get("fouten")
    if not isinstance(raw, list):
        out.append(Notice(iid, "error", "field 'fouten' is not a list"))
        raw = []
    if level and level not in LEVELS:
        out.append(Notice(iid, "error", f"level '{level}' is not one of {', '.join(LEVELS)}"))
    lo, hi = ERROR_TEXT_WORDS
    if with_errors and not lo <= word_count(with_errors) <= hi:
        out.append(Notice(iid, "warning", f"{word_count(with_errors)} words (asked {lo}–{hi})"))

    spans: list[tuple[int, int, dict[str, Any]]] = []
    for n, f in enumerate(raw, 1):
        if not isinstance(f, dict) or not all(
            isinstance(f.get(k), str) and f[k] for k in ("fout", "correctie", "categorie")
        ):
            out.append(
                Notice(iid, "error", f"error {n}: 'fout', 'correctie' or 'categorie' missing")
            )
            continue
        frag = f["fout"]
        count = with_errors.count(frag)
        if count != 1:
            where = "does not occur" if count == 0 else f"occurs {count} times"
            out.append(Notice(iid, "error", f"error {n} {frag!r} {where} in tekst_met_fouten"))
            continue
        if f["correctie"] == frag:
            out.append(Notice(iid, "error", f"error {n} {frag!r}: correction equals the error"))
        if f["categorie"] not in CATEGORIES:
            out.append(Notice(iid, "warning", f"error {n}: unknown category {f['categorie']!r}"))
        if not str(f.get("toelichting") or "").strip():
            out.append(Notice(iid, "warning", f"error {n}: no note"))
        start = with_errors.index(frag)
        spans.append((start, start + len(frag), f))
    spans.sort(key=lambda s: s[0])
    for (_, end, a), (start, _, b) in zip(spans, spans[1:], strict=False):
        if start < end:
            out.append(Notice(iid, "error", f"errors {a['fout']!r} and {b['fout']!r} overlap"))

    errors: list[PlantedError] = []
    rebuilt, pos = "", 0
    for start, end, f in spans:
        rebuilt += with_errors[pos:start]
        span = (len(rebuilt), len(rebuilt) + len(f["correctie"]))
        rebuilt += f["correctie"]
        pos = end
        errors.append(
            PlantedError(
                f["fout"], f["correctie"], f["categorie"], str(f.get("toelichting") or ""), span
            )
        )
    rebuilt += with_errors[pos:]
    if with_errors and correct and rebuilt != correct:
        out.append(
            Notice(
                iid,
                "error",
                "tekst_correct also differs outside the given errors: "
                + _difference(rebuilt, correct),
            )
        )
    if len(out) > before and any(m.severity == "error" for m in out[before:]):
        return None
    return ErrorText(iid, kind, level, with_errors, correct, tuple(errors))


def check_writing_task(item: Any, out: list[Notice]) -> WritingTask | None:
    if not isinstance(item, dict):
        out.append(Notice("?", "error", "item is not an object"))
        return None
    iid = str(item.get("id") or "?")
    before = len(out)
    kind = _str(item, "soort", iid, out)
    brief = _str(item, "opdracht", iid, out)
    form = _str(item, "aanspreekvorm", iid, out)
    complication = _str(item, "complicatie", iid, out)
    facts = _strs(item, "feiten", iid, out)
    not_given = _strs(item, "niet_gegeven", iid, out)
    forbidden = _strs(item, "verboden", iid, out)
    if form and form not in FORMS_OF_ADDRESS:
        out.append(Notice(iid, "error", f"form of address '{form}' is not 'u' or 'je'"))
    max_words = item.get("max_woorden")
    lo, hi = MAX_WORDS_RANGE
    if not isinstance(max_words, int) or isinstance(max_words, bool) or not lo <= max_words <= hi:
        out.append(
            Notice(iid, "error", f"max_woorden {max_words!r} is not a number from {lo} to {hi}")
        )
        max_words = 0
    if not facts:
        out.append(Notice(iid, "error", "no facts"))

    source = " ".join([brief, complication, *facts])
    required: list[Required] = []
    raw = item.get("verplicht")
    for n, v in enumerate(raw if isinstance(raw, list) else [], 1):
        terms = v.get("termen") if isinstance(v, dict) else None
        if (
            not isinstance(v, dict)
            or not isinstance(v.get("wat"), str)
            or not isinstance(terms, list)
            or not terms
            or not all(isinstance(t, str) and t.strip() for t in terms)
        ):
            out.append(Notice(iid, "error", f"required {n}: 'wat' or 'termen' missing or empty"))
            continue
        what = v["wat"]
        duplicates = sorted({t for t in terms if terms.count(t) > 1})
        if duplicates:
            out.append(Notice(iid, "warning", f"required '{what}': duplicate terms {duplicates}"))
        short = [t for t in terms if len(t) <= SHORT_TERM and t.isalpha() and t.islower()]
        if short:
            out.append(Notice(iid, "warning", f"required '{what}': short term(s) {short}"))
        if all(find_term(source, t) < 0 for t in terms):
            out.append(
                Notice(iid, "warning", f"required '{what}': none of the terms is in the facts")
            )
        required.append(Required(what, tuple(terms)))
    if not isinstance(raw, list) or not raw:
        out.append(Notice(iid, "error", "no required facts"))
    if any(m.severity == "error" for m in out[before:]):
        return None
    return WritingTask(
        iid,
        kind,
        brief,
        form,
        max_words,
        facts,
        complication,
        tuple(required),
        not_given,
        forbidden,
    )


def _ids(items: list[Any], prefix: str, out: list[Notice]) -> None:
    seen: set[str] = set()
    for item in items:
        iid = str(item.get("id") if isinstance(item, dict) else "")
        if not re.fullmatch(rf"{prefix}\d{{2,}}", iid):
            out.append(Notice(iid or "?", "error", f"id must be {prefix} plus a number"))
        elif iid in seen:
            out.append(Notice(iid, "error", "id occurs more than once"))
        seen.add(iid)


def _read(path: Path, out: list[Notice], optional: bool = False) -> list[Any]:
    if not path.is_file():
        if not optional:
            out.append(Notice(path.name, "error", "file is missing"))
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        out.append(Notice(path.name, "error", f"not valid JSON: {exc}"))
        return []
    if not isinstance(data, list):
        out.append(Notice(path.name, "error", "expected a JSON list"))
        return []
    return data


#: loaded sets per (directory, modification times): the files rarely change, reads are frequent
_cache: dict[tuple[Any, ...], TaskSet] = {}


def load(version: str = VERSION, root: Path | None = None) -> TaskSet:
    """Reads and checks both sets. Items with an error stay out of the set (see notices)."""
    base = (root or settings().config_dir / TASKS_DIR) / version
    paths = (base / ERROR_TEXTS_FILE, base / WRITING_TASKS_FILE)
    key = (str(base), *(p.stat().st_mtime_ns if p.is_file() else None for p in paths))
    if (hit := _cache.get(key)) is not None:
        return hit
    _cache[key] = set_ = _load(version, base)
    return set_


def _load(version: str, base: Path) -> TaskSet:
    set_ = TaskSet(version)
    # an extra set (EXTRA_SETS, such as data1) has only writing tasks; a main set needs both files
    error_items = _read(base / ERROR_TEXTS_FILE, set_.notices, optional=version in EXTRA_SETS)
    writing_items = _read(base / WRITING_TASKS_FILE, set_.notices)
    _ids(error_items, "F", set_.notices)
    _ids(writing_items, "S", set_.notices)
    for item in error_items:
        if (et := check_error_text(item, set_.notices)) is not None:
            set_.error_texts.append(et)
    for item in writing_items:
        if (wt := check_writing_task(item, set_.notices)) is not None:
            set_.writing_tasks.append(wt)
    if error_items and not any(not f.errors for f in set_.error_texts):
        set_.notices.append(
            Notice(ERROR_TEXTS_FILE, "warning", "no error-free text (check on overcorrection)")
        )
    return set_


def report(set_: TaskSet) -> str:
    lines = [
        f"Taaltoets {set_.version}: {len(set_.error_texts)} error texts "
        f"({sum(len(f.errors) for f in set_.error_texts)} errors, "
        f"{sum(not f.errors for f in set_.error_texts)} error-free), "
        f"{len(set_.writing_tasks)} writing tasks.",
    ]
    for severity in ("error", "warning"):
        ms = [m for m in set_.notices if m.severity == severity]
        if ms:
            lines.append(f"\n{severity.upper()} ({len(ms)}):")
            lines += [f"  {m.id}: {m.text}" for m in ms]
    if not set_.notices:
        lines.append("No notices.")
    return "\n".join(lines)


if __name__ == "__main__":
    # Straight from the repo (also outside the container, without .env): <repo>/config/taaltoets
    repo_dir = Path(__file__).resolve().parents[3] / "config" / TASKS_DIR
    task_set = load(sys.argv[1] if len(sys.argv) > 1 else VERSION, repo_dir)
    print(report(task_set))
    sys.exit(0 if task_set.usable else 1)
