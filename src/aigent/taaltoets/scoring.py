"""Taaltoets: the result of a run, computed by code from the saved answers.

None of this is stored: grading (grading.py) and checking the judgement (judging.check) happen
on read, so a better check applies to all runs at once and every number can be traced back to
the answers underneath.

Per run:
- correcting: % planted errors fixed (also per error category), extra changes per text, % of
  error-free texts that were changed anyway (overcorrection), split into texts where words
  changed and texts where only the format changed (`clean_change`);
- writing: % required facts present, % too long, errors against the form of address, and from
  the checked judgement language errors per 100 words, invented and forbidden per text;
- per measure also the value per round, so the spread is visible.

`across_models` combines the totals of several runs: per error category the mean of each
model's fixed_pct (every model counts once).

Dependencies: core.db, taaltoets (tasks, grading, judging).
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..core import db
from . import grading, judging, tasks


@dataclass(frozen=True)
class Answer:
    id: int
    task_id: str
    kind: str
    round: int
    answer: str
    error: str | None
    #: raw JSON of the judge (writing only), or None
    judgement: dict[str, Any] | None = None


def _pct(numerator: float, denominator: float) -> float | None:
    return round(100 * numerator / denominator, 1) if denominator else None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def _words(text: str) -> Counter[str]:
    """The words of a text for `clean_change`: lower case, "€" counts as the word "euro"."""
    return Counter(re.findall(r"[0-9a-zà-ÿ]+", text.lower().replace("€", " euro ")))


def clean_change(planted: int, changes: list[dict[str, str]]) -> str | None:
    """For a clean text (no planted errors) that was changed anyway: "format" when the words
    stayed the same (only punctuation, whitespace, quotes or "€" versus "euro" changed), else
    "words". None for a text with planted errors or without changes."""
    if planted or not changes:
        return None
    before = _words(" ".join(c["before"] for c in changes))
    after = _words(" ".join(c["after"] for c in changes))
    return "format" if before == after else "words"


def correction_result(item: tasks.ErrorText, a: Answer) -> dict[str, Any]:
    r = grading.grade_correction(item, a.answer)
    changes = [{"before": c.before, "after": c.after} for c in r.extra]
    return {
        "planted": len(item.errors),
        "fixed": r.fixed,
        "rewritten": sum(f.status == "rewritten" for f in r.fixes),
        "left": sum(f.status == "left" for f in r.fixes),
        "extra": len(r.extra),
        "fixes": [
            {
                "error": f.error.error,
                "correction": f.error.correction,
                "category": f.error.category,
                "status": f.status,
                "answer": f.answer,
            }
            for f in r.fixes
        ],
        "changes": changes,
        "clean_change": clean_change(len(item.errors), changes),
    }


def writing_result(task: tasks.WritingTask, a: Answer) -> dict[str, Any]:
    c = grading.grade_writing(task, a.answer)
    out: dict[str, Any] = {
        "words": c.words,
        "max_words": c.max_words,
        "too_long": c.too_long,
        "facts": [{"what": what, "term": term} for what, term in c.facts],
        "facts_found": sum(term is not None for _, term in c.facts),
        "wrong_form": [f.context for f in c.wrong_form],
        "english_headings": [f.text for f in c.english_headings],
        "markup": [f.text for f in c.markup],
        "unknown_numbers": [{"number": f.text, "context": f.context} for f in c.unknown_numbers],
        "judged": a.judgement is not None,
    }
    if a.judgement is not None:
        j = judging.check(task, a.answer, a.judgement)
        out |= {
            "points": [{"kind": p.kind, "quote": p.quote, "note": p.note} for p in j.points],
            "invalid": [{"kind": i.kind, "quote": i.quote, "reason": i.reason} for i in j.invalid],
            **{k: j.count(k) for k in judging.KINDS},
            "language_errors_per_100": j.language_errors_per_100,
        }
    return out


def _per_category(with_errors: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per error category over the planted errors: how many were planted and fixed."""
    planted: Counter[str] = Counter()
    fixed: Counter[str] = Counter()
    for x in with_errors:
        for f in x["fixes"]:
            planted[f["category"]] += 1
            fixed[f["category"]] += f["status"] == "fixed"
    order = {c: i for i, c in enumerate(tasks.CATEGORIES)}
    return {
        c: {"planted": planted[c], "fixed": fixed[c], "fixed_pct": _pct(fixed[c], planted[c])}
        for c in sorted(planted, key=lambda c: (order.get(c, len(order)), c))
    }


#: z-value of the margin around the writing errors (95%)
MARGIN_Z = 1.96


def writing_margin(errors: int, words: int) -> float | None:
    """The ± around writing errors per 100 words that counting alone explains: `MARGIN_Z` times
    the square root of the number of errors (at least 1, so zero errors does not claim
    certainty), per 100 words."""
    if not words:
        return None
    return round(100 * MARGIN_Z * max(errors, 1) ** 0.5 / words, 2)


def summarize(set_: tasks.TaskSet, answers: list[Answer]) -> dict[str, Any]:
    """Per answer the result, and the totals of the run (also per round)."""
    error_items = {f.id: f for f in set_.error_texts}
    writing_items = {s.id: s for s in set_.writing_tasks}
    rows: list[dict[str, Any]] = []
    for a in answers:
        row: dict[str, Any] = {
            "id": a.id,
            "task_id": a.task_id,
            "kind": a.kind,
            "round": a.round,
            "answer": a.answer,
            "error": a.error,
        }
        if a.error is None and a.kind == "correct" and a.task_id in error_items:
            row["result"] = correction_result(error_items[a.task_id], a)
        elif a.error is None and a.kind == "write" and a.task_id in writing_items:
            row["result"] = writing_result(writing_items[a.task_id], a)
        rows.append(row)

    def total(rs: list[dict[str, Any]]) -> dict[str, Any]:
        c = [r["result"] for r in rs if r["kind"] == "correct" and "result" in r]
        w = [r["result"] for r in rs if r["kind"] == "write" and "result" in r]
        with_errors = [x for x in c if x["planted"]]
        clean = [x for x in c if not x["planted"]]
        j = [x for x in w if x["judged"]]
        return {
            "correction_n": len(c),
            "fixed_pct": _pct(
                sum(x["fixed"] for x in with_errors), sum(x["planted"] for x in with_errors)
            ),
            "extra_per_text": _mean([x["extra"] for x in c]),
            "overcorrection_pct": _pct(sum(x["extra"] > 0 for x in clean), len(clean)),
            "clean_changed_words_pct": _pct(
                sum(x["clean_change"] == "words" for x in clean), len(clean)
            ),
            "clean_changed_format_pct": _pct(
                sum(x["clean_change"] == "format" for x in clean), len(clean)
            ),
            "per_category": _per_category(with_errors),
            "writing_n": len(w),
            "facts_pct": _pct(sum(x["facts_found"] for x in w), sum(len(x["facts"]) for x in w)),
            "too_long_pct": _pct(sum(x["too_long"] for x in w), len(w)),
            "form_errors": sum(len(x["wrong_form"]) for x in w),
            "judged_n": len(j),
            "language_errors_per_100": (
                round(100 * sum(x["language_errors"] for x in j) / sum(x["words"] for x in j), 2)
                if j and sum(x["words"] for x in j)
                else None
            ),
            # an unnatural sentence is an error too: language errors and unnatural sentences
            # together, per 100 words (the writing measure that tables and charts lead with)
            "writing_errors_per_100": (
                round(
                    100
                    * sum(x["language_errors"] + x["unnatural"] for x in j)
                    / sum(x["words"] for x in j),
                    2,
                )
                if j and sum(x["words"] for x in j)
                else None
            ),
            # how many errors that rate rests on, and the margin that follows from it: counting
            # noise only (95%, as if the errors fall independently), so two models whose margins
            # overlap cannot be told apart on this run
            "writing_errors_n": sum(x["language_errors"] + x["unnatural"] for x in j),
            "writing_words": sum(x["words"] for x in j),
            "writing_errors_margin": writing_margin(
                sum(x["language_errors"] + x["unnatural"] for x in j), sum(x["words"] for x in j)
            ),
            "unnatural_per_text": _mean([x["unnatural"] for x in j]),
            "invented_per_text": _mean([x["invented"] for x in j]),
            "forbidden_per_text": _mean([x["forbidden"] for x in j]),
            "invalid": sum(len(x["invalid"]) for x in j),
        }

    rounds = sorted({r["round"] for r in rows})
    return {
        "total": total(rows),
        "per_round": [{"round": n, **total([r for r in rows if r["round"] == n])} for n in rounds],
        "answers": rows,
    }


def across_models(totals: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per error category the mean over models of each model's fixed_pct (from `total`'s
    per_category), so every model counts once, however many texts or rounds it did."""
    values: dict[str, list[float]] = {}
    for t in totals:
        for category, c in (t.get("per_category") or {}).items():
            if c.get("fixed_pct") is not None:
                values.setdefault(category, []).append(c["fixed_pct"])
    order = {c: i for i, c in enumerate(tasks.CATEGORIES)}
    return {
        c: {"models": len(values[c]), "mean_fixed_pct": round(sum(values[c]) / len(values[c]), 1)}
        for c in sorted(values, key=lambda c: (order.get(c, len(order)), c))
    }


async def load_answers(run_id: int) -> list[Answer]:
    rows = await db.fetch(
        'SELECT a.id, a.task_id, a.kind, a."round", a.answer, a.error, j.output '
        "FROM taaltoets_answers a LEFT JOIN taaltoets_judgements j "
        "ON j.answer_id = a.id AND j.judge = %s AND j.error IS NULL "
        'WHERE a.run_id = %s ORDER BY a."round", a.id',
        judging.JUDGE,
        run_id,
    )
    return [
        Answer(
            int(r["id"]),
            r["task_id"],
            r["kind"],
            int(r["round"]),
            r["answer"],
            r["error"],
            r["output"],
        )
        for r in rows
    ]


#: per run: (stamp, result). A finished run is computed only once this way; a new answer or a
#: new judgement changes the stamp and thus the result.
_cache: dict[int, tuple[tuple[Any, ...], dict[str, Any]]] = {}


async def _stamp(run_id: int) -> tuple[Any, ...]:
    r = await db.fetchrow_required(
        "SELECT count(a.id) AS n, coalesce(max(a.id), 0) AS a, count(j.id) AS nj, "
        "coalesce(max(j.id), 0) AS j FROM taaltoets_answers a "
        "LEFT JOIN taaltoets_judgements j ON j.answer_id = a.id AND j.judge = %s "
        "AND j.error IS NULL WHERE a.run_id = %s",
        judging.JUDGE,
        run_id,
    )
    return (r["n"], r["a"], r["nj"], r["j"])


async def run_result(run: dict[str, Any]) -> dict[str, Any]:
    rid = int(run["id"])
    stamp = (run["task_set"], *await _stamp(rid))
    if (hit := _cache.get(rid)) and hit[0] == stamp:
        return hit[1]
    out = summarize(tasks.load(run["task_set"]), await load_answers(rid))
    _cache[rid] = (stamp, out)
    return out


async def per_model() -> dict[str, dict[str, Any]]:
    """The latest finished run per model, as "<provider>|<model>" like /chat/vergelijken."""
    rows = await db.fetch(
        "SELECT DISTINCT ON (COALESCE(provider, ''), model) * FROM taaltoets_runs "
        "WHERE status = 'done' AND task_set = %s "
        "ORDER BY COALESCE(provider, ''), model, finished_at DESC",
        tasks.VERSION,  # the chart shows the main set; extra sets have their own table
    )
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        u = await run_result(dict(r))
        out[f"{r['provider'] or ''}|{r['model']}"] = {
            "run_id": r["id"],
            "task_set": r["task_set"],
            "finished_at": r["finished_at"],
            "total": u["total"],
            "per_round": u["per_round"],
        }
    return out
