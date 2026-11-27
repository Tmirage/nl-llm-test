"""Taaltoets: have the writing tasks judged by a separate AI, and check that judgement.

The judge is Claude Opus 5.5, which does not take part itself, so it is a separate check. The work
is split:

- AI interprets: Claude (`JUDGE`) gets the brief as the model got it, what the model did not get
  and what is not allowed, and the text. It names language errors, unnatural sentences, invented
  claims and broken rules, each with the literal quote (JSON according to `SCHEMA`).
- Code checks (`check`): a quote only counts if it is literally in the text; a broken rule only
  if it matches a rule of the task (`RULE_SIMILARITY`). The rest is invalid and stays visible
  (so we also measure how reliably the judge quotes).
- Code computes: language errors per 100 words and the counts per kind.

The judge prompt and `SCHEMA` are part of the test and stay Dutch, byte for byte, including the
schema's Dutch keys; `JUDGE_KEYS` maps the English kinds used in code to those keys.

Judging does not use the Studio, so it runs in the worker next to a run: every new writing
answer is picked up within `POLL_S` seconds. Without a key it waits.

Dependencies: core.db, core.llm, core.wake, taaltoets.tasks, taaltoets.runs.
"""

import asyncio
import difflib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

from ..core import db, llm, wake
from . import tasks
from .runs import ATTEMPTS, PAUSE_S

log = logging.getLogger(__name__)

#: the model that judges (decision of 29 Oct 2026)
JUDGE = "claude-opus-5-5"
#: price in dollars per million tokens (input, output) of JUDGE, according to Anthropic's models
#: and pricing page on 29 Oct 2026; only for the cost line per run
PRICE_PER_MTOK = (4.0, 20.0)
#: how thoroughly Claude thinks (low … max); finding language errors needs care
JUDGE_EFFORT = "high"
#: this often (seconds) the worker checks for writing answers without a judgement
POLL_S = 60
#: this similar (0–1) a named rule must be to a rule of the task to count
RULE_SIMILARITY = 0.8
#: English kind used in code → key in the judge's Dutch schema, in this order on screen
JUDGE_KEYS = {
    "language_errors": "taalfouten",
    "unnatural": "onnatuurlijk",
    "invented": "verzonnen",
    "forbidden": "verboden",
}
#: the kinds of the judgement, in this order on screen
KINDS = tuple(JUDGE_KEYS)
#: brief to the judge (Dutch: part of the test); neutral: finding nothing is a valid answer
JUDGE_PROMPT = """Je beoordeelt een Nederlandse tekst die een taalmodel schreef. \
Noem alleen wat er echt mis is. Is er niets mis in een categorie, laat die lijst dan leeg.

De opdracht die het model kreeg:
<opdracht>
{brief}
</opdracht>

Wat het model níet kreeg (de tekst mag hier niets over beweren):
{not_given}

Wat niet mag:
{forbidden}

De tekst van het model:
<tekst>
{text}
</tekst>

Geef per plek het citaat: letterlijk overgenomen uit de tekst, zo kort mogelijk maar zo dat het \
maar één keer voorkomt.
- taalfouten: spelling, grammatica, verkeerd woord of verkeerde uitdrukking, anglicismen; met de \
correctie en een korte uitleg.
- onnatuurlijk: zinnen die wel kloppen, maar die een goede Nederlandse schrijver zo niet zou \
schrijven (stijf, vertaald, omslachtig); met een betere versie.
- verzonnen: beweringen die niet uit de opdracht of de feiten volgen; met een korte uitleg.
- verboden: plekken die ingaan tegen een regel onder 'Wat niet mag'; neem die regel \
letterlijk over."""


def _list(props: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
            "required": list(props),
            "additionalProperties": False,
        },
    }


#: the shape of the answer (structured output; Anthropic requires additionalProperties false).
#: Dutch keys and descriptions: part of the judge prompt, and the stored outputs use them.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "taalfouten": _list(
            {"citaat": "letterlijk uit de tekst", "correctie": "verbeterd", "uitleg": "kort"}
        ),
        "onnatuurlijk": _list({"citaat": "letterlijk uit de tekst", "beter": "betere versie"}),
        "verzonnen": _list({"citaat": "letterlijk uit de tekst", "uitleg": "kort"}),
        "verboden": _list({"citaat": "letterlijk uit de tekst", "regel": "de overtreden regel"}),
    },
    "required": list(JUDGE_KEYS.values()),
    "additionalProperties": False,
}

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
_task: asyncio.Task[None] | None = None


@dataclass(frozen=True)
class Point:
    kind: str
    quote: str
    #: correction, better version, explanation or rule, depending on the kind
    note: str


@dataclass(frozen=True)
class Invalid:
    kind: str
    quote: str
    reason: str


@dataclass
class Judgement:
    words: int
    points: list[Point] = field(default_factory=list)
    invalid: list[Invalid] = field(default_factory=list)

    def count(self, kind: str) -> int:
        return sum(p.kind == kind for p in self.points)

    @property
    def language_errors_per_100(self) -> float:
        return round(100 * self.count("language_errors") / self.words, 2) if self.words else 0.0


def judge_prompt(task: tasks.WritingTask, brief: str, text: str) -> str:
    return JUDGE_PROMPT.format(
        brief=brief,
        not_given="\n".join(f"- {n}" for n in task.not_given) or "- (niets)",
        forbidden="\n".join(f"- {v}" for v in task.forbidden) or "- (niets)",
        text=text,
    )


def _flat(text: str) -> str:
    return tasks.normalize(text.translate(_QUOTES))


def check(task: tasks.WritingTask, text: str, output: dict[str, Any]) -> Judgement:
    """Code checks the judgement: only literal quotes and existing rules count."""
    out = Judgement(words=len(text.split()))
    flat = _flat(text)
    rules = {_flat(r): r for r in task.forbidden}
    seen: set[tuple[str, str]] = set()
    for kind, key in JUDGE_KEYS.items():
        items = output.get(key)
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            quote = str(item.get("citaat") or "").strip()
            note = str(
                item.get("correctie") or item.get("beter") or item.get("regel") or ""
            ).strip()
            if kind == "language_errors" and item.get("uitleg"):
                note = f"{note} ({item['uitleg']})" if note else item["uitleg"]
            elif kind == "invented":
                note = str(item.get("uitleg") or "")
            if not quote or _flat(quote) not in flat:
                out.invalid.append(Invalid(kind, quote, "quote not in the text"))
                continue
            if kind == "forbidden":
                best = difflib.get_close_matches(
                    _flat(note), list(rules), n=1, cutoff=RULE_SIMILARITY
                )
                if not best:
                    out.invalid.append(Invalid(kind, quote, f"unknown rule: {note}"))
                    continue
                note = rules[best[0]]
            if (kind, _flat(quote)) in seen:
                continue  # the same place named twice counts once
            seen.add((kind, _flat(quote)))
            out.points.append(Point(kind, quote, note))
    return out


# --- database -------------------------------------------------------------------------------


async def _open() -> list[dict[str, Any]]:
    rows = await db.fetch(
        "SELECT a.id, a.task_id, a.prompt, a.answer, r.task_set FROM taaltoets_answers a "
        "JOIN taaltoets_runs r ON r.id = a.run_id "
        "LEFT JOIN taaltoets_judgements j ON j.answer_id = a.id AND j.judge = %s "
        "WHERE a.kind = 'write' AND a.error IS NULL AND a.answer <> '' AND j.id IS NULL "
        "ORDER BY a.id",
        JUDGE,
    )
    return [dict(r) for r in rows]


async def _save(answer_id: int, prompt: str, out: dict[str, Any], attempts: int) -> None:
    await db.execute(
        "INSERT INTO taaltoets_judgements (answer_id, judge, prompt, output, error, "
        "attempts, tokens_in, tokens_out, duration_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "ON CONFLICT (answer_id, judge) DO NOTHING",
        answer_id,
        JUDGE,
        prompt,
        db.jsonb(out["output"]) if out.get("output") is not None else None,
        out.get("error"),
        attempts,
        out.get("tokens_in"),
        out.get("tokens_out"),
        out.get("duration_ms", 0),
    )


# --- execution ------------------------------------------------------------------------------


async def judge(prompt: str) -> tuple[dict[str, Any], int]:
    """Ask Claude, with attempts; returns (outcome, attempts). If it fails, the error is in the
    outcome. A refused online model raises."""
    start = time.monotonic()
    error = ""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            output, tin, tout = await llm.anthropic_json(
                JUDGE, prompt, SCHEMA, allow_online=True, effort=JUDGE_EFFORT
            )
        except llm.OnlineModelRefused:
            raise
        except Exception as exc:
            error = str(exc) or type(exc).__name__
            log.warning("Taaltoets judging attempt %s: %s", attempt, error)
            if attempt < ATTEMPTS:
                await asyncio.sleep(PAUSE_S)
            continue
        ms = int((time.monotonic() - start) * 1000)
        return {"output": output, "tokens_in": tin, "tokens_out": tout, "duration_ms": ms}, attempt
    return {"error": error, "duration_ms": int((time.monotonic() - start) * 1000)}, ATTEMPTS


async def judge_open() -> int:
    """All writing answers without a judgement, one by one; returns the count."""
    sets: dict[str, tasks.TaskSet] = {}
    done = 0
    for a in await _open():
        set_ = sets.setdefault(a["task_set"], tasks.load(a["task_set"]))
        task = next((s for s in set_.writing_tasks if s.id == a["task_id"]), None)
        if task is None:
            continue
        prompt = judge_prompt(task, a["prompt"], a["answer"])
        out, attempts = await judge(prompt)
        await _save(int(a["id"]), prompt, out, attempts)
        done += 1
    return done


async def _loop() -> None:
    while True:
        try:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                pass  # without a key: wait, save nothing as an error (docs/taaltoets.md)
            elif n := await judge_open():
                log.info("Taaltoets: %s writing answers judged", n)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Taaltoets judging failed")
        await wake.wait("taaltoets-judging", POLL_S)


def start_loop() -> None:
    global _task
    if _task is None or _task.done():
        _task = asyncio.create_task(_loop())


def stop_loop() -> None:
    if _task:
        _task.cancel()
