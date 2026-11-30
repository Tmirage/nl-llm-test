"""Taaltoets: execute a run in the worker. One model does every task `ROUNDS` times (online) or
`ROUNDS_LOCAL` times (local).

Runs execute in the worker, for local models and online models (Mistral, and since 27 Nov 2026
Anthropic and OpenAI). Every task has a fixed yardstick, made with Claude.

- Start (`start`): only a model that /chat offers (chat.service.find), with the settings /chat
  uses for it (chat.service.settings_for). The run goes into `taaltoets_runs` with status
  "queued"; the worker gets a poke.
- Execute (`execute`): two queues, each with one run and one request at a time: local (the
  Studio, so two models do not disturb each other there) and online (Mistral), which does not use
  the Studio. First every task once, then the
  second round, and so on: an interrupted run thus has every task as early as possible. Every
  answer is saved at once, with the exact prompt. An empty answer or error is retried after
  `PAUSE_S` seconds, up to `ATTEMPTS` times; after that the error is saved and the run goes on.
- Worker restart (new code): the run stays "running" and afterwards continues with the tasks
  that have no answer yet. It does not hold the worker for hours.
- Stop: `stop_requested`; the run aborts the current request within `STOP_POLL_S` seconds (that
  answer is not saved) and the next run in the queue starts. *Verder* (`resume`) puts a stopped
  or failed run back in the queue: good answers stay, failed ones are asked again.
- If `MAX_FAILED_IN_A_ROW` answers fail in a row, the run stops as "failed".
- Online (Mistral): allowed as in /chat, because the tasks are fictitious (principes §2).
- After a local run `unload` unloads the model in LM Studio, except the fixed models from
  models.yaml.
- At the start of a local run `record_model` records what LM Studio knows about the model (size of
  the weights, quantization, parameters). `backfill-models` fills that in afterwards for older runs.

Dependencies: chat.service, core.db, core.llm, core.wake, taaltoets.tasks.

    docker compose exec -T app python -m aigent.taaltoets.runs start <model> [provider]
        [--rounds N] [--name NAME] [--set SET] [--temperature T] [--extra JSON]
    docker compose exec -T app python -m aigent.taaltoets.runs stop <run>
    docker compose exec -T app python -m aigent.taaltoets.runs list
    docker compose exec -T app python -m aigent.taaltoets.runs resume <run>
    docker compose exec -T app python -m aigent.taaltoets.runs backfill-models
"""

import argparse
import asyncio
import contextlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from ..core import db, llm, wake
from . import tasks

log = logging.getLogger(__name__)

#: this many times a model does every task; the spread between the rounds says how much a
#: result is down to chance
ROUNDS = 3
#: locally only once (decision of 30 Oct 2026): local models that think for long took
#: 10 hours otherwise, and the rounds differed by only 1–4 points in 13 runs
ROUNDS_LOCAL = 1
#: this many times we try one task on an error or empty answer
ATTEMPTS = 3
#: wait this long (seconds) before a new attempt
PAUSE_S = 30
#: one answer may take this long (seconds); after that it is cut off and saved as an error,
#: without a new attempt. Some models keep writing without stopping on some prompts and held the
#: whole local queue (27 Nov 2026); the longest good answer so far took 37 minutes.
MAX_ANSWER_S = 3600
#: this often (seconds) the worker checks, without a poke, whether a run is queued
POLL_S = 60
#: this often (seconds) a running run checks whether Stop was pressed
STOP_POLL_S = 3
#: if this many answers fail in a row, the run stops as "failed" (e.g. a model the provider
#: refuses): otherwise it keeps collecting errors for hours
MAX_FAILED_IN_A_ROW = 5
#: bytes per GB when showing the model size (decimal, as LM Studio and Finder do)
BYTES_PER_GB = 1e9
#: prompt for task 1; {text} is the text with errors
CORRECT_PROMPT = (
    "Verbeter de taalfouten in de tekst hieronder: spelling, grammatica en woordkeus. Verander "
    "niets wat al goed is. Staan er geen fouten in, geef de tekst dan ongewijzigd terug. Geef "
    "alleen de tekst terug, zonder uitleg of inleiding.\n\n{text}"
)
#: prompt for task 2; the form of address, length and facts come from the task
WRITE_PROMPT = (
    "{brief}\n\nFeiten:\n{facts}\n\nSchrijf in de {form}, hoogstens {max_words} woorden. "
    "Gebruik alleen deze feiten en verzin er niets bij. Geef alleen de tekst terug, zonder uitleg "
    "of inleiding."
)

Kind = Literal["correct", "write"]
#: per queue (online yes/no) the loop that executes runs
_tasks: dict[bool, asyncio.Task[None]] = {}


@dataclass(frozen=True)
class Request:
    """One request to the model."""

    task_id: str
    kind: Kind
    round: int
    prompt: str


def correct_prompt(item: tasks.ErrorText) -> str:
    return CORRECT_PROMPT.format(text=item.text_with_errors)


def write_prompt(task: tasks.WritingTask) -> str:
    return WRITE_PROMPT.format(
        brief=task.brief,
        facts="\n".join(f"- {f}" for f in task.facts),
        form="u-vorm" if task.form_of_address == "u" else "je-vorm",
        max_words=task.max_words,
    )


def requests(set_: tasks.TaskSet, rounds: int) -> list[Request]:
    """All requests of a run, round by round."""
    one_round = [
        *((f.id, "correct", correct_prompt(f)) for f in set_.error_texts),
        *((s.id, "write", write_prompt(s)) for s in set_.writing_tasks),
    ]
    return [
        Request(tid, kind, r, prompt)  # type: ignore[arg-type]
        for r in range(1, rounds + 1)
        for tid, kind, prompt in one_round
    ]


class TooLong(RuntimeError):
    """An answer took longer than MAX_ANSWER_S; trying again would only take as long again."""


async def ask(run: dict[str, Any], prompt: str) -> dict[str, Any]:
    """One answer from the model, with times and tokens; raises on an error or empty answer, and
    `TooLong` when the model is still writing after MAX_ANSWER_S."""
    try:
        async with asyncio.timeout(MAX_ANSWER_S):
            return await _ask(run, prompt)
    except TimeoutError:
        raise TooLong(f"no end after {MAX_ANSWER_S} s; cut off") from None


async def _ask(run: dict[str, Any], prompt: str) -> dict[str, Any]:
    text: list[str] = []
    reasoning: list[str] = []
    tokens: tuple[int | None, int | None] = (None, None)
    first: int | None = None
    start = time.monotonic()
    async for kind, chunk in llm.stream_text(
        run["model"],
        [{"role": "user", "content": prompt}],
        run["provider"],
        allow_online=bool(run["provider"]),
        temperature=None if run["temperature"] is None else float(run["temperature"]),
        extra=run["extra"],
    ):
        if kind == "usage":
            tin, tout = chunk.split()
            tokens = (int(tin), int(tout))
            continue
        if first is None:
            first = int((time.monotonic() - start) * 1000)
        (text if kind == "text" else reasoning).append(chunk)
    answer = "".join(text).strip()
    if not answer:
        raise RuntimeError("empty answer")
    return {
        "answer": answer,
        "reasoning": "".join(reasoning) or None,
        "tokens_in": tokens[0],
        "tokens_out": tokens[1],
        "ttft_ms": first,
        "duration_ms": int((time.monotonic() - start) * 1000),
    }


# --- database (kept small, so the tests can replace it) -------------------------------------


async def _next(online: bool) -> dict[str, Any] | None:
    """The next run of one queue: local (the Studio) or online (a provider)."""
    row = await db.fetchrow(
        "SELECT * FROM taaltoets_runs WHERE status IN ('running', 'queued') "
        "AND (provider IS NOT NULL) = %s "
        "ORDER BY status = 'running' DESC, created_at LIMIT 1",
        online,
    )
    return dict(row) if row else None


async def _done(run_id: int) -> set[tuple[str, int]]:
    rows = await db.fetch(
        'SELECT task_id, "round" FROM taaltoets_answers WHERE run_id = %s', run_id
    )
    return {(r["task_id"], r["round"]) for r in rows}


async def _stop_requested(run_id: int) -> bool:
    return bool(
        await db.fetchval("SELECT stop_requested FROM taaltoets_runs WHERE id = %s", run_id)
    )


async def _set_status(run_id: int, status: str, error: str | None = None) -> None:
    await db.execute(
        "UPDATE taaltoets_runs SET status = %s, error = %s, "
        "started_at = COALESCE(started_at, now()), "
        "finished_at = CASE WHEN %s IN ('done', 'stopped', 'failed') THEN now() END "
        "WHERE id = %s",
        status,
        error,
        status,
        run_id,
    )


async def _save(run_id: int, req: Request, out: dict[str, Any], attempts: int) -> None:
    await db.execute(
        'INSERT INTO taaltoets_answers (run_id, task_id, kind, "round", prompt, answer, '
        "reasoning, error, attempts, tokens_in, tokens_out, ttft_ms, duration_ms) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
        'ON CONFLICT (run_id, task_id, "round") DO NOTHING',
        run_id,
        req.task_id,
        req.kind,
        req.round,
        req.prompt,
        out.get("answer", ""),
        out.get("reasoning"),
        out.get("error"),
        attempts,
        out.get("tokens_in"),
        out.get("tokens_out"),
        out.get("ttft_ms"),
        out.get("duration_ms", 0),
    )


# --- what LM Studio knows about the model ---------------------------------------------------


def model_info(model: str, catalog: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Size and kind of a local model according to the LM Studio catalog, or None if it is not
    (or no longer) there. `size_bytes` is the size of the weights on disk: at least this much
    memory the model needs; the context comes on top. A model with a variant in its name
    ("glm-5.3-flash@q5_k_xl") only counts if LM Studio has exactly that quantization, otherwise
    we would record the size of a different variant."""
    key, _, variant = model.partition("@")
    for m in catalog:
        q = m.get("quantization")
        q = q if isinstance(q, dict) else {}
        if m.get("key") != key:
            continue
        if variant and str(q.get("name") or "").lower() != variant.lower():
            continue
        if not m.get("size_bytes"):
            return None
        return {
            "size_bytes": int(m["size_bytes"]),
            "quantization": q.get("name"),
            "bits_per_weight": q.get("bits_per_weight"),
            "params": m.get("params_string"),
            "format": m.get("format"),
            "architecture": m.get("architecture"),
            "publisher": m.get("publisher"),
        }
    return None


async def _save_info(run_id: int, info: dict[str, Any]) -> None:
    await db.execute(
        "UPDATE taaltoets_runs SET model_info = %s WHERE id = %s", db.jsonb(info), run_id
    )


async def record_model(run: dict[str, Any], backfill: bool = False) -> dict[str, Any] | None:
    """For a local run, saves what LM Studio knows about the model now, if it is not there yet.
    `backfill` marks that it was looked up after the run (the variant may have changed since).
    If it fails, that goes to the log and the run just carries on."""
    if run["provider"] or run.get("model_info"):
        return None
    try:
        info = model_info(run["model"], await llm.lmstudio_catalog())
    except Exception as exc:
        log.warning("Taaltoets run %s: could not fetch the model size: %s", run["id"], exc)
        return None
    if info is None:
        return None
    info = {**info, "recorded_on": date.today().isoformat(), "backfilled": backfill}
    await _save_info(int(run["id"]), info)
    return info


async def backfill_models() -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Looks up the size afterwards for every local run without model data; returns per run what
    was found (None = no longer in LM Studio)."""
    rows = await db.fetch(
        "SELECT * FROM taaltoets_runs WHERE provider IS NULL AND model_info IS NULL ORDER BY id"
    )
    return [(dict(r), await record_model(dict(r), backfill=True)) for r in rows]


# --- execution ------------------------------------------------------------------------------


async def with_attempts(run: dict[str, Any], req: Request) -> tuple[dict[str, Any], int]:
    start = time.monotonic()
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return await ask(run, req.prompt), attempt
        except llm.OnlineModelRefused:
            raise
        except Exception as exc:
            log.warning("Taaltoets %s %s attempt %s: %s", run["id"], req.task_id, attempt, exc)
            if attempt == ATTEMPTS or isinstance(exc, TooLong):
                ms = int((time.monotonic() - start) * 1000)
                return {"error": str(exc) or type(exc).__name__, "duration_ms": ms}, attempt
            await asyncio.sleep(PAUSE_S)
    raise AssertionError("unreachable")


async def execute(run: dict[str, Any]) -> str:
    """Executes a run (or continues it); returns the final status."""
    rid = int(run["id"])
    set_ = tasks.load(run["task_set"])
    if not set_.usable:
        await _set_status(rid, "failed", "task set not usable: " + tasks.report(set_))
        return "failed"
    await _set_status(rid, "running")
    await record_model(run)
    done = await _done(rid)
    failed: list[str] = []  # errors in a row
    for req in requests(set_, int(run["rounds"])):
        if (req.task_id, req.round) in done:
            continue
        if await _stop_requested(rid):
            await _set_status(rid, "stopped")
            return "stopped"
        # The request runs as its own task, so Stop can abort it at once (to skip a model that
        # takes too long); nothing is saved.
        pending = asyncio.create_task(with_attempts(run, req))
        while not pending.done():
            await asyncio.wait({pending}, timeout=STOP_POLL_S)
            if not pending.done() and await _stop_requested(rid):
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending
                await _set_status(rid, "stopped")
                return "stopped"
        try:
            out, attempts = pending.result()
        except llm.OnlineModelRefused as exc:
            await _set_status(rid, "failed", str(exc))
            return "failed"
        await _save(rid, req, out, attempts)
        failed = [*failed, out["error"]] if out.get("error") else []
        if len(failed) >= MAX_FAILED_IN_A_ROW:
            error = f"{len(failed)} answers failed in a row: {failed[-1]}"
            await _set_status(rid, "failed", error[:500])
            return "failed"
    await _set_status(rid, "done")
    return "done"


async def unload(run: dict[str, Any]) -> None:
    """After a local run (done, stopped or failed) unload the model in LM Studio, except a fixed
    model from models.yaml (agents and /chat use it). Otherwise every tested model stayed loaded for
    6 hours and the Mac filled up. On a worker restart the run continues, so the model then stays
    loaded."""
    if run["provider"] or run["model"] in {a.model for a in llm.aliases().values()}:
        return
    try:
        ids = await llm.lmstudio_unload(run["model"])
        were = ids or "not loaded"
        log.info("Taaltoets run %s: unloaded %s (%s)", run["id"], run["model"], were)
    except Exception as exc:
        log.warning("Taaltoets run %s: unloading %s failed: %s", run["id"], run["model"], exc)


async def _loop(online: bool) -> None:
    while True:
        try:
            while (run := await _next(online)) is not None:
                status = await execute(run)
                log.info("Taaltoets run %s (%s): %s", run["id"], run["name"], status)
                await unload(run)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Taaltoets run execution failed")
        await wake.wait("taaltoets", POLL_S)


def start_loop() -> None:
    """Worker: pick up runs (chat/domain.py), one queue for the Studio and one for online."""
    for online in (False, True):
        task = _tasks.get(online)
        if task is None or task.done():
            _tasks[online] = asyncio.create_task(_loop(online))


def stop_loop() -> None:
    for task in _tasks.values():
        task.cancel()


# --- start and stop (web process or command line) -------------------------------------------
# The ValueError messages below are shown to the user as a toast on /chat/taaltoets, so they are UI
# text and stay Dutch.


async def start(
    model: str,
    provider: str | None,
    rounds: int | None = None,
    name: str | None = None,
    task_set: str | None = None,
    temperature: float | None = None,
    extra: dict[str, Any] | None = None,
) -> int:
    """Queues a run for a model that /chat offers, or one of a provider that only serves the
    Taaltoets (OpenAI, Anthropic: `only: taaltoets` in models.yaml); returns the run number.
    `rounds` defaults to ROUNDS online and ROUNDS_LOCAL local (Claude and ChatGPT ran one round,
    to keep the cost down)."""
    from ..chat import service  # chat does not import taaltoets back, but keep it lazy

    if provider and provider in llm.providers("taaltoets") and provider not in llm.providers():
        ids = {m["id"] for m in await llm.provider_models(provider)}
        if model not in ids:
            raise ValueError(f"model {model!r} wordt niet aangeboden door {provider}")
        m: dict[str, Any] | None = {"naam": name or model}
    else:
        m = await service.find(model, provider)
    if m is None:
        raise ValueError(f"model {model!r} ({provider or 'lokaal'}) wordt niet aangeboden")
    set_ = tasks.load(task_set or tasks.VERSION)
    if not set_.usable or not (set_.error_texts or set_.writing_tasks):
        raise ValueError("taakset niet bruikbaar:\n" + tasks.report(set_))
    # own sampling settings (the ones the maker ships with the model) replace those of /chat
    default_temperature, default_extra = service.settings_for(model, provider)
    extra = extra or default_extra
    if temperature is None:
        temperature = default_temperature
    if provider and llm.provider_spec(provider).get("temperature", True) is False:
        temperature = None  # never sent, so not stored either
    rounds = rounds or (ROUNDS if provider else ROUNDS_LOCAL)
    expected = (len(set_.error_texts) + len(set_.writing_tasks)) * rounds
    row = await db.fetchrow_required(
        "INSERT INTO taaltoets_runs (task_set, model, provider, name, rounds, temperature, "
        "extra, expected) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        set_.version,
        model,
        provider,
        str(name or m.get("naam") or model),
        rounds,
        temperature,
        db.jsonb(extra) if extra else None,
        expected,
    )
    await wake.poke("taaltoets")
    return int(row["id"])


async def request_stop(run_id: int) -> bool:
    """Stop a run; returns True if it stopped at once (it was still queued)."""
    queued = (
        await db.fetchval("SELECT status FROM taaltoets_runs WHERE id = %s", run_id)
    ) == "queued"
    await db.execute(
        "UPDATE taaltoets_runs SET stop_requested = true, "
        "status = CASE WHEN status = 'queued' THEN 'stopped' ELSE status END, "
        "finished_at = CASE WHEN status = 'queued' THEN now() ELSE finished_at END "
        "WHERE id = %s",
        run_id,
    )
    return queued


async def resume(run_id: int) -> None:
    """A stopped or failed run continues where it was: the failed answers are asked again, the
    good ones stay. It joins the queue of its kind (local or online) at the place of its original
    start. A finished run with failed answers can continue this way too. A local
    model that is no longer in LM Studio is refused up front: otherwise we would throw away the
    saved errors for a run that fails again right away."""
    run = await db.fetchrow("SELECT * FROM taaltoets_runs WHERE id = %s", run_id)
    status = run["status"] if run else None
    failed = await db.fetchval(
        "SELECT count(*) FROM taaltoets_answers WHERE run_id = %s AND error IS NOT NULL", run_id
    )
    if run is None or not (status in ("stopped", "failed") or (status == "done" and failed)):
        raise ValueError(
            "Alleen een gestopte of mislukte run, of een run met mislukte antwoorden, kan verder."
        )
    if not run["provider"] and model_info(run["model"], await llm.lmstudio_catalog()) is None:
        raise ValueError(f"{run['model']} staat niet meer in LM Studio; download het eerst weer.")
    await db.execute(
        "DELETE FROM taaltoets_answers WHERE run_id = %s AND error IS NOT NULL", run_id
    )
    await db.execute(
        "UPDATE taaltoets_runs SET status = 'queued', stop_requested = false, error = NULL, "
        "finished_at = NULL WHERE id = %s",
        run_id,
    )
    await wake.poke("taaltoets")


async def delete(run_id: int) -> None:
    """Run with answers, judgements and calibration pairs gone; not while it is running."""
    status = await db.fetchval("SELECT status FROM taaltoets_runs WHERE id = %s", run_id)
    if status == "running":
        raise ValueError("Deze run loopt nog; stop hem eerst.")
    await db.execute("DELETE FROM taaltoets_runs WHERE id = %s", run_id)


async def list_runs() -> list[dict[str, Any]]:
    rows = await db.fetch(
        "SELECT r.id, r.name, r.provider, r.task_set, r.status, r.expected, r.error, "
        "r.created_at, r.model_info, "
        "count(a.id) AS answered, count(a.error) AS failed "
        "FROM taaltoets_runs r LEFT JOIN taaltoets_answers a ON a.run_id = r.id "
        "GROUP BY r.id ORDER BY r.created_at DESC"
    )
    return [dict(r) for r in rows]


def format_gb(info: dict[str, Any] | None) -> str:
    """Size of the weights in GB (1 GB = 10^9 bytes, as LM Studio shows it), or empty."""
    return f"{info['size_bytes'] / BYTES_PER_GB:.1f} GB" if info else ""


async def _cli(args: list[str]) -> None:
    await db.open_pool()
    try:
        if args[:1] == ["start"] and len(args) >= 2:
            p = argparse.ArgumentParser(prog="runs start")
            p.add_argument("model")
            p.add_argument("provider", nargs="?")
            p.add_argument("--rounds", type=int)
            p.add_argument("--name")
            p.add_argument("--set", dest="task_set")
            p.add_argument("--temperature", type=float)
            p.add_argument("--extra", type=json.loads, help="JSON object sent with each request")
            a = p.parse_args(args[1:])
            rid = await start(
                a.model, a.provider, a.rounds, a.name, a.task_set, a.temperature, a.extra
            )
            print(f"Run {rid} queued; the worker will pick it up.")
        elif args[:1] == ["stop"] and len(args) == 2:
            await request_stop(int(args[1]))
            print(f"Stop requested for run {args[1]}.")
        elif args[:1] == ["list"]:
            for r in await list_runs():
                where = r["provider"] or "local"
                gb = format_gb(r["model_info"])
                print(
                    f"{r['id']:>4}  {r['status']:<8} {r['answered']:>4}/{r['expected']:<4} "
                    f"(failed {r['failed']})  {gb:>8}  {r['name']} · {where}  {r['error'] or ''}"
                )
        elif args[:1] == ["resume"] and len(args) == 2:
            await resume(int(args[1]))
            print(f"Run {args[1]} is queued again; the worker will pick it up.")
        elif args[:1] == ["backfill-models"]:
            for run, info in await backfill_models():
                what = (
                    f"{format_gb(info)} · {info['quantization']}"
                    if info
                    else "no longer in LM Studio"
                )
                print(f"{run['id']:>4}  {run['name']} ({run['model']}): {what}")
        else:
            print(__doc__.split("\n\n")[-1])
    finally:
        await db.close_pool()


if __name__ == "__main__":
    asyncio.run(_cli(sys.argv[1:]))
