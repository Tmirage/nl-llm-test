"""Taaltoets Nederlands, stand-alone: have a model do the tasks, compute the result, and
optionally have the writing tasks judged. The outcome and the check are kept apart:

- the outcome is one JSON file per run (`run`): every answer, in the same shape as the files in
  `results/`. `score` computes everything that code checks itself from that file alone;
- the check by the judge (`judge`, an LLM) goes into a separate file next to it,
  `<run>.judgements.json`, and never changes the run file. `score` adds the judged measures only
  when it finds that file, and says which judge made it.

    python taaltoets.py check
    python taaltoets.py run <model> <file.json> [--provider NAME] [--rounds N]
                                                [--temperature T] [--name NAME] [--set SET]
    python taaltoets.py score <file.json> [...]
    python taaltoets.py judge <file.json>
    python taaltoets.py verify
    python taaltoets.py overview
    python taaltoets.py speed <model> [--provider NAME] [--name NAME]

Keys: none are needed for check, score, verify and overview. `run` and `speed` talk to the model
behind `TAALTOETS_URL` (default LM Studio, http://localhost:1234/v1) and send
`TAALTOETS_API_KEY` only if it is set (a provider or a server with a key). `judge` needs
`ANTHROPIC_API_KEY`, because the judge is Claude; it is optional.

- `run`: every answer is saved at once; starting again continues where it was and asks failed
  answers again. It first checks that the server answers, and stops after `STOP_AFTER` failed
  answers in a row (start it again to continue). `--provider` is only a name for an online API
  (then we do not ask the server to send the token usage separately).
- `score`: code computes the result from the answers (and the judgements, if there are any).
- `judge`: the judge reads every writing answer that has no judgement yet.
- `verify`: recomputes every file in `results/` and compares it with the result stored in it.
- `overview`: writes `results/overview.csv`, `results/overview.json` and the README table from
  the run files (`overview.py`, the same code that builds the published repo).
- `speed`: the short speed measurement of `speed.py` against the model behind `TAALTOETS_URL`:
  one warm-up request (loads the model), then one short writing prompt. Saved in
  `results/own/speed-<model>.json`. Measure while nothing else runs on the machine.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

# before anything else: the code needs Python 3.12, and an older one fails with a puzzling error
if sys.version_info < (3, 12):  # noqa: UP036 - the point is to say so clearly
    sys.exit(
        f"Taaltoets needs Python 3.12 or newer; this is {sys.version.split()[0]}."
        " Make the virtual environment with python3.12 (see the README)."
    )
try:
    import httpx
except ImportError:
    sys.exit("Taaltoets needs httpx: pip install httpx (see the README).")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from aigent.taaltoets import judging, overview, runs, scoring, speed, tasks  # noqa: E402

#: where `run` and `speed` look when TAALTOETS_URL is not set: LM Studio on this computer
DEFAULT_URL = "http://localhost:1234/v1"
#: `run` stops after this many failed answers in a row (the server is gone, or the model fails)
STOP_AFTER = 5
#: the measures that come from the judge; without judgements `score` leaves them out
JUDGED = {
    "writing_errors_per_100",
    "writing_errors_margin",
    "language_errors_per_100",
    "unnatural_per_text",
    "invented_per_text",
    "forbidden_per_text",
}

#: the measures of the result, with their name in the printout
MEASURES = (
    ("fixed_pct", "errors fixed (%)"),
    ("overcorrection_pct", "clean text changed anyway (%)"),
    ("extra_per_text", "extra changes per text"),
    ("facts_pct", "required facts present (%)"),
    ("too_long_pct", "too long (%)"),
    ("form_errors", "errors against u/je"),
    ("writing_errors_per_100", "writing errors per 100 words"),
    ("writing_errors_margin", "  margin from counting (±, 95%)"),
    ("language_errors_per_100", "  of which language errors"),
    ("unnatural_per_text", "unnatural sentences per text"),
    ("invented_per_text", "invented per text"),
    ("forbidden_per_text", "forbidden per text"),
)


def read(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def judgements_path(path: Path) -> Path:
    """Where the check of a run file goes: next to it, `<run>.judgements.json`."""
    return path.with_name(path.stem + ".judgements.json")


def compute(
    data: dict[str, Any], judged: dict[tuple[str, int], Any] | None = None
) -> dict[str, Any]:
    """The result of one file: the same computation as in our own system. Judgements come from
    the run file itself (published runs) or from `judged` (a separate judgements file)."""
    answers = [
        scoring.Answer(
            i,
            a["task_id"],
            a["kind"],
            int(a["round"]),
            a.get("answer") or "",
            a.get("error"),
            (judged or {}).get((a["task_id"], int(a["round"])))
            or (a.get("judgement") or {}).get("output"),
        )
        for i, a in enumerate(data["answers"])
    ]
    return scoring.summarize(tasks.load(data["run"]["task_set"]), answers)


async def server_problem() -> str | None:
    """None if the server behind TAALTOETS_URL answers; otherwise what is wrong, in words."""
    url = os.environ.get("TAALTOETS_URL", DEFAULT_URL).rstrip("/")
    key = os.environ.get("TAALTOETS_API_KEY", "")
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(
                f"{url}/models", headers={"Authorization": f"Bearer {key}"} if key else {}
            )
    except httpx.HTTPError as e:
        return (
            f"no server answers at {url} ({e or type(e).__name__}). Start your server (LM Studio:"
            " Developer > Start server) or set TAALTOETS_URL to its address, ending in /v1."
        )
    if r.status_code in (401, 403):
        return (
            f"the server at {url} wants a key (HTTP {r.status_code}). Set TAALTOETS_API_KEY to"
            " the key of that server."
        )
    return None


@dataclass(frozen=True)
class Temperature:
    """A given --temperature: a number, or None for 'none' (send no temperature)."""

    value: float | None


def temperature(text: str) -> Temperature:
    return Temperature(None if text.lower() == "none" else float(text))


def differs(data: dict[str, Any], args: argparse.Namespace) -> str | None:
    """An existing run file belongs to one model and one setting; starting it with another
    model or setting would mix two runs in one file."""
    info = data.get("run") or {}
    if info.get("model") != args.model:
        return f"it is a run of {info.get('model')}, not of {args.model}. Use another file name."
    if args.task_set and args.task_set != info.get("task_set"):
        return f"it was started with task set {info.get('task_set')}, not {args.task_set}."
    for key in ("provider", "rounds", "temperature"):
        given = getattr(args, key)
        if isinstance(given, Temperature):
            given = given.value
        elif given is None:
            continue
        if given != info.get(key):
            return f"it was started with --{key} {info.get(key)}, not {given}."
    return None


def sha(text: str) -> str:
    """Fingerprint of an answer, so a judgement can only be used for the answer it judged."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


async def anthropic_problem() -> str | None:
    """None if ANTHROPIC_API_KEY is accepted; checked with a free request (the list of models)."""
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    try:
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.get(
                "https://api.anthropic.com/v1/models",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            )
    except httpx.HTTPError as e:
        return f"Anthropic cannot be reached ({e or type(e).__name__})."
    if r.status_code in (401, 403):
        return f"Anthropic does not accept ANTHROPIC_API_KEY (HTTP {r.status_code})."
    return None


async def run(args: argparse.Namespace) -> int:
    path = Path(args.file)
    existing = read(path) if path.is_file() else None
    # a run file keeps its own task set; a new one takes --set (default: the main set)
    name = existing["run"]["task_set"] if existing else args.task_set or tasks.VERSION
    set_ = tasks.load(name)
    if not set_.usable or not (set_.error_texts or set_.writing_tasks):
        print(tasks.report(set_))
        return 1
    if path.is_file():
        data = read(path)
        if problem := differs(data, args):
            print(f"Cannot continue {path}: {problem}")
            return 1
        saved = sum(not a.get("error") for a in data["answers"])
        print(f"Continuing the run of {data['run']['model']} in {path} ({saved} answers saved).")
    else:
        if args.rounds is None:
            args.rounds = runs.ROUNDS if args.provider else runs.ROUNDS_LOCAL
        data = {
            "run": {
                "name": args.name or args.model,
                "model": args.model,
                "provider": args.provider,
                "task_set": set_.version,
                "rounds": args.rounds,
                "temperature": 0.3 if args.temperature is None else args.temperature.value,
                "extra": json.loads(args.extra) if args.extra else None,
                "started_on": date.today().isoformat(),
            },
            "answers": [],
        }
    if problem := await server_problem():
        print(f"Cannot start: {problem}")
        return 1
    info = data["run"]
    data["answers"] = [a for a in data["answers"] if not a.get("error")]
    done = {(a["task_id"], a["round"]) for a in data["answers"]}
    model = {
        "id": 0,
        "model": info["model"],
        "provider": info["provider"],
        "temperature": info["temperature"],
        "extra": info["extra"],
    }
    requests = runs.requests(set_, int(info["rounds"]))
    failed_in_a_row = 0
    for n, req in enumerate(requests, 1):
        if (req.task_id, req.round) in done:
            continue
        out, attempts = await runs.with_attempts(model, req)
        data["answers"].append(
            {
                "task_id": req.task_id,
                "kind": req.kind,
                "round": req.round,
                "prompt": req.prompt,
                "answer": out.get("answer", ""),
                "reasoning": out.get("reasoning"),
                "error": out.get("error"),
                "attempts": attempts,
                "tokens_in": out.get("tokens_in"),
                "tokens_out": out.get("tokens_out"),
                "ttft_ms": out.get("ttft_ms"),
                "duration_ms": out.get("duration_ms", 0),
            }
        )
        write(path, data)
        print(f"{n}/{len(requests)} {req.task_id} round {req.round}: {out.get('error') or 'ok'}")
        failed_in_a_row = failed_in_a_row + 1 if out.get("error") else 0
        if failed_in_a_row >= STOP_AFTER:
            print(
                f"\nStopped: {STOP_AFTER} answers in a row failed (last: {out.get('error')})."
                f" Everything so far is saved in {path}; run the same command again to continue."
            )
            return 1
    print(f"\nDone. Next: python taaltoets.py score {path}")
    return 0


async def judge(args: argparse.Namespace) -> int:
    """The check, apart from the outcome: judgements go to `<run>.judgements.json`."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "Cannot judge: ANTHROPIC_API_KEY is not set. The judge is Claude"
            f" ({judging.JUDGE}), so it needs a key from console.anthropic.com."
            " Judging is optional: `score` gives every measure that code checks without it,"
            " and a run file you send us is judged by us."
        )
        return 1
    if problem := await anthropic_problem():
        print(f"Cannot judge: {problem}")
        return 1
    path = Path(args.file)
    data = read(path)
    out_path = judgements_path(path)
    saved: dict[str, Any] = (
        read(out_path) if out_path.is_file() else {"run_file": path.name, "judgements": []}
    )
    if saved.get("run_file") != path.name:
        print(f"Cannot judge: {out_path} belongs to {saved.get('run_file')}, not to {path.name}.")
        return 1
    # a judgement counts only for the answer it judged (same task, round and text)
    done = {
        (j["task_id"], j["round"], j.get("answer_sha256"))
        for j in saved["judgements"]
        if j.get("output")
    }
    saved["judgements"] = [j for j in saved["judgements"] if j.get("output")]
    failed = 0
    writing = {s.id: s for s in tasks.load(data["run"]["task_set"]).writing_tasks}
    for a in data["answers"]:
        task = writing.get(a["task_id"])
        fingerprint = sha(a.get("answer") or "")
        if task is None or a.get("error") or (a["task_id"], int(a["round"]), fingerprint) in done:
            continue
        prompt = judging.judge_prompt(task, a["prompt"], a["answer"])
        out, attempts = await judging.judge(prompt)
        saved["judgements"].append(
            {
                "task_id": a["task_id"],
                "round": int(a["round"]),
                "answer_sha256": fingerprint,
                "judge": judging.JUDGE,
                "prompt": prompt,
                "output": out.get("output"),
                "error": out.get("error"),
                "attempts": attempts,
                "tokens_in": out.get("tokens_in"),
                "tokens_out": out.get("tokens_out"),
            }
        )
        write(out_path, saved)
        print(f"{a['task_id']} round {a['round']}: {out.get('error') or 'judged'}")
        failed += bool(out.get("error"))
    print(f"\nJudgements in {out_path}. Next: python taaltoets.py score {path}")
    if failed:
        print(f"{failed} answers could not be judged; run judge again to retry them.")
    return 1 if failed else 0


def score(args: argparse.Namespace) -> int:
    for file in args.files:
        path = Path(file)
        data = read(path)
        if not isinstance(data.get("run"), dict) or "answers" not in data:
            print(f"\nSkipped {file}: not a run file (judgements and speed files go with a run).")
            continue
        jpath = judgements_path(path)
        judged = None
        source = None
        if jpath.is_file():
            jdata = read(jpath)
            if jdata.get("run_file") != path.name:
                print(f"\nSkipped {jpath.name}: it belongs to {jdata.get('run_file')}.")
            else:
                answers = {(a["task_id"], int(a["round"])): a for a in data["answers"]}
                js = [
                    j
                    for j in jdata["judgements"]
                    if j.get("output")
                    and (a := answers.get((j["task_id"], j["round"])))
                    and j.get("answer_sha256") == sha(a.get("answer") or "")
                ]
                judged = {(j["task_id"], j["round"]): j["output"] for j in js}
                if stale := len([j for j in jdata["judgements"] if j.get("output")]) - len(js):
                    print(f"\n{stale} judgements in {jpath.name} are for other answers; ignored.")
                judges = ", ".join(sorted({j["judge"] for j in js})) or "-"
                source = f"{jpath.name}, judge {judges}"
        elif any((a.get("judgement") or {}).get("output") for a in data["answers"]):
            inline = {
                str(j) for a in data["answers"] if (j := (a.get("judgement") or {}).get("judge"))
            }
            source = f"in the run file, judge {', '.join(sorted(inline))}"
        u = compute(data, judged)
        t = u["total"]
        good = sum(not a.get("error") for a in data["answers"])
        print(f"\n{data['run']['name']} ({file}): {good} answers")
        print("  checked by code:")
        for key, name in MEASURES:
            if key in JUDGED:
                continue
            per_round = " / ".join(str(r[key]) for r in u["per_round"])
            rounds = f"   per round: {per_round}" if len(u["per_round"]) > 1 else ""
            print(f"    {name:<36} {t[key]!s:>7}{rounds}")
        if not source:
            print("  judged: not yet (optional: `judge`, needs ANTHROPIC_API_KEY)")
            continue
        print(f"  judged ({source}; {t.get('invalid', 0)} points dropped, quote not in the text):")
        for key, name in MEASURES:
            if key not in JUDGED:
                continue
            per_round = " / ".join(str(r[key]) for r in u["per_round"])
            rounds = f"   per round: {per_round}" if len(u["per_round"]) > 1 else ""
            print(f"    {name:<36} {t[key]!s:>7}{rounds}")
    return 0


def verify(args: argparse.Namespace) -> int:
    wrong = 0
    # an own run (run) has no stored result to compare with
    everything = [(path, read(path)) for path in sorted((ROOT / "results").glob("*/*.json"))]
    files = [(path, data) for path, data in everything if "result" in data]
    for path, data in files:
        u = compute(data)
        graded = [r.get("result") for r in u["answers"]]
        same = (
            u["total"] == data["result"]["total"]
            and u["per_round"] == data["result"]["per_round"]
            and graded == [a.get("graded") for a in data["answers"]]
        )
        wrong += not same
        print(f"{'ok      ' if same else 'DIFFERS '}  {path.relative_to(ROOT)}")
    print(f"\n{len(files) - wrong} of {len(files)} files match the code.")
    return 1 if wrong or not files else 0


def build_overview(args: argparse.Namespace) -> int:
    rows = overview.build(ROOT)
    print(f"{len(rows)} runs in results/overview.csv and results/overview.json")
    return 0 if rows else 1


async def measure_speed(args: argparse.Namespace) -> int:
    if problem := await server_problem():
        print(f"Cannot measure: {problem}")
        return 1
    model = {
        "id": 0,
        "model": args.model,
        "provider": args.provider,
        "temperature": args.temperature,
        "extra": None,
    }
    try:
        warm = await runs.ask(model, speed.WARMUP_PROMPT)
        out = await runs.ask(model, speed.MEASURE_PROMPT)
    except Exception as e:  # noqa: BLE001 - one clear line instead of a traceback
        print(f"Measuring {args.model} failed: {e or type(e).__name__}")
        return 1
    m = {
        "model": args.model,
        "name": args.name or args.model,
        "prompt": speed.MEASURE_PROMPT,
        "warmup_ms": warm["duration_ms"],
        "tokens_in": out["tokens_in"],
        "tokens_out": out["tokens_out"],
        "ttft_ms": out["ttft_ms"],
        "duration_ms": out["duration_ms"],
        "measured_on": date.today().isoformat(),
    }
    m["tokens_per_second"] = speed.tokens_per_second(m)
    bare = re.sub(r"[^a-z0-9]+", "-", args.model.lower()).strip("-")
    write(ROOT / "results" / "own" / f"speed-{bare}.json", m)
    if m["tokens_out"] is None:
        print(
            f"{args.model}: the server sent no token count, so no tokens/s. With --provider we do"
            " not ask for it; leave --provider out for a local server."
        )
        return 1
    first = (m["ttft_ms"] or 0) / 1000
    print(f"{args.model}: {m['tokens_per_second']} tokens/s, first token after {first:.1f} s")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Taaltoets Nederlands")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check the task sets")
    r = sub.add_parser("run", help="have a model do the tasks")
    r.add_argument("model")
    r.add_argument("file")
    r.add_argument(
        "--provider",
        default=None,
        help="name of an online API, only a label (empty = local server; then the token count"
        " is asked along)",
    )
    r.add_argument(
        "--rounds",
        type=int,
        default=None,
        help=f"how often the task set is done (default {runs.ROUNDS_LOCAL}, with --provider"
        f" {runs.ROUNDS})",
    )
    r.add_argument(
        "--temperature",
        type=temperature,
        default=None,
        help="default 0.3; 'none' sends no temperature (for models that refuse one, e.g. Claude"
        " 5.5)",
    )
    r.add_argument("--name", default=None, help="readable model name")
    r.add_argument("--extra", default=None, help="extra fields for the request, as JSON")
    r.add_argument(
        "--set",
        dest="task_set",
        default=None,
        help=f"task set: {tasks.VERSION} (default) or an extra set: {', '.join(tasks.EXTRA_SETS)}",
    )
    j = sub.add_parser(
        "judge", help="optional: have Claude judge the writing answers (needs ANTHROPIC_API_KEY)"
    )
    j.add_argument("file")
    s = sub.add_parser("score", help="compute the result")
    s.add_argument("files", nargs="+")
    sub.add_parser("verify", help="recompute every published result")
    sub.add_parser("overview", help="write the overview files and the README table")
    m = sub.add_parser("speed", help="measure the writing speed of a model")
    m.add_argument("model")
    m.add_argument("--provider", default=None, help="name of an online API (empty = local)")
    m.add_argument("--temperature", type=float, default=0.3)
    m.add_argument("--name", default=None, help="readable model name")
    args = p.parse_args(argv)
    if args.command == "check":
        sets = [tasks.load(name) for name in (tasks.VERSION, *tasks.EXTRA_SETS)]
        print("\n\n".join(tasks.report(set_) for set_ in sets))
        return 0 if all(set_.usable for set_ in sets) else 1
    if args.command == "run":
        return asyncio.run(run(args))
    if args.command == "judge":
        return asyncio.run(judge(args))
    if args.command == "score":
        return score(args)
    if args.command == "overview":
        return build_overview(args)
    if args.command == "speed":
        return asyncio.run(measure_speed(args))
    return verify(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
