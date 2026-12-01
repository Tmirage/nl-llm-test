"""Taaltoets: the overview of all published runs, made from the run files alone.

The test must be rerunnable and give data that anyone can use on a web page; a page makes no numbers
of its own. So the overview that a web page shows is made by the test code, from the files in
`results/`, and anyone with the shareable repo makes the same files (`python taaltoets.py
overview`):

- `results/overview.csv`: one row per run with the measures of `scoring` (`row`);
- `results/overview.json`: the same rows plus `per_category` per run, and `categories`: per error
  category the mean of the models' fixed_pct, every model counted once (`scoring.across_models`);
- the results table in the README, between `RESULTS_BEGIN` and `RESULTS_END`;
- per extra set (`tasks.EXTRA_SETS`, such as "data1") its own rows under `extra_sets` in
  overview.json and its own README table between `<!-- RESULTS:<set>:BEGIN -->` and `:END -->`.

Nothing is computed here that `scoring` does not already compute: the numbers are copied from the
stored result of each run file, which `taaltoets.py verify` recomputes from the answers. `updated`
is the latest finish date of the runs, not today's date, so building twice gives the same files.

Dependencies: taaltoets.scoring, taaltoets.tasks.
"""

import csv
import json
from pathlib import Path
from typing import Any

from . import scoring, tasks

#: the results table goes into the README between these lines
RESULTS_BEGIN = "<!-- RESULTS:BEGIN -->"
RESULTS_END = "<!-- RESULTS:END -->"
#: bytes per GB for the model size (decimal, as LM Studio and Finder show it)
BYTES_PER_GB = 1e9
#: readable name of each online provider, shown where a model ran (the source, not just "API")
PROVIDER_NAMES = {"mistral": "Mistral", "anthropic": "Anthropic", "openai": "OpenAI"}
#: the measures of `scoring` that go into the overview, in this order
MEASURES = (
    "fixed_pct",
    "overcorrection_pct",
    "clean_changed_words_pct",
    "clean_changed_format_pct",
    "extra_per_text",
    "facts_pct",
    "too_long_pct",
    "form_errors",
    "writing_errors_per_100",
    "writing_errors_margin",
    "writing_errors_n",
    "language_errors_per_100",
    "unnatural_per_text",
    "invented_per_text",
    "forbidden_per_text",
)


def run_files(results: Path, pattern: str = "v*") -> list[tuple[Path, dict[str, Any]]]:
    """The published run files (`results/<task set>/rNN-*.json`, with a stored result) of the
    task sets whose directory matches `pattern` (the main sets by default); own runs in
    `results/own/` are left out until they are added as a published run."""
    files = []
    for path in sorted(results.glob(f"{pattern}/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "result" in data:
            files.append((path, data))
    return files


def row(data: dict[str, Any], file: str) -> dict[str, Any]:
    """One run in the overview: who, how big, how fast, and the measures of `scoring`."""
    run, total = data["run"], data["result"]["total"]
    info, speed = run.get("model_info") or {}, data.get("speed") or {}
    size = info.get("size_bytes")
    return {
        "id": Path(file).name.split("-")[0],
        "model": run["name"],
        "model_id": run["model"],
        "provider": run["provider"],
        "provider_name": PROVIDER_NAMES.get(run["provider"], run["provider"])
        if run["provider"]
        else None,
        "local": not run["provider"],
        "weights_gb": round(size / BYTES_PER_GB, 1) if size else None,
        "quantization": info.get("quantization"),
        "params": info.get("params"),
        "format": info.get("format"),
        "tokens_per_second": speed.get("tokens_per_second"),
        "first_token_s": speed.get("first_token_s"),
        "load_s": speed.get("load_s"),
        "rounds": run["rounds"],
        "answers_good": data["counts"]["good"],
        "answers_expected": data["counts"]["expected"],
        **{m: total.get(m) for m in MEASURES},
        "median_seconds_per_answer": data["counts"]["median_duration_s"],
        "task_set": run["task_set"],
        "finished_on": run["finished_on"],
        "file": file,
    }


def _cell(value: Any, unit: str = "") -> str:
    return "–" if value is None else f"{value}{unit}"


def _errors(r: dict[str, Any]) -> str:
    """Writing errors per 100 words with their margin, one decimal: the count does not carry
    more."""
    errors, margin = r["writing_errors_per_100"], r.get("writing_errors_margin")
    if errors is None:
        return "–"
    return f"{errors:.1f}" if margin is None else f"{errors:.1f} ± {margin:.1f}"


def _where(r: dict[str, Any]) -> str:
    return "local" if r["local"] else f"{r['provider_name']} API"


def table(rows: list[dict[str, Any]]) -> str:
    """The results as a Markdown table for the README, best corrector on top."""
    head = (
        "| Model | Runs on | Weights | Quantisation | Tokens/s | Errors fixed "
        "| Clean text changed (words / format only) | Facts included "
        "| Writing errors per 100 words | Of which language errors | Invented per text "
        "| Answers |\n"
        "|---|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|"
    )
    lines = [
        f"| [{r['model']}]({r['file']}) | {_where(r)} "
        f"| {_cell(r['weights_gb'], ' GB')} | {_cell(r['quantization'])} "
        f"| {_cell(r['tokens_per_second'])} | {_cell(r['fixed_pct'], '%')} "
        f"| {_cell(r['overcorrection_pct'], '%')} ({_cell(r['clean_changed_words_pct'], '%')} / "
        f"{_cell(r['clean_changed_format_pct'], '%')}) | {_cell(r['facts_pct'], '%')} "
        f"| {_errors(r)} | {_cell(r['language_errors_per_100'])} | {_cell(r['invented_per_text'])} "
        f"| {r['answers_good']}/{r['answers_expected']} |"
        for r in rows
    ]
    return "\n".join([head, *lines])


def writing_table(rows: list[dict[str, Any]]) -> str:
    """The results of an extra set with only writing tasks, fewest writing errors on top."""
    head = (
        "| Model | Runs on | Weights | Writing errors per 100 words | Of which language errors "
        "| Invented per text | Broken rules per text | Facts included | Answers |\n"
        "|---|---|--:|--:|--:|--:|--:|--:|--:|"
    )
    lines = [
        f"| [{r['model']}]({r['file']}) | {_where(r)} | {_cell(r['weights_gb'], ' GB')} "
        f"| {_errors(r)} | {_cell(r['language_errors_per_100'])} | {_cell(r['invented_per_text'])} "
        f"| {_cell(r['forbidden_per_text'])} | {_cell(r['facts_pct'], '%')} "
        f"| {r['answers_good']}/{r['answers_expected']} |"
        for r in rows
    ]
    return "\n".join([head, *lines])


def _between(text: str, begin: str, end: str, content: str) -> str:
    """`text` with `content` between the marker lines `begin` and `end`, if both are there."""
    before, found, rest = text.partition(begin)
    _, found_end, after = rest.partition(end)
    return f"{before}{begin}\n{content}\n{end}{after}" if found and found_end else text


def _fewest_errors(r: dict[str, Any]) -> tuple[bool, float, str]:
    errors = r["writing_errors_per_100"]
    return (errors is None, errors or 0.0, r["model"])


def build(root: Path) -> list[dict[str, Any]]:
    """Writes overview.csv, overview.json and the README tables under `root` (the shareable
    repo) from its run files; returns the rows of the main set."""
    results = root / "results"
    files = run_files(results)
    rows = [row(data, path.relative_to(root).as_posix()) for path, data in files]
    order = sorted(range(len(rows)), key=lambda i: (-(rows[i]["fixed_pct"] or 0), rows[i]["model"]))
    rows = [rows[i] for i in order]
    totals = [files[i][1]["result"]["total"] for i in order]
    results.mkdir(parents=True, exist_ok=True)
    with (results / "overview.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["model"])
        w.writeheader()
        w.writerows(rows)
    # extra sets (tasks.EXTRA_SETS): their own rows, fewest writing errors on top
    extra = {
        name: sorted(
            (row(d, p.relative_to(root).as_posix()) for p, d in run_files(results, name)),
            key=_fewest_errors,
        )
        for name in tasks.EXTRA_SETS
    }
    dates = [r["finished_on"] or "" for r in [*rows, *(r for xs in extra.values() for r in xs)]]
    overview = {
        "updated": max(dates, default=None) or None,
        "models": [
            {**r, "per_category": t.get("per_category") or {}}
            for r, t in zip(rows, totals, strict=True)
        ],
        "categories": [{"category": c, **v} for c, v in scoring.across_models(totals).items()],
        "extra_sets": extra,
    }
    (results / "overview.json").write_text(
        json.dumps(overview, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    readme = root / "README.md"
    if readme.is_file():
        text = _between(readme.read_text(encoding="utf-8"), RESULTS_BEGIN, RESULTS_END, table(rows))
        for name, xs in extra.items():
            begin, end = f"<!-- RESULTS:{name}:BEGIN -->", f"<!-- RESULTS:{name}:END -->"
            text = _between(text, begin, end, writing_table(xs))
        readme.write_text(text, encoding="utf-8")
    return rows
