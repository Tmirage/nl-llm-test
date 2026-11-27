"""Taaltoets: separate speed measurement per local model on the Studio.

One short prompt is enough to measure the writing speed, as long as nothing else runs; the
result is published with the runs, because people want to know it.

Per model two requests, with the settings of /chat:
- warm up (`WARMUP_PROMPT`): loads the model if it is not in memory yet; the duration is the
  load time (only meaningful if the model was not loaded already);
- measure (`MEASURE_PROMPT`): one short writing brief. From it follow the time to first token
  and the writing speed: tokens out (reasoning included) divided by the time after the first
  token.

Afterwards the model is unloaded, as after a run (`runs.unload`). The measurement refuses to
start while a local run is running or queued: it would disturb the run and be wrong itself.
Whether an agent or /chat uses the Studio at that moment, it cannot see. It is a short script of
its own, not a run in the worker:

    docker compose exec -T app python -m aigent.taaltoets.speed measure [model ...]
    docker compose exec -T app python -m aigent.taaltoets.speed list

Without models: every local model with a finished run that is still in LM Studio.

Dependencies: chat.service, core.db, core.llm, taaltoets.runs.
"""

import asyncio
import sys
from collections.abc import AsyncIterator
from typing import Any

from ..core import db, llm
from . import runs

#: warm-up request (Dutch, part of the test): as short as possible, only to get the model loaded
WARMUP_PROMPT = "Antwoord met alleen het woord: klaar"
#: the measurement (Dutch, part of the test): one short writing brief, the same for every model
MEASURE_PROMPT = (
    "Schrijf in ongeveer 150 woorden een uitnodiging voor een buurtbarbecue op zaterdag om vijf "
    "uur in het park. Geef alleen de tekst."
)


def tokens_per_second(m: dict[str, Any]) -> float | None:
    """Writing speed: tokens out divided by the time after the first token."""
    if not m.get("tokens_out"):
        return None
    ms = int(m["duration_ms"]) - int(m.get("ttft_ms") or 0)
    ms = ms if ms > 0 else int(m["duration_ms"])
    return round(1000 * int(m["tokens_out"]) / ms, 1) if ms > 0 else None


async def _local_models() -> list[str]:
    rows = await db.fetch(
        "SELECT DISTINCT model FROM taaltoets_runs WHERE provider IS NULL AND status = 'done' "
        "ORDER BY model"
    )
    return [r["model"] for r in rows]


async def _run_active() -> bool:
    return bool(
        await db.fetchval(
            "SELECT count(*) FROM taaltoets_runs WHERE provider IS NULL "
            "AND status IN ('running', 'queued')"
        )
    )


async def _save(m: dict[str, Any]) -> None:
    await db.execute(
        "INSERT INTO taaltoets_speed (model, prompt, was_loaded, load_ms, tokens_in, "
        "tokens_out, ttft_ms, duration_ms, model_info) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        m["model"],
        m["prompt"],
        m["was_loaded"],
        m["load_ms"],
        m["tokens_in"],
        m["tokens_out"],
        m["ttft_ms"],
        m["duration_ms"],
        db.jsonb(m["model_info"]) if m["model_info"] else None,
    )


async def measure_model(model: str) -> dict[str, Any] | None:
    """Measures one local model and saves the measurement; None if it is no longer in LM
    Studio."""
    from ..chat import service  # lazy, as in runs.start

    catalog = await llm.lmstudio_catalog()
    info = runs.model_info(model, catalog)
    if info is None:
        return None
    key = model.partition("@")[0]
    was_loaded = any(m.get("key") == key and m.get("loaded_instances") for m in catalog)
    temperature, extra = service.settings_for(model, None)
    run = {"id": 0, "model": model, "provider": None, "temperature": temperature, "extra": extra}
    try:
        warm = await runs.ask(run, WARMUP_PROMPT)
        out = await runs.ask(run, MEASURE_PROMPT)
    finally:
        await runs.unload(run)
    measurement = {
        "model": model,
        "prompt": MEASURE_PROMPT,
        "was_loaded": was_loaded,
        "load_ms": warm["duration_ms"],
        "tokens_in": out["tokens_in"],
        "tokens_out": out["tokens_out"],
        "ttft_ms": out["ttft_ms"],
        "duration_ms": out["duration_ms"],
        "model_info": info,
    }
    await _save(measurement)
    return measurement


async def measure(models: list[str]) -> AsyncIterator[tuple[str, dict[str, Any] | str]]:
    """Measures the models one by one; per model the measurement or why it did not work."""
    if await _run_active():
        raise ValueError("A local run is running or queued; measure when the Studio is free.")
    for model in models or await _local_models():
        try:
            measurement = await measure_model(model)
        except Exception as exc:
            yield model, str(exc) or type(exc).__name__
            continue
        yield model, measurement or "no longer in LM Studio"


async def latest() -> dict[str, dict[str, Any]]:
    """The latest measurement per model."""
    rows = await db.fetch(
        "SELECT DISTINCT ON (model) * FROM taaltoets_speed ORDER BY model, created_at DESC"
    )
    return {r["model"]: dict(r) for r in rows}


def _line(model: str, m: dict[str, Any] | str) -> str:
    if isinstance(m, str):
        return f"{model}: {m}"
    load = "already loaded" if m["was_loaded"] else f"load {m['load_ms'] / 1000:.0f} s"
    return (
        f"{model}: {tokens_per_second(m)} tokens/s, first token after "
        f"{(m['ttft_ms'] or 0) / 1000:.1f} s, {m['tokens_out']} tokens, {load}"
    )


async def _cli(args: list[str]) -> None:
    await db.open_pool()
    try:
        if args[:1] == ["measure"]:
            async for model, m in measure(args[1:]):
                print(_line(model, m), flush=True)
        elif args[:1] == ["list"]:
            for model, m in (await latest()).items():
                print(_line(model, m))
        else:
            print((__doc__ or "").split("\n\n")[-3])
    finally:
        await db.close_pool()


if __name__ == "__main__":
    asyncio.run(_cli(sys.argv[1:]))
