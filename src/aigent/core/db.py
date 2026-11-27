"""No database in this stand-alone version: results live in JSON files (see taaltoets.py). The
functions in `aigent.taaltoets` that use the database (queue, saving) do not run here."""

from typing import Any


def __getattr__(name: str) -> Any:
    raise RuntimeError(f"db.{name}: this stand-alone version has no database; use taaltoets.py")
