"""No worker in this stand-alone version; see taaltoets.py."""

from typing import Any


def __getattr__(name: str) -> Any:
    raise RuntimeError(f"wake.{name}: this stand-alone version has no worker; use taaltoets.py")
