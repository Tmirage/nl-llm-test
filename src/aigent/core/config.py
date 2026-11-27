"""Settings: only where the task sets live (`config/taaltoets/<version>/`)."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    config_dir: Path = ROOT / "config"


def settings() -> Settings:
    return Settings()
