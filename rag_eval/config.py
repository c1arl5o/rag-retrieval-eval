"""Typed access to config/config.yaml. Load once, pass the object around."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"


class Config(dict):
    """Thin dict wrapper allowing attribute access: cfg.embedding['model']."""

    __getattr__ = dict.get


def load_config(path: Path | str = CONFIG_PATH) -> Config:
    with open(path, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return Config(raw)
