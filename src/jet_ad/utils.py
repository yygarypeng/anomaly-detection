"""Shared configuration helpers."""

from pathlib import Path

import yaml


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
