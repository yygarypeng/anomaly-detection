"""Paths and loaders for preprocessed jet data."""

import os
from pathlib import Path


def split_paths(filenames: dict[str, str]) -> dict[str, Path]:
    """Resolve the split files without opening the dataset."""
    root = os.getenv("JET_AD_DATA_ROOT")
    if not root:
        raise SystemExit("Set JET_AD_DATA_ROOT in .env or your shell.")
    return {split: Path(root).expanduser() / name for split, name in filenames.items()}
