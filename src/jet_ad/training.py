"""Shared training configuration and training loop."""

import os
from pathlib import Path

from dotenv import load_dotenv

from .data import split_paths
from .utils import read_yaml


def load_train_config(path: Path) -> dict:
    """Use the same settings for a single run and an Optuna trial."""
    load_dotenv(".env")
    config = read_yaml(path)
    config["data"] = split_paths(read_yaml(path.parent / config["data"]))
    config["output_dir"] = Path(os.getenv("JET_AD_OUTPUT_ROOT", "outputs")).expanduser()
    return config
