"""Preview the settings for one training run."""

import argparse
from pathlib import Path
from pprint import pprint

from jet_ad.training import load_train_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    args = parser.parse_args()

    config = load_train_config(args.config)
    print("Training preview:")
    pprint(config, sort_dicts=False)


if __name__ == "__main__":
    main()
