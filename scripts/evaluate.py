"""Preview the checkpoint and test data for evaluation."""

import argparse
from pathlib import Path

from jet_ad.training import load_train_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    config = load_train_config(args.config)
    print(f"Evaluation preview: {args.checkpoint} on {config['data']['test']}")


if __name__ == "__main__":
    main()
