"""Preview one Optuna trial using the training defaults and search space."""

import argparse
from pathlib import Path
from pprint import pprint

import optuna

from jet_ad.training import load_train_config
from jet_ad.utils import read_yaml


def suggest_params(trial: optuna.Trial, search_space: dict) -> dict:
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unsupported search type for {name}: {spec['type']}")
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sweep.yaml"))
    args = parser.parse_args()

    sweep = read_yaml(args.config)
    config = load_train_config(args.config.parent / sweep["base"])
    study = optuna.create_study(
        study_name=sweep["study_name"],
        direction=sweep["direction"],
        sampler=optuna.samplers.TPESampler(seed=config["seed"]),
    )
    params = suggest_params(study.ask(), sweep["search_space"])
    print(f"Sweep preview: {sweep['direction']} {sweep['metric']} over {sweep['n_trials']} trials")
    pprint(config | params, sort_dicts=False)


if __name__ == "__main__":
    main()
