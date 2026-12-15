# Jet Anomaly Detection

Neural network studies for jet anomaly detection in high-energy physics.

## Setup

Run these commands from the project root inside the NVIDIA PyTorch container:

```sh
python -m pip install -e .
cp .env.example .env
```

For development, use `python -m pip install -e ".[dev]"` instead to include
Ruff, pytest and Optuna Dashboard.

Set `JET_AD_DATA_ROOT` in `.env` to the container path for your preprocessed HDF5 files.
Set `JET_AD_OUTPUT_ROOT` to store results somewhere other than `outputs/`.

## Project layout

| Path | Purpose |
| --- | --- |
| `configs/data.yaml` | Train, validation and test filenames relative to the data root |
| `configs/train.yaml` | Model and training defaults |
| `configs/sweep.yaml` | Optuna search space and validation objective |
| `src/jet_ad/data.py` | Resolve split paths and load preprocessed jets |
| `src/jet_ad/models/` | Define one network per file |
| `src/jet_ad/losses.py` | Define loss functions |
| `src/jet_ad/training.py` | Share training and validation between runs and sweeps |
| `src/jet_ad/evaluation.py` | Compute anomaly scores and metrics |
| `src/jet_ad/plotting.py` | Plot results |
| `src/jet_ad/utils.py` | Shared helpers |
| `scripts/` | Command-line entry points |
| `notebooks/` | Explore data and results |
| `tests/` | Check reusable code |
| `outputs/` | Local checkpoints, plots and studies (ignored by Git) |

## Preview a run

```sh
python scripts/train.py
python scripts/sweep.py
python scripts/evaluate.py --checkpoint outputs/best.pt
```

Use `--config` to select a different YAML file. These commands only preview settings.
The sweep samples one Optuna trial in memory. Training and evaluation are placeholders.
