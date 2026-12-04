"""Running reservoir conditions and storing one row per run.

One RUN = one (dataset, N, method, seed) with fixed neuron parameters:
generate the reservoir, turn TRAIN and TEST into spike counts, fit the readout
(lambda chosen on the seed's validation split), score TEST once.

A TUNING run is the same up to the readout but uses TRAIN only: it records the
validation Macro-F1 and never computes a test score, so the test set cannot
influence the choice of neuron parameters (`run_tuning`, `select_params`).

Results are appended to a CSV under `artifacts/results/` after every run, so an
interrupted grid resumes where it stopped. Every row records `code_version`, a
hash of the source files that determine the result. A row whose version differs
from the current code is STALE: it is recomputed, never silently kept. (v1 kept
stale rows because it resumed on the condition alone.)
"""

import hashlib
import os
from pathlib import Path

import pandas as pd

from edgesnn.data_utils import make_datasets
from edgesnn.generators import generate_reservoir
from edgesnn.models.frozen_reservoir import FrozenReservoir
from edgesnn.readout import classification_metrics, fit_readout

_PACKAGE_DIR = Path(__file__).resolve().parent
_RESULT_SOURCES = ("data_utils.py", "generators.py", "models/frozen_reservoir.py",
                   "readout.py", "experiment.py")

KEY_COLUMNS = ["dataset", "n", "method", "seed", "p_c", "leak", "threshold"]


def code_version():
    """Short hash of every source file that can change a result row."""
    h = hashlib.sha256()
    for name in _RESULT_SOURCES:
        h.update((_PACKAGE_DIR / name).read_bytes())
    return h.hexdigest()[:12]


_DATA = {}


def _load(dataset, data_dir):
    """TRAIN/TEST of a dataset, loaded once per process."""
    if dataset not in _DATA:
        _DATA[dataset] = make_datasets(data_dir, dataset)
    return _DATA[dataset]


def run_one(dataset, n, method, seed, leak, threshold, p_c=0.1, data_dir="Data"):
    """One run -> one flat result row (a dict)."""
    train, test = _load(dataset, data_dir)
    reservoir = generate_reservoir(n, method, seed, p_c=p_c)
    frozen = FrozenReservoir(reservoir, leak, threshold)

    x_train, rate_train = frozen.spike_counts(train.x)
    x_test, rate_test = frozen.spike_counts(test.x)

    readout, info = fit_readout(x_train, train.y, train.num_classes, seed)
    test_scores = classification_metrics(test.y.numpy(), readout.predict(x_test.numpy()))

    return {
        "dataset": dataset, "n": int(n), "method": method, "seed": int(seed),
        "p_c": float(p_c), "leak": float(leak), "threshold": float(threshold),
        "num_connections": reservoir.num_connections,
        "lambda": info["lambda"], "val_macro_f1": info["val_macro_f1"],
        "test_macro_f1": test_scores["macro_f1"], "test_accuracy": test_scores["accuracy"],
        "firing_rate_train": rate_train, "firing_rate_test": rate_test,
        "code_version": code_version(),
    }


def run_tuning(dataset, n, method, seed, leak, threshold, p_c=0.1, data_dir="Data"):
    """One tuning run: TRAIN only -> validation Macro-F1. No test score."""
    train, _ = _load(dataset, data_dir)
    reservoir = generate_reservoir(n, method, seed, p_c=p_c)
    x_train, rate_train = FrozenReservoir(reservoir, leak, threshold).spike_counts(train.x)
    _, info = fit_readout(x_train, train.y, train.num_classes, seed)
    return {
        "dataset": dataset, "n": int(n), "method": method, "seed": int(seed),
        "p_c": float(p_c), "leak": float(leak), "threshold": float(threshold),
        "lambda": info["lambda"], "val_macro_f1": info["val_macro_f1"],
        "firing_rate_train": rate_train, "code_version": code_version(),
    }


def select_params(tuning):
    """Per (dataset, n): the (leak, threshold) with the best MEAN validation
    Macro-F1 over the tuning seeds. Returns one row per cell."""
    means = (tuning.groupby(["dataset", "n", "leak", "threshold"], as_index=False)
             .agg(val_macro_f1=("val_macro_f1", "mean"),
                  firing_rate_train=("firing_rate_train", "mean")))
    best = means.loc[means.groupby(["dataset", "n"])["val_macro_f1"].idxmax()]
    return best.reset_index(drop=True)


def _key(row):
    return tuple(float(row[c]) if c in ("p_c", "leak", "threshold") else
                 int(row[c]) if c in ("n", "seed") else str(row[c])
                 for c in KEY_COLUMNS)


def run_grid(csv_path, conditions, data_dir="Data", verbose=True, runner=run_one):
    """Run every condition (a list of dicts with the KEY_COLUMNS) not yet in
    `csv_path` with the current code version. Returns the full result frame.
    `runner` is `run_one` (main runs) or `run_tuning` (train-only tuning runs).
    """
    csv_path = Path(csv_path)
    version = code_version()
    rows = []
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        stale = old["code_version"] != version
        if stale.any() and verbose:
            print(f"[grid] {int(stale.sum())} rows from older code -> recomputed")
        rows = old[~stale].to_dict("records")
    done = {_key(r) for r in rows}

    todo = [c for c in conditions if _key(c) not in done]
    if verbose:
        print(f"[grid] {len(conditions) - len(todo)} of {len(conditions)} already done "
              f"(code {version}); running {len(todo)}")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(todo, 1):
        rows.append(runner(data_dir=data_dir, **c))
        pd.DataFrame(rows).to_csv(csv_path, index=False)   # rewrite: resumable
        if verbose and (i % 20 == 0 or i == len(todo)):
            print(f"[grid] {i}/{len(todo)}")

    if not todo:   # still drop stale rows from the file
        pd.DataFrame(rows, columns=None).to_csv(csv_path, index=False)
    return pd.DataFrame(rows)
