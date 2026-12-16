"""Extrapolation MSE on plucks of the full-spectrum runs of SM γ=340, κ=0, modal, for
every training set: plucks, IR mix, impulses only and random fields only.

All runs use the same 30 plucks (the extrapolation set of SM, modal, plucks), with the
normalisation of the run's own training set, in two amplitudes:
  - "as generated": the raw plucks. With the normalisation of an FTM training set, their
    RMS is about 1/500 of the training data;
  - "matched": the raw plucks multiplied by one factor per run (the same for both
    channels, so the data stays a solution of the linear PDE): the displacement std of the
    run's training set over the displacement RMS of the plucks in steps 0-39.
Writes pluck_extrapolation_mse.feather in the sweep directory (the columns of
long_term_mse.feather, ic_type "pluck", and "amplitude") and prints the relative MSE
(ic_split.py) by training set, for each amplitude.

Expects the datasets in the directory "datasets" next to the sweep directory, as in
$FA2023_OUTPUT.

Usage, from the repository root:
    uv run python docs/results/pluck_extrapolation.py $FA2023_OUTPUT/fullspectrumsweep
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ic_split  # noqa: E402
import long_term_mse  # noqa: E402
from platefno.util.eval import get_run_dirs  # noqa: E402

PLUCKS = f"ic_pluck-n_{long_term_mse.NUM_ICS}-steps_{long_term_mse.NUM_STEPS}-seed_5.npy"
TRAINING_STEPS = 40


def matched_scale(run_dir, plucks_rms):
    """Displacement std of the run's training set over the displacement RMS of the plucks."""
    std = OmegaConf.load(Path(run_dir) / "model" / "data_stats.yaml").std
    return float(std[0]) / plucks_rms


def main(sweep):
    sweep = Path(sweep)
    path = sweep.parent / "datasets" / ic_split.MODAL / PLUCKS
    plucks = np.load(path, mmap_mode="r")
    plucks_rms = float(np.sqrt(np.mean(np.asarray(plucks[:, :TRAINING_STEPS, ..., 0], dtype=np.float64) ** 2)))
    frames = []
    for dataset, ic_train in ic_split.TRAINING:
        if dataset != ic_split.MODAL:
            continue
        for run_dir in sorted(get_run_dirs(sweep / dataset / f"ic_{ic_train}")):
            if "full_spectrum_True" not in run_dir:
                continue
            for amplitude, scale in (("as generated", 1.0), ("matched", matched_scale(run_dir, plucks_rms))):
                df = long_term_mse.run_rows(run_dir, path=str(path), scale=scale)
                df["amplitude"] = amplitude
                frames.append(df)
            print(run_dir, f"matched scale {scale:.4g}", flush=True)
    df = pd.concat(frames, ignore_index=True)[long_term_mse.COLUMNS + ["amplitude"]]
    df.to_feather(sweep / "pluck_extrapolation_mse.feather")
    for amplitude, rows in df.groupby("amplitude"):
        ic_split.print_tables(ic_split.select(rows), f"RELATIVE MSE ON PLUCKS, {amplitude.upper()}")


if __name__ == "__main__":
    main(sys.argv[1])
