"""Print the result tables of the compiled report as Markdown.

Reads, under the sweep directory (e.g. $FA2023_OUTPUT/fullspectrumsweep):
  - crossval_total.feather: validation MSE (validate_2d_plate.py on the whole sweep), on
    the validation set of the run's own initial conditions (validate_2d_plate.py evaluates
    no other);
  - every divergence.feather: rate of diverging runs (evaluate_extrapolation.py, on the
    whole sweep or on subdirectories; duplicate runs are counted once);
  - long_term_mse.feather: per-step extrapolation MSE of every run, model and IC, and of
    a zero prediction (long_term_mse.py in this directory, on the whole sweep).

A variant that was not run (the original spectrum of the datasets with impulses only or
random fields only) shows "–".

Formats: mean (std) with the std rounded to one significant figure (two if its leading
digit is 1) and the mean rounded to the same decimal place; mean [min, max] with two
decimals for the rate of diverging runs (its resolution is 1/60); median [min, max] with
two significant figures for the MSE at a step.

Usage, from the repository root:
    uv run python docs/results/tables.py $FA2023_OUTPUT/fullspectrumsweep
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = [(False, True), (True, True), (False, False), (True, False)]  # (full spectrum, joint clipping)
HEADER = ["Original, joint", "Full, joint", "Original, separate", "Full, separate"]
MODELS = {"gru": "FGRU", "rnn": "FRNN", "ref": "REF"}
# (data.name, initial conditions) -> label, in the order of the tables
DATASETS = {
    ("gamma_1.0-kappa_0.1-damping_freqdependent", "pluck"): "SM γ=1, κ=0.1",
    ("gamma_1.0-kappa_1.0-damping_freqdependent", "pluck"): "SM γ=1, κ=1",
    ("gamma_100.0-kappa_0.1-damping_freqdependent", "pluck"): "SM γ=100, κ=0.1",
    ("gamma_100.0-kappa_1.0-damping_freqdependent", "pluck"): "SM γ=100, κ=1",
    ("gamma_340.0-kappa_0.0-damping_nodamping", "pluck"): "SM γ=340, κ=0, FD, plucks",
    ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping", "pluck"): "SM γ=340, κ=0, modal, plucks",
    ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping", "ftm_impulse_random"): "SM γ=340, κ=0, modal, IR mix",
    # Full spectrum only (tasks 193-216); evaluated on the extrapolation set of the IR mix
    ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping", "ftm_impulse"): "SM γ=340, κ=0, modal, impulses",
    ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping", "ftm_random"): "SM γ=340, κ=0, modal, random fields",
    ("wave2d_ftm", "impulse_random"): "AW, FTM, IR mix",
}
# Values of the paper's tables (validation MSE of the displacement, mean (std); rate of
# diverging runs, mean [min, max]); * excludes a single diverging evaluation
PAPER_VALIDATION = {
    ("SM γ=1, κ=0.1", "gru"): "0.0007 (0.0001)", ("SM γ=1, κ=0.1", "rnn"): "0.0028 (0.0024)",
    ("SM γ=1, κ=0.1", "ref"): "0.0019 (0.0009)", ("SM γ=1, κ=1", "gru"): "0.0039 (0.0007)",
    ("SM γ=1, κ=1", "rnn"): "0.0020 (0.0014)", ("SM γ=1, κ=1", "ref"): "0.0023 (0.0005)*",
    ("SM γ=100, κ=0.1", "gru"): "0.0050 (0.0002)", ("SM γ=100, κ=0.1", "rnn"): "0.0011 (0.0007)",
    ("SM γ=100, κ=0.1", "ref"): "0.0017 (0.0002)", ("SM γ=100, κ=1", "gru"): "0.0072 (0.0002)",
    ("SM γ=100, κ=1", "rnn"): "0.0012 (0.0003)", ("SM γ=100, κ=1", "ref"): "0.0016 (0.0001)",
}
PAPER_DIVERGENCE = {
    ("SM γ=1, κ=0.1", "gru"): "0.00 [0.00, 0.00]", ("SM γ=1, κ=0.1", "rnn"): "0.83 [0.50, 1.00]",
    ("SM γ=1, κ=0.1", "ref"): "0.76 [0.60, 0.93]", ("SM γ=1, κ=1", "gru"): "0.00 [0.00, 0.00]",
    ("SM γ=1, κ=1", "rnn"): "0.33 [0.00, 1.00]", ("SM γ=1, κ=1", "ref"): "0.68 [0.03, 1.00]",
    ("SM γ=100, κ=0.1", "gru"): "0.00 [0.00, 0.00]", ("SM γ=100, κ=0.1", "rnn"): "0.32 [0.00, 0.63]",
    ("SM γ=100, κ=0.1", "ref"): "0.99 [0.97, 1.00]", ("SM γ=100, κ=1", "gru"): "0.00 [0.00, 0.00]",
    ("SM γ=100, κ=1", "rnn"): "0.83 [0.60, 1.00]", ("SM γ=100, κ=1", "ref"): "1.00 [1.00, 1.00]",
}
STEPS = (39, 100, 1000, 1999)


def mean_std(mean, std):
    """mean (std), rounded at the decimal place of the std's leading significant figure
    (of its second figure if the leading figure is 1)."""
    if not np.isfinite(mean) or not np.isfinite(std):
        return "∞" if np.isinf(mean) else "–"
    if std == 0:
        return f"{mean:.4g} (0)"
    exponent = int(np.floor(np.log10(std)))
    if round(std / 10.0**exponent, 6) < 2:  # leading figure 1: keep two figures
        exponent -= 1
    std_rounded = round(std, -exponent)
    decimals = max(-exponent, 0)
    return f"{round(mean, -exponent):.{decimals}f} ({std_rounded:.{decimals}f})"


def sig2(x):
    return "∞" if np.isinf(x) else f"{x:.2g}"


def label(df):
    """Dataset label of each row (None for datasets that are not in the tables)."""
    return pd.Series(list(zip(df["dataset"], df["ic_train"]))).map(DATASETS).values


def table(rows, extra=None):
    cols = ["Dataset", "Model"] + HEADER + ([extra] if extra else [])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def rows(stats, cell, paper=None):
    """One row per (dataset, model) that stats holds, in the order of DATASETS and MODELS."""
    out = []
    for name in DATASETS.values():
        for model, model_label in MODELS.items():
            cells = [cell(stats, name, model, fs, joint) for fs, joint in VARIANTS]
            if all(c is None for c in cells):
                continue
            row = [name, model_label] + [c or "–" for c in cells]
            if paper is not None:
                row.append(paper.get((name, model), "–"))
            out.append(row)
    return out


def get(stats, name, model, fs, joint):
    key = (name, model, fs, joint)
    return stats.loc[key] if key in stats.index else None


def main(sweep):
    sweep = Path(sweep)
    keys = ["label", "model", "full_spectrum", "clip_jointly"]

    cv = pd.read_feather(sweep / "crossval_total.feather")
    cv["label"] = label(cv)
    cv = cv.dropna(subset=["label"])
    for channel, title, paper in [("mse_u", "VALIDATION, DISPLACEMENT", PAPER_VALIDATION),
                                  ("mse_v", "VALIDATION, VELOCITY", None)]:
        stats = cv.groupby(keys)[channel].agg(["mean", "std"])
        cell = lambda s, *k: (lambda r: None if r is None else mean_std(r["mean"], r["std"]))(get(s, *k))  # noqa: E731
        print(f"<!-- {title} -->\n" + table(rows(stats, cell, paper), "Paper" if paper else None) + "\n")

    div = pd.concat(pd.read_feather(f) for f in sorted(sweep.rglob("divergence.feather")))
    div = div.drop_duplicates(subset=["dataset", "ic_train", "full_spectrum", "clip_jointly", "seed_train", "model"])
    div["label"] = label(div)
    div = div.dropna(subset=["label"])
    stats = div.groupby(keys)["div_rate"].agg(["mean", "min", "max"])
    cell = lambda s, *k: (lambda r: None if r is None else f"{r['mean']:.2f} [{r['min']:.2f}, {r['max']:.2f}]")(get(s, *k))  # noqa: E731
    print("<!-- DIVERGENCE -->\n" + table(rows(stats, cell, PAPER_DIVERGENCE), "Paper") + "\n")

    lt = pd.read_feather(sweep / "long_term_mse.feather")
    lt = lt[(lt["channel"] == "u") & lt["step"].isin(STEPS)].copy()
    lt["label"] = label(lt)
    lt = lt.dropna(subset=["label"])
    # per run: median over the ICs (a diverged IC counts as infinite); then over the seeds
    per_seed = lt.groupby(keys + ["seed", "step"])["mse"].median().reset_index()
    zero = lt[lt["model"] == "zero"].groupby(["label", "step"])["mse"].median()
    per_seed = per_seed[per_seed["model"] != "zero"]
    for step in STEPS:
        stats = per_seed[per_seed["step"] == step].groupby(keys)["mse"].agg(["median", "min", "max"])
        cell = lambda s, *k: (lambda r: None if r is None else f"{sig2(r['median'])} [{sig2(r['min'])}, {sig2(r['max'])}]")(get(s, *k))  # noqa: E731
        table_rows = [r + [sig2(zero[(r[0], step)])] for r in rows(stats, cell)]
        print(f"<!-- STEP {step} -->\n" + table(table_rows, "Zero prediction") + "\n")

if __name__ == "__main__":
    main(sys.argv[1])
