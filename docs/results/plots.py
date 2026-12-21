"""Extrapolation MSE against time step, one figure per dataset (from long_term_mse.feather).

For each run (model, variant, seed), the median over the extrapolation ICs of the MSE at
each step (a diverged IC counts as infinite); the solid line is the median over the
seeds and the shaded band their [min, max]. The dashed line is a prediction of 0, and
the grey band the training horizon (steps 1-39). Steps 1-120 (3x the horizon).
Writes fig_long_term_<dataset>.png next to this file.

Usage, from the repository root:
    uv run python docs/results/plots.py $FA2023_OUTPUT/fullspectrumsweep [u|v]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import DATASETS, HEADER, MODELS, VARIANTS  # noqa: E402

HERE = Path(__file__).resolve().parent
YLIM = (1e-5, 1e2)
COLOURS = {"gru": "C0", "rnn": "C1", "ref": "C2"}


def slug(dataset, ic):
    return f"{dataset}-ic_{ic}"


def quantity(dataset, channel):
    """Name of channel u or v of a dataset: the AW dataset has pressure and x-velocity."""
    if dataset.startswith("wave2d"):
        return "pressure" if channel == "u" else "x-velocity"
    return "displacement" if channel == "u" else "velocity"


def figure(df, dataset, ic, channel, title=None, figsize=(11, 8)):
    """The figure of one dataset, or None if df has no rows of it; title is the suptitle."""
    sub = df[(df["dataset"] == dataset) & (df["ic_train"] == ic) & (df["step"] <= 120)]
    if sub.empty:
        return None
    per_seed = sub.groupby(["model", "full_spectrum", "clip_jointly", "seed", "step"])["mse"].median().reset_index()
    fig, axs = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True)
    for ax, (fs, joint), head in zip(axs.flat, VARIANTS, HEADER):
        part = per_seed[(per_seed["full_spectrum"] == fs) & (per_seed["clip_jointly"] == joint)]
        ax.axvspan(1, 39, color="0.9", zorder=0)
        zero = part[part["model"] == "zero"].groupby("step")["mse"].median()
        ax.plot(zero.index, zero.values, "k--", lw=1, label="zero prediction")
        for model, name in MODELS.items():
            stats = part[part["model"] == model].groupby("step")["mse"].agg(["median", "min", "max"])
            stats = stats.replace(np.inf, YLIM[1] * 1e3)  # diverged: above the axis
            ax.plot(stats.index, stats["median"], color=COLOURS[model], label=name)
            ax.fill_between(stats.index, stats["min"], stats["max"], color=COLOURS[model], alpha=0.25, lw=0)
        ax.set(yscale="log", ylim=YLIM, xlim=(1, 120), title=head)
        ax.grid(True, which="major", alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("time step")
    for ax in axs[:, 0]:
        ax.set_ylabel(f"MSE ({quantity(dataset, channel)})")
    axs[0, 0].legend(fontsize=8, loc="lower right")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def main(sweep, channel="u"):
    df = pd.read_feather(Path(sweep) / "long_term_mse.feather")
    df = df[df["channel"] == channel]
    for (dataset, ic), title in DATASETS.items():
        fig = figure(df, dataset, ic, channel,
                     f"{title}: median over ICs per seed; line: median over 3 seeds, band: [min, max]")
        if fig:
            out = HERE / f"fig_long_term_{slug(dataset, ic)}{'' if channel == 'u' else '_v'}.png"
            fig.savefig(out, dpi=90)
            plt.close(fig)
            print(out.name)


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
