"""Example extrapolations: MSE per time step of every extrapolation IC (from the
validation/extrapolation_mse.npz files of long_term_mse.py).

For each dataset, one figure with the joint-clipping runs: rows original and full
spectrum, columns FGRU, FRNN and REF; one line per IC and seed (line style by seed),
IC 4 of seed 0 in red, the blue band the training horizon (steps 1-39). Channel 0 is
the displacement, or the pressure for the FTM 2D wave dataset. A line that leaves the
top of an axis has a larger MSE (an infinite MSE is drawn above the axis).
Writes fig_extrapolation_<dataset>.png next to this file.

Usage, from the repository root:
    uv run python docs/results/extrapolation_examples.py $FA2023_OUTPUT/fullspectrumsweep
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plots import slug  # noqa: E402
from tables import DATASETS, MODELS  # noqa: E402

HERE = Path(__file__).resolve().parent
YMAX = 5.0
HIGHLIGHT = ("seed_0", 4)
STYLES = {"seed_0": "-", "seed_1": "--", "seed_2": ":"}
SPECTRA = {False: "original spectrum", True: "full spectrum"}


def channel_name(dataset):
    return "pressure" if dataset.startswith("wave2d") else "displacement"


def figure(sweep, dataset, ic, title):
    base = Path(sweep) / dataset / f"ic_{ic}"
    if not base.is_dir():
        return None
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for row, (full, spectrum) in zip(axs, SPECTRA.items()):
        for seed_dir in sorted((base / f"full_spectrum_{full}-clip_jointly_True").glob("seed_*")):
            z = np.load(seed_dir / "validation" / "extrapolation_mse.npz")
            models = list(z["models"])
            steps = z["steps"]
            for ax, (model, name) in zip(row, MODELS.items()):
                mse = z["mse"][models.index(model), :, :, 0].astype(float)
                mse = np.where(np.isfinite(mse), mse, YMAX * 1e3)  # diverged: above the axis
                for i, curve in enumerate(mse):
                    red = (seed_dir.name, i) == HIGHLIGHT
                    ax.plot(steps, curve, color="r" if red else "k", ls=STYLES[seed_dir.name],
                            lw=0.8 if red else 0.4, alpha=1.0 if red else 0.5, zorder=3 if red else 2)
        for ax, name in zip(row, MODELS.values()):
            ax.axvspan(1, 39, color="b", alpha=0.4, zorder=1)
            ax.set(ylim=(0, YMAX), title=f"{name}, {spectrum}")
        row[0].set_ylabel(f"MSE ({channel_name(dataset)})")
    for ax in axs[1]:
        ax.set_xlabel("time step")
    handles = [Line2D([], [], color="k", ls=ls, label=seed.replace("_", " ")) for seed, ls in STYLES.items()]
    handles.append(Line2D([], [], color="r", label=f"IC {HIGHLIGHT[1]}, {HIGHLIGHT[0].replace('_', ' ')}"))
    axs[0, 0].legend(handles=handles, fontsize=8, loc="upper left")
    fig.suptitle(f"{title}: MSE per step of the 30 extrapolation ICs, joint clipping")
    fig.tight_layout()
    out = HERE / f"fig_extrapolation_{slug(dataset, ic)}.png"
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


def main(sweep):
    for (dataset, ic), title in DATASETS.items():
        out = figure(sweep, dataset, ic, title)
        if out:
            print(out.name)


if __name__ == "__main__":
    main(sys.argv[1])
