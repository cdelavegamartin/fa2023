"""Extrapolation MSE by type of initial condition, for the datasets with impulse and
random-field ICs (IR mix): the acoustic wave (AW) of the FTM solver and the stiff membrane
(SM) γ=340, κ=0 of the modal solver, trained on the IR mix, on impulses only or on random
fields only (all three evaluated on the extrapolation set of the IR mix)
(from the validation/extrapolation_mse.npz files of long_term_mse.py).

In both datasets, extrapolation ICs 0-14 are impulses and 15-29 random fields. Prints,
per dataset, variant, model and seed, the mean MSE of channel 0 (pressure for the AW,
displacement for the SM) over steps 1900-1999 for each IC type, raw
and divided by the target power (the MSE of a zero prediction, per IC), and the mean
target power per IC type; writes fig_ic_types_<dataset>.png (per-IC curves of the
full-spectrum, joint-clipping runs, coloured by IC type, line style by seed).

Usage, from the repository root:
    uv run python docs/results/ic_types.py $FA2023_OUTPUT/fullspectrumsweep
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
TYPES = {"impulse": slice(0, 15), "random": slice(15, 30)}
LAST = slice(1899, 1999)  # time steps 1900-1999
MODELS = {"gru": "FGRU", "rnn": "FRNN", "ref": "REF"}
FULL_JOINT = "full_spectrum_True-clip_jointly_True"
# figure name -> (run directory under the sweep, title, quantity of channel 0)
DATASETS = {
    "wave2d": ("wave2d_ftm/ic_impulse_random", "AW, FTM, IR mix", "pressure"),
    "modal_ftm": ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping/ic_ftm_impulse_random",
                  "SM γ=340, κ=0, modal, IR mix", "displacement"),
    # Trained on one IC type only, evaluated on the extrapolation set of the IR mix
    "modal_ftm_impulse": ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping/ic_ftm_impulse",
                          "SM γ=340, κ=0, modal, impulses", "displacement"),
    "modal_ftm_random": ("modalplate_gamma_340.0-kappa_0.0-damping_nodamping/ic_ftm_random",
                         "SM γ=340, κ=0, modal, random fields", "displacement"),
}


def load(run_dir):
    z = np.load(run_dir / "validation" / "extrapolation_mse.npz")
    models = list(z["models"])
    return {m: z["mse"][models.index(m), :, :, 0] for m in models}  # (IC, step), pressure


def report(base, name, title, quantity):
    print(f"#### {title}")
    power_printed = False
    for variant in sorted(p.name for p in base.iterdir() if p.is_dir()):
        print(f"== {variant}: mean MSE over steps 1900-1999, impulses / random fields (raw; divided by target power)")
        for seed_dir in sorted((base / variant).glob("seed_*")):
            mse = load(seed_dir)
            power = mse["zero"]
            if not power_printed:
                print("   mean target power per IC type: " + ", ".join(
                    f"{t} {power[s].mean():.3g}" for t, s in TYPES.items()))
                power_printed = True
            for model, label in MODELS.items():
                raw = {t: mse[model][s, LAST].mean() for t, s in TYPES.items()}
                rel = {t: (mse[model][s, LAST] / power[s, LAST]).mean() for t, s in TYPES.items()}
                print(f"   {seed_dir.name} {label}: {raw['impulse']:.3g} / {raw['random']:.3g}; "
                      f"{rel['impulse']:.3g} / {rel['random']:.3g}")

    fig = figure(base, quantity, title)
    fig.savefig(HERE / f"fig_ic_types_{name}.png", dpi=90)
    plt.close(fig)


def figure(base, quantity, title=None, figsize=(15, 4.5)):
    """Per-IC MSE curves of the full-spectrum, joint-clipping runs under base, coloured by
    IC type, line style by seed; title is the suptitle."""
    fig, axs = plt.subplots(1, 3, figsize=figsize, sharey=True)
    styles = {"seed_0": "-", "seed_1": "--", "seed_2": ":"}
    steps = np.arange(1, 2000)
    for seed_dir in sorted((base / FULL_JOINT).glob("seed_*")):
        mse = load(seed_dir)
        for ax, (model, label) in zip(axs, MODELS.items()):
            for t, colour in (("impulse", "C3"), ("random", "C0")):
                values = np.minimum(mse[model][TYPES[t]], 1e3)
                for curve in values:
                    ax.plot(steps, curve, color=colour, ls=styles[seed_dir.name], lw=0.6, alpha=0.7)
            ax.set(title=f"{label}, full spectrum, joint clipping", xlabel="time step", yscale="log", ylim=(1e-4, 1e2))
    axs[0].set_ylabel(f"MSE ({quantity})")
    if title:
        fig.suptitle(title)
    handles = [Line2D([], [], color="C3", label="impulse ICs"), Line2D([], [], color="C0", label="random-field ICs")]
    handles += [Line2D([], [], color="k", ls=ls, label=seed.replace("_", " ")) for seed, ls in styles.items()]
    axs[0].legend(handles=handles, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def main(sweep):
    for name, (run_dir, title, quantity) in DATASETS.items():
        base = Path(sweep) / run_dir
        if base.is_dir():
            report(base, name, title, quantity)


if __name__ == "__main__":
    main(sys.argv[1])
