"""Relative extrapolation MSE by IC type of the full-spectrum models on SM γ=340, κ=0,
modal: trained on plucks, on the IR mix, on impulses only and on random fields only; and,
for comparison, on the AW dataset (IR mix).

The relative MSE of an IC at a step is the MSE of the displacement divided by the MSE of
a zero prediction of the same IC and step. Per run, the median over the ICs of a type;
then median [min, max] over the seeds. The runs trained on the IR mix, on impulses only
and on random fields only use the same extrapolation set (15 impulses, then 15 random
fields); the runs trained on plucks use plucks; the AW runs use the AW extrapolation set
(15 impulses, then 15 random fields).

Reads long_term_mse.feather (long_term_mse.py in this directory) and prints one Markdown
table per clipping mode.

Usage, from the repository root:
    uv run python docs/results/ic_split.py $FA2023_OUTPUT/fullspectrumsweep/long_term_mse.feather
"""

import sys

import numpy as np
import pandas as pd

MODAL = "modalplate_gamma_340.0-kappa_0.0-damping_nodamping"
# (data.name, training IC) -> label of the training set
TRAINING = {
    (MODAL, "pluck"): "plucks",
    (MODAL, "ftm_impulse_random"): "IR mix",
    (MODAL, "ftm_impulse"): "impulses",
    (MODAL, "ftm_random"): "random fields",
    ("wave2d_ftm", "impulse_random"): "AW, IR mix",
}
IC_TYPES = {"pluck": "plucks", "impulse": "impulses", "random": "random fields"}
MODELS = {"gru": "FGRU", "rnn": "FRNN", "ref": "REF"}
STEPS = (10, 39, 60, 100, 1000, 1999)


def sig2(x):
    return "∞" if np.isinf(x) else f"{x:.2g}"


def relative_mse(lt):
    """Relative MSE per run, model, IC type and step: median over the ICs of the type."""
    keys = ["dataset", "ic_train", "clip_jointly", "seed", "ic", "ic_type", "step"]
    zero = lt[lt["model"] == "zero"].set_index(keys)["mse"]
    models = lt[lt["model"] != "zero"].set_index(keys + ["model"])["mse"]
    rel = (models / zero.reindex(models.index.droplevel("model")).values).rename("rel").reset_index()
    return rel.groupby(["dataset", "ic_train", "clip_jointly", "seed", "model", "ic_type", "step"])["rel"].median()


def select(lt):
    """Rows of the full-spectrum runs of the training sets of TRAINING, displacement, STEPS."""
    training = pd.Series(list(zip(lt["dataset"], lt["ic_train"]))).isin(list(TRAINING)).values
    return lt[training & lt["full_spectrum"] & (lt["channel"] == "u") & lt["step"].isin(STEPS)]


def print_tables(lt, title="RELATIVE MSE"):
    """One Markdown table per clipping mode of the relative MSE of lt (rows of select)."""
    stats = relative_mse(lt).groupby(["dataset", "ic_train", "clip_jointly", "model", "ic_type", "step"]).agg(
        ["median", "min", "max", "count"])
    for joint in (True, False):
        print(f"<!-- {title}, FULL SPECTRUM, {'JOINT' if joint else 'SEPARATE'} CLIPPING -->")
        print("| Training set | Model | Extrapolation ICs | " + " | ".join(f"Step {s}" for s in STEPS) + " | Seeds |")
        print("|" + "---|" * (len(STEPS) + 4))
        for training, train_label in TRAINING.items():
            for model, model_label in MODELS.items():
                for ic_type, type_label in IC_TYPES.items():
                    key = (*training, joint, model, ic_type)
                    if (*key, STEPS[0]) not in stats.index:
                        continue
                    cells = [stats.loc[(*key, s)] for s in STEPS]
                    print(f"| {train_label} | {model_label} | {type_label} | "
                          + " | ".join(f"{sig2(c['median'])} [{sig2(c['min'])}, {sig2(c['max'])}]" for c in cells)
                          + f" | {int(cells[0]['count'])} |")
        print()


def main(feather):
    print_tables(select(pd.read_feather(feather)))


if __name__ == "__main__":
    main(sys.argv[1])
