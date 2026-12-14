"""Write the run list of slurm/fullsweep.sbatch and the dataset list of
slurm/generate_datasets.sh (the overrides that select each dataset).

Runs: 10 datasets x 3 seeds x {original, full-spectrum} FourierConv2d x {joint,
separate} gradient clipping. A joint-clipping run trains FGRU, FRNN and REF in one
task; a separate-clipping run is split into one task per model, all writing to the
same run directory.

The last 2 datasets (modal membrane, impulses only and random fields only) are run
with the full-spectrum FourierConv2d only, and are evaluated on the extrapolation set
of the IR mix (RUN_OVERRIDES). New datasets go at the end of DATASETS, so that the
lines of the earlier tasks do not change.

Usage: uv run python slurm/make_run_list.py
"""

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent / "conf" / "experiment" / "fullspectrumsweep.yaml"

PLATE = "solver/damping=freqdependent train.ic=pluck"
WAVE = "solver/damping=nodamping solver.gamma=340.0 solver.kappa=0.0"
# Overrides that select each dataset (and its data.path)
DATASETS = {
    # Stiff membrane (SM) of the paper: FD solver, plucks
    "SM, gamma=1, kappa=0.1": f"{PLATE} solver.gamma=1.0 solver.kappa=0.1",
    "SM, gamma=1, kappa=1": f"{PLATE} solver.gamma=1.0 solver.kappa=1.0",
    "SM, gamma=100, kappa=0.1": f"{PLATE} solver.gamma=100.0 solver.kappa=0.1",
    "SM, gamma=100, kappa=1": f"{PLATE} solver.gamma=100.0 solver.kappa=1.0",
    # SM with the wave speed of the 2D wave equation of Parker et al., FD solver
    "SM, gamma=340, kappa=0, FD, plucks": f"{WAVE} train.ic=pluck",
    # Acoustic wave (AW) of Parker et al., FTM solver, impulse/random mix (conf/solver/wave2d.yaml)
    "AW, FTM, IR mix": "solver=wave2d train.ic=impulse_random",
    # SM, gamma=340, kappa=0, modal solver (no numerical dispersion)
    "SM, gamma=340, kappa=0, modal, plucks": f"solver=modalplate {WAVE} train.ic=pluck",
    # The same, with the impulse/random mix (IR mix) of the AW dataset, in sine modes
    "SM, gamma=340, kappa=0, modal, IR mix": f"solver=modalplate {WAVE} train.ic=ftm_impulse_random",
    # The two halves of the IR mix, each alone
    "SM, gamma=340, kappa=0, modal, impulses": f"solver=modalplate {WAVE} train.ic=ftm_impulse",
    "SM, gamma=340, kappa=0, modal, random fields": f"solver=modalplate {WAVE} train.ic=ftm_random",
}
# Values of nnarch.full_spectrum for each dataset (default: both)
SPECTRA = {
    "SM, gamma=340, kappa=0, modal, impulses": ("true",),
    "SM, gamma=340, kappa=0, modal, random fields": ("true",),
}
DEFAULT_SPECTRA = ("false", "true")
# Extra overrides of the runs of a dataset (not in fullsweep_datasets.txt, the input
# of generate_dataset.py). The interpolation reaches Hydra unchanged: the sbatch
# script expands the line without quotes and bash does not expand it again.
IR_MIX_EXTRAPOLATION = (
    "data.extrapolation.path=${paths.output}/datasets/${data.name}/"
    "ic_ftm_impulse_random-n_30-steps_2000-seed_5.npy"
)
RUN_OVERRIDES = {
    "SM, gamma=340, kappa=0, modal, impulses": IR_MIX_EXTRAPOLATION,
    "SM, gamma=340, kappa=0, modal, random fields": IR_MIX_EXTRAPOLATION,
}
SEEDS = range(3)
MODELS = ("gru", "rnn", "ref")


def runs():
    for label, dataset in DATASETS.items():
        overrides = " ".join(filter(None, (dataset, RUN_OVERRIDES.get(label))))
        for seed in SEEDS:
            for full_spectrum in SPECTRA.get(label, DEFAULT_SPECTRA):
                base = (
                    f"{overrides} train.random_seed={seed} "
                    f"nnarch.full_spectrum={full_spectrum}"
                )
                yield f"{base} train.clip_jointly=true"
                for model in MODELS:
                    yield f"{base} train.clip_jointly=false train.models=[{model}]"


def swept_keys():
    """Keys with several values in the experiment's sweep; every run fixes them."""
    params = yaml.safe_load(EXPERIMENT.read_text())["hydra"]["sweeper"]["params"]
    return {key for key, value in params.items() if "," in str(value)}


def check(lines):
    required = swept_keys()
    for line in lines:
        keys = {token.split("=")[0] for token in line.split()}
        missing = required - keys
        assert not missing, f"{line!r} leaves {missing} swept"


def main():
    lines = list(runs())
    check(lines)
    (HERE / "fullsweep_runs.txt").write_text("\n".join(lines) + "\n")
    (HERE / "fullsweep_datasets.txt").write_text("\n".join(DATASETS.values()) + "\n")
    print(f"{len(lines)} runs, {len(DATASETS)} datasets")


if __name__ == "__main__":
    main()
