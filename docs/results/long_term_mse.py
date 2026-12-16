"""Per-step extrapolation MSE of every run of the sweep, as one long-format table.

For each run, model and extrapolation IC, the MSE (over the grid, in normalised units)
of the displacement and velocity channels at the time steps STEPS (time step t is the
t-th predicted step; step 0 is the input), and the same for a prediction of 0 (the mean
square of the target), stored with model "zero".
An infinite or NaN MSE (a diverged prediction) is stored as inf.

Columns: dataset, ic_train, full_spectrum, clip_jointly, seed, model, ic, ic_type, step,
channel ("u": displacement or pressure, "v": velocity or x-velocity), mse.

Also writes, in each run directory, validation/extrapolation_mse.npz with the complete
record: mse (model, IC, step, channel) as float32, for the models gru, rnn, ref, zero,
all 1999 predicted steps (index k is time step k + 1) and all channels of the dataset;
models, steps and channels name the axes.

Usage, from the repository root:
    uv run python docs/results/long_term_mse.py $FA2023_OUTPUT/fullspectrumsweep out.feather
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root

from evaluate_extrapolation import extrapolation_data  # noqa: E402
from platefno.util.conf import get_config  # noqa: E402
from platefno.util.eval import (  # noqa: E402
    calculate_mse_per_timestep,
    dataset_ic,
    extrapolation_ic,
    get_device,
    get_run_dirs,
    load_extrapolation_data,
    load_models_from_dir,
    run_settings,
)

NUM_STEPS = 2000  # input + 1999 predicted steps
NUM_ICS = 30
STEPS = np.r_[1:121, 1000, 1999]  # 3x the training horizon of 39 steps, and two later steps
CHANNELS = ("u", "v")
COLUMNS = ["dataset", "ic_train", "full_spectrum", "clip_jointly", "seed", "model",
           "ic", "ic_type", "step", "channel", "mse"]


def ic_type(ic, index, num):
    """Type of IC number index of an extrapolation set of IC ic: the second half of
    *impulse_random are random fields."""
    if ic.endswith("impulse_random"):
        return "impulse" if index < num // 2 else "random"
    return ic


def run_rows(run_dir, path=None, scale=1.0):
    """Rows of one run, on its own extrapolation set or, if path is given, on the
    extrapolation set in path, with its raw data multiplied by scale and then the run's
    normalisation (then the complete record is not written)."""
    cfg = get_config(run_dir)
    settings = run_settings(cfg)
    models = load_models_from_dir(run_dir)
    device = get_device(cfg)
    if path is None:
        data = extrapolation_data(run_dir, cfg, NUM_STEPS, NUM_ICS)
        ic_extrapolation = extrapolation_ic(cfg)
    else:
        data = (torch.from_numpy(d) for d in load_extrapolation_data(run_dir, NUM_STEPS, NUM_ICS, path=path, scale=scale))
        ic_extrapolation = dataset_ic(path)
    model_input, target = (t.to(device) for t in data)
    # (IC, step, channel); index k of the step axis is time step k + 1
    mse = dict(zip(("gru", "rnn", "ref"), calculate_mse_per_timestep(models, model_input, target)))
    mse["zero"] = (target**2).mean(dim=(2, 3)).cpu().numpy()
    if path is None:
        np.savez(
            Path(run_dir) / "validation" / "extrapolation_mse.npz",
            mse=np.stack([np.nan_to_num(v, nan=np.inf) for v in mse.values()]).astype(np.float32),
            models=np.array(list(mse)),
            steps=np.arange(1, NUM_STEPS),
            channels=np.array(["p", "vx", "vy"] if mse["zero"].shape[-1] == 3 else ["u", "v"]),
        )
    frames = []
    for model, values in mse.items():
        values = np.nan_to_num(values[:, STEPS - 1, : len(CHANNELS)], nan=np.inf)
        ics, steps, channels = np.meshgrid(np.arange(NUM_ICS), STEPS, np.arange(len(CHANNELS)), indexing="ij")
        frames.append(pd.DataFrame({
            "model": model,
            "ic": ics.ravel(),
            "step": steps.ravel(),
            "channel": np.array(CHANNELS)[channels.ravel()],
            "mse": values.ravel().astype(np.float64),
        }))
    df = pd.concat(frames, ignore_index=True)
    # From the extrapolation set, not the training IC: runs trained on impulses only or
    # random fields only are evaluated on the impulse/random mix
    df["ic_type"] = [ic_type(ic_extrapolation, i, NUM_ICS) for i in df["ic"]]
    for key in ("dataset", "ic_train", "full_spectrum", "clip_jointly"):
        df[key] = settings[key]
    df["seed"] = settings["seed_train"]
    return df


def main(sweep, out_file):
    frames = []
    for run_dir in sorted(get_run_dirs(sweep)):
        frames.append(run_rows(run_dir))
        print(run_dir, flush=True)
    pd.concat(frames, ignore_index=True)[COLUMNS].to_feather(out_file)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
