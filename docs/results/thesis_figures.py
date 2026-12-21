"""The figures of the thesis chapter on the full-spectrum sweep, in the thesis style.

Draws, as vector PDFs at their final size (135 mm wide, thesis.mplstyle) and without
suptitles, the figures of the report scripts that the thesis uses (FIGURES), and the
predicted fields of one extrapolation IC (example_figure). Writes them into out_dir, with
SOURCES.csv: one row per input file of each figure, with its SHA-256.

Reads, under the output root (e.g. $FA2023_OUTPUT): fullspectrumsweep/long_term_mse.feather
(long_term_mse.py), the validation/extrapolation_mse.npz files and the models of the runs,
and the datasets in datasets/. The runs give the path of their extrapolation set relative
to the repository root, so run this script from there.

Usage, from the repository root:
    uv run --extra cu126 python docs/results/thesis_figures.py $FA2023_OUTPUT --out-dir <thesis>/figs/chapters/results_fno_membrane/full_spectrum_sweep
"""

import argparse
import csv
import functools
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # repository root

import extrapolation_examples  # noqa: E402
import ic_types  # noqa: E402
import plots  # noqa: E402
import plucks  # noqa: E402
import spectra  # noqa: E402

STYLE = HERE / "thesis.mplstyle"
WIDTH = 135 / 25.4  # inches; 0.9 of the 150 mm text block
SOURCES_COLUMNS = ("figure", "script", "source", "source_sha256")
MODAL = "modalplate_gamma_340.0-kappa_0.0-damping_nodamping"
# (data.name, training IC) -> name of the dataset in the file names (thesis terms)
SLUGS = {
    ("gamma_1.0-kappa_0.1-damping_freqdependent", "pluck"): "sm-g1-k0.1-fd-plucks",
    ("gamma_100.0-kappa_0.1-damping_freqdependent", "pluck"): "sm-g100-k0.1-fd-plucks",
    ("gamma_340.0-kappa_0.0-damping_nodamping", "pluck"): "sm-g340-k0-fd-plucks",
    (MODAL, "pluck"): "sm-g340-k0-modal-plucks",
    (MODAL, "ftm_impulse_random"): "sm-g340-k0-modal-irmix",
    ("wave2d_ftm", "impulse_random"): "aw-ftm-irmix",
}
FULL_JOINT = "full_spectrum_True-clip_jointly_True"
EXAMPLE_STEPS = (1, 39, 78, 1999)  # end of the training horizon, twice the horizon, last step


GREEK = {"γ": r"$\gamma$", "κ": r"$\kappa$"}  # Computer Modern has no Unicode Greek


def greek_as_mathtext(fig):
    """Replace the Greek letters of every text of fig by mathtext."""
    for text in fig.findobj(matplotlib.text.Text):
        value = text.get_text()
        if any(g in value for g in GREEK):
            for g, math in GREEK.items():
                value = value.replace(g, math)
            text.set_text(value)


def legend_below(fig, ncol):
    """Replace the legends of the axes of fig by one legend of the first, below the axes."""
    legends = [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    handles, labels = legends[0].legend_handles, [t.get_text() for t in legends[0].get_texts()]
    for legend in legends:
        legend.remove()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=ncol)


@functools.cache
def long_term_mse(root):
    path = Path(root) / "fullspectrumsweep" / "long_term_mse.feather"
    df = pd.read_feather(path)
    return df[df["channel"] == "u"], path


def run_dir(root, key, full=True, seed=0):
    dataset, ic = key
    return Path(root) / "fullspectrumsweep" / dataset / f"ic_{ic}" / f"full_spectrum_{full}-clip_jointly_True" / f"seed_{seed}"


def npz_files(root, key, spectra_=(True,)):
    return [run_dir(root, key, full, seed) / "validation" / "extrapolation_mse.npz"
            for full in spectra_ for seed in range(3)]


def mse_median(root, key):
    df, path = long_term_mse(root)
    return plots.figure(df, *key, "u", figsize=(WIDTH, 0.75 * WIDTH)), [path]


def ic_types_figure(root, name):
    run, _, quantity = ic_types.DATASETS[name]
    base = Path(root) / "fullspectrumsweep" / run
    sources = sorted((base / ic_types.FULL_JOINT).glob("seed_*/validation/extrapolation_mse.npz"))
    fig = ic_types.figure(base, quantity, figsize=(WIDTH, 0.4 * WIDTH))
    for ax, label in zip(fig.axes, ic_types.MODELS.values()):
        ax.set_title(label)  # the caption gives the variant
    legend_below(fig, ncol=5)
    return fig, sources


def mse_per_ic(root, key, spectra_):
    fig = extrapolation_examples.figure(Path(root) / "fullspectrumsweep", *key, spectra=spectra_,
                                        figsize=(WIDTH, (0.3 + 0.32 * len(spectra_)) * WIDTH))
    legend_below(fig, ncol=4)
    return fig, npz_files(root, key, spectra_)


def temporal_spectra(root):
    datasets = Path(root) / "datasets"
    sets = spectra.load(datasets)
    sources = sorted({Path(data.filename) for data, _, _ in sets.values()})
    fig = spectra.figure_temporal(spectra.channel_spectra(sets), figsize=(WIDTH, 0.45 * WIDTH))
    for ax, label in zip(fig.axes, ("(a)", "(b)")):
        ax.set_title("")
        ax.set_title(label, loc="left")  # the caption describes the panels
    axs = fig.axes[:2]
    axs[0].set_ylabel("power in 200 Hz bands (dB)")
    axs[1].set_ylabel("cumulative power")
    legend_below(fig, ncol=2)
    greek_as_mathtext(fig)
    fig.tight_layout()
    return fig, sources


def pluck_solvers(root, num_ics=10):
    datasets = Path(root) / "datasets"
    example, correlations, power, _, _ = plucks.compute(datasets, num_ics)
    source = datasets / "gamma_340.0-kappa_0.0-damping_nodamping" / "ic_pluck-n_30-steps_2000-seed_5.npy"
    return plucks.figure(example, correlations, power, figsize=(WIDTH, 1.45 * WIDTH), tall=True), [source]


def example_figure(root, key, ic=extrapolation_examples.HIGHLIGHT[1], steps=EXAMPLE_STEPS):
    """Predicted and true channel 0 of one extrapolation IC by the models of the
    full-spectrum, joint-clipping run of seed 0, at the time steps steps (step 0 is the
    input). A diverged prediction (not finite) is blank."""
    from evaluate_extrapolation import extrapolation_data
    from platefno.util.conf import get_config
    from platefno.util.eval import get_device, load_models_from_dir, run_model_inference

    run = run_dir(root, key, seed=int(extrapolation_examples.HIGHLIGHT[0].split("_")[1]))
    cfg = get_config(str(run))
    model_input, target = extrapolation_data(str(run), cfg, max(steps) + 1, ic + 1)
    device = get_device(cfg)
    outputs = run_model_inference(load_models_from_dir(str(run)), model_input[ic:ic + 1, 0].to(device), target.shape[1])
    fields = [o[0, ..., 0].cpu().numpy() for o in outputs] + [target[ic, ..., 0].numpy()]
    fields = [np.where(np.isfinite(f), f, np.nan) for f in fields]
    fig, axs = plt.subplots(len(steps), 4, figsize=(WIDTH, 0.95 * WIDTH), sharex=True, sharey=True)
    for row, step in zip(axs, steps):
        lim = np.abs(fields[-1][step - 1]).max()  # colour scale of each step: its target
        for ax, field in zip(row, fields):
            image = ax.imshow(field[step - 1].T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
        row[0].set_ylabel(f"step {step}")
        bar = fig.colorbar(image, ax=list(row), pad=0.02)
        if step == steps[0]:
            bar.set_label(f"{extrapolation_examples.channel_name(key[0])} (normalised)")
    for ax, name in zip(axs[0], [*extrapolation_examples.MODELS.values(), "target"]):
        ax.set_title(name)
    sources = [run / "model" / f"model_{m}.pth" for m in extrapolation_examples.MODELS] + [
        run / "model" / "norms.pt", Path(cfg.data.extrapolation.path)]
    return fig, sources


# file name -> (report script that draws it, function of the output root -> (figure, input files))
FIGURES = {
    **{f"{SLUGS[key]}-mse-median-steps-120": ("plots.py", functools.partial(mse_median, key=key))
       for key in list(SLUGS)[1:]},
    f"{SLUGS[('wave2d_ftm', 'impulse_random')]}-ic-types": ("ic_types.py", functools.partial(ic_types_figure, name="wave2d")),
    f"{SLUGS[(MODAL, 'ftm_impulse_random')]}-ic-types": ("ic_types.py", functools.partial(ic_types_figure, name="modal_ftm")),
    f"{SLUGS[('gamma_1.0-kappa_0.1-damping_freqdependent', 'pluck')]}-mse-per-ic-full-joint": (
        "extrapolation_examples.py",
        functools.partial(mse_per_ic, key=("gamma_1.0-kappa_0.1-damping_freqdependent", "pluck"), spectra_=(True,))),
    f"{SLUGS[('wave2d_ftm', 'impulse_random')]}-mse-per-ic-joint": (
        "extrapolation_examples.py",
        functools.partial(mse_per_ic, key=("wave2d_ftm", "impulse_random"), spectra_=(False, True))),
    f"{SLUGS[('gamma_340.0-kappa_0.0-damping_nodamping', 'pluck')]}-example-full-joint": (
        "thesis_figures.py", functools.partial(example_figure, key=("gamma_340.0-kappa_0.0-damping_nodamping", "pluck"))),
    f"{SLUGS[('wave2d_ftm', 'impulse_random')]}-example-full-joint": (
        "thesis_figures.py", functools.partial(example_figure, key=("wave2d_ftm", "impulse_random"))),
    "temporal-spectra-340": ("spectra.py", temporal_spectra),
    "plucks-four-solvers": ("plucks.py", pluck_solvers),
}


@functools.cache
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path, root):
    """path relative to the output root, so that SOURCES.csv names no local directory."""
    path, root = Path(path).resolve(), Path(root).resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else path.name


def export(root, out_dir, figures=FIGURES):
    """Write the PDF of every figure of figures into out_dir, and SOURCES.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with plt.style.context(STYLE):
        for name, (script, make) in figures.items():
            fig, sources = make(root)
            fig.savefig(out_dir / f"{name}.pdf")
            plt.close(fig)
            rows += [(f"{name}.pdf", script, relative(s, root), sha256(Path(s))) for s in sources]
            print(f"{name}.pdf", flush=True)
    with open(out_dir / "SOURCES.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SOURCES_COLUMNS)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", help="output root, with fullspectrumsweep/ and datasets/")
    parser.add_argument("--out-dir", required=True, help="directory of the PDFs and SOURCES.csv")
    args = parser.parse_args()
    export(args.root, args.out_dir)


if __name__ == "__main__":
    main()
