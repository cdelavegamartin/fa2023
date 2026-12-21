import csv
import hashlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "results"))

import plots  # noqa: E402
import thesis_figures  # noqa: E402

AW = ("wave2d_ftm", "impulse_random")
MODELS = ["gru", "rnn", "ref", "zero"]


@pytest.fixture
def root(tmp_path):
    """An output root with synthetic results of the AW runs: long_term_mse.feather and
    the extrapolation_mse.npz files of both spectra and three seeds, joint clipping."""
    sweep = tmp_path / "fullspectrumsweep"
    rng = np.random.default_rng(0)
    rows = []
    for full in (False, True):
        for seed in range(3):
            mse = rng.uniform(1e-3, 1.0, size=(len(MODELS), 30, 1999, 3)).astype(np.float32)
            mse[1, 0, 100:] = np.inf  # one diverged IC
            run = thesis_figures.run_dir(tmp_path, AW, full, seed)
            (run / "validation").mkdir(parents=True)
            np.savez(run / "validation" / "extrapolation_mse.npz", mse=mse, models=np.array(MODELS),
                     steps=np.arange(1, 2000), channels=np.array(["p", "vx", "vy"]))
            for clip in (False, True):
                for m, model in enumerate(MODELS):
                    for step in range(1, 121):
                        rows.append((*AW, full, clip, seed, model, step, "u", float(mse[m, :, step - 1, 0].mean())))
    pd.DataFrame(rows, columns=["dataset", "ic_train", "full_spectrum", "clip_jointly", "seed", "model", "step",
                                "channel", "mse"]).to_feather(sweep / "long_term_mse.feather")
    return tmp_path


FIGURES = ["aw-ftm-irmix-mse-median-steps-120", "aw-ftm-irmix-ic-types", "aw-ftm-irmix-mse-per-ic-joint"]


def test_export_writes_the_pdfs_and_their_sources(root, tmp_path):
    out = tmp_path / "thesis"
    thesis_figures.export(root, out, {name: thesis_figures.FIGURES[name] for name in FIGURES})
    assert sorted(p.name for p in out.iterdir()) == sorted([f"{name}.pdf" for name in FIGURES] + ["SOURCES.csv"])
    with open(out / "SOURCES.csv") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == thesis_figures.SOURCES_COLUMNS
    assert {r["figure"] for r in rows} == {f"{name}.pdf" for name in FIGURES}
    # Paths relative to the output root, with the hash of the file
    for r in rows:
        path = root / r["source"]
        assert path.is_file()
        assert r["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    sources = {r["figure"]: r["source"] for r in rows}
    assert sources["aw-ftm-irmix-mse-median-steps-120.pdf"] == "fullspectrumsweep/long_term_mse.feather"
    per_ic = [r for r in rows if r["figure"] == "aw-ftm-irmix-mse-per-ic-joint.pdf"]
    assert len(per_ic) == 6  # both spectra, three seeds


def test_figure_names_are_unique_and_in_the_thesis_terms():
    assert len(thesis_figures.FIGURES) == 13
    for name in thesis_figures.FIGURES:
        assert name.startswith(("sm-", "aw-", "temporal-", "plucks-"))
        assert "gamma" not in name and "_" not in name


def test_greek_as_mathtext():
    fig, ax = plt.subplots()
    ax.set_title("SM γ=340, κ=0")
    thesis_figures.greek_as_mathtext(fig)
    assert ax.get_title() == r"SM $\gamma$=340, $\kappa$=0"
    plt.close(fig)


def test_quantity_of_the_aw_dataset():
    assert plots.quantity("wave2d_ftm", "u") == "pressure"
    assert plots.quantity("wave2d_ftm", "v") == "x-velocity"
    assert plots.quantity("gamma_1.0-kappa_0.1-damping_freqdependent", "u") == "displacement"
