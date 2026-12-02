import os

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from platefno.data import channel_stats, grid_size, simulate, split, standardize

CONF_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "conf")


def config(*overrides):
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        return compose(
            "config",
            overrides=["train.num_variations=4", "train.num_steps_train=3", *overrides],
        )


def test_simulate_shape_and_determinism():
    a, b = simulate(config()), simulate(config())
    assert a.shape == (4, 3, 40, 38, 2) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert not np.array_equal(a, simulate(config("data.seed=1")))
    assert np.array_equal(a, simulate(config("train.random_seed=1")))


@pytest.mark.parametrize("n, val_split, n_val", [(1024, 0.1, 103), (10, 0.1, 1), (4, 0.5, 2)])
def test_split_keeps_ceil_fraction_for_validation(n, val_split, n_val):
    data = np.arange(n)
    training, validation = split(data, val_split)
    assert len(validation) == n_val
    assert np.array_equal(np.concatenate([training, validation]), data)


def test_standardize_per_channel():
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((5, 3, 4, 4, 2)) * [2.0, 30.0] + [1.0, -3.0]).astype(np.float32)
    mean, std = channel_stats(data)
    out = standardize(data, mean, std).numpy()
    assert np.allclose(out.mean(axis=(0, 1, 2, 3)), 0, atol=1e-5)
    assert np.allclose(out.std(axis=(0, 1, 2, 3)), 1, atol=1e-5)
    assert np.allclose(standardize(data, [0, 0], std).numpy(), data / std, atol=1e-6)


def test_wave2d_dataset():
    cfg = config("solver=wave2d", "train.ic=impulse_random")
    data = simulate(cfg)
    assert data.shape == (4, 3, 40, 38, 3)
    assert cfg.data.name == "wave2d_ftm"
    assert grid_size(cfg) == (40, 38)


def test_output_root_follows_environment(monkeypatch):
    monkeypatch.setenv("FA2023_OUTPUT", "/scratch/user/fa2023")
    assert config().data.path.startswith("/scratch/user/fa2023/datasets/")
    monkeypatch.delenv("FA2023_OUTPUT")
    assert config().data.path.startswith("output/datasets/")


def test_modalplate_has_the_initial_conditions_of_linearplate():
    plate = ("solver/damping=nodamping", "solver.gamma=340.0", "solver.kappa=0.0", "train.ic=pluck")
    fd = simulate(config(*plate))
    modal_cfg = config("solver=modalplate", *plate)
    modal = simulate(modal_cfg)
    assert modal.shape == fd.shape
    assert np.allclose(modal[:, 0], fd[:, 0], atol=1e-6)
    assert not np.allclose(modal[:, -1], fd[:, -1], atol=1e-6)
    assert modal_cfg.solver.dataset_name == "modalplate_gamma_340.0-kappa_0.0-damping_nodamping"


def ftm_like_datasets(num=4, steps=3):
    membrane = ("solver=modalplate", "solver/damping=nodamping", "solver.gamma=340.0", "solver.kappa=0.0")
    plate = simulate(config(*membrane, "train.ic=ftm_impulse_random",
                            f"train.num_variations={num}", f"train.num_steps_train={steps}"))
    wave = simulate(config("solver=wave2d", "train.ic=impulse_random",
                           f"train.num_variations={num}", f"train.num_steps_train={steps}"))
    return plate, wave


def test_ftm_initial_conditions_reuse_the_wave2d_draws():
    from scipy.fft import dctn, dstn

    plate, wave = ftm_like_datasets()
    for i in range(4):
        u0, p0 = plate[i, 0, :, :, 0].astype(np.float64), wave[i, 0, :, :, 0].astype(np.float64)
        assert np.allclose(u0[[0, -1]], 0) and np.allclose(u0[:, [0, -1]], 0)  # u = 0 at the edges
        if i < 2:  # impulses (sine against cosine amplitudes): the same position, within a grid point
            peak_plate = np.unravel_index(u0.argmax(), u0.shape)
            peak_wave = np.unravel_index(p0.argmax(), p0.shape)
            assert np.abs(np.subtract(peak_plate, peak_wave)).max() <= 1
        else:  # random fields: the same mode amplitudes
            # unnormalised DCT-I: exact for sampled cosines (the orthonormal one rescales the endpoints)
            a_plate = dstn(u0[1:-1, 1:-1], type=1)[:25, :25]
            a_wave = dctn(p0, type=1)[1:26, 1:26]
            assert np.corrcoef(a_plate.ravel(), a_wave.ravel())[0, 1] > 0.9999


def test_ftm_initial_conditions_stay_band_limited():
    from scipy.fft import dstn

    plate, _ = ftm_like_datasets(steps=40)
    a = dstn(plate[:, -1, 1:-1, 1:-1, 0].astype(np.float64), type=1, axes=(1, 2), norm="ortho")
    outside = a.copy()
    outside[:, :25, :25] = 0
    assert np.abs(outside).max() < 1e-5 * np.abs(a).max()
