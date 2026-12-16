import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from platefno.util.eval import (
    extrapolation_ic,
    load_extrapolation_data,
    format_parameter,
    label_variants,
    run_settings,
    validation_seeds,
    with_variant_columns,
)
import validate_2d_plate
from validate_2d_plate import create_latex_table_val_results_single_ic


def config(nnarch=None, train=None):
    return OmegaConf.create(
        {
            "solver": {"gamma": 100.0, "kappa": 0.1, "damping": {"name": "freqdependent"}},
            "nnarch": {"width": 8, **(nnarch or {})},
            "train": {"ic": "pluck", "random_seed": 0, **(train or {})},
        }
    )


def test_run_settings_defaults_for_old_configs():
    settings = run_settings(config())
    assert settings["full_spectrum"] is False
    assert settings["clip_jointly"] is True


def test_run_settings_dataset_name():
    assert run_settings(config())["dataset"] == "gamma_100.0-kappa_0.1"
    cfg = config()
    cfg.data = {"name": "wave2d_ftm"}
    assert run_settings(cfg)["dataset"] == "wave2d_ftm"


def test_old_rows_get_a_dataset_name():
    df = pd.DataFrame(rows(False)).drop(columns=["dataset"])
    assert set(with_variant_columns(df)["dataset"]) == {"gamma_100.0-kappa_0.1"}


def test_validation_seeds_lists_sibling_seed_directories(tmp_path):
    variant = tmp_path / "ic_pluck" / "full_spectrum_False-clip_jointly_False"
    for seed in (0, 1, 5):
        (variant / f"seed_{seed}").mkdir(parents=True)
    run = variant / "seed_1"
    assert validation_seeds(str(run), "pluck") == [0, 1, 5]
    assert validation_seeds(str(run), "random") == []
    assert list(validation_seeds(str(run), "pluck", num_seeds=2)) == [0, 1]


def test_run_settings_reads_new_options():
    settings = run_settings(
        config({"full_spectrum": True}, {"clip_jointly": False})
    )
    assert settings["full_spectrum"] is True
    assert settings["clip_jointly"] is False


def rows(full_spectrum, clip_jointly=False, mse=1.0):
    return [
        {
            "model": model,
            "dataset": "gamma_100.0-kappa_0.1",
            "gamma": 100.0,
            "kappa": 0.1,
            "ic_train": "pluck",
            "ic_eval": "pluck",
            "seed_train": 0,
            "seed_eval": 0,
            "full_spectrum": full_spectrum,
            "clip_jointly": clip_jointly,
            "mse_u": mse,
            "mse_v": mse,
        }
        for model in ("gru", "rnn", "ref")
    ]


def test_labels_name_full_spectrum_and_mixed_clipping():
    df = pd.DataFrame(rows(False) + rows(True))
    assert set(label_variants(df)["model"]) == {
        "FGRU",
        "FRNN",
        "REF",
        "FGRU, full spectrum",
        "FRNN, full spectrum",
        "REF, full spectrum",
    }
    mixed = pd.DataFrame(rows(False, clip_jointly=True) + rows(False, clip_jointly=False))
    assert "FGRU, joint clip" in set(label_variants(mixed)["model"])


def test_labels_for_old_results_without_variant_columns():
    df = pd.DataFrame(rows(False)).drop(columns=["full_spectrum", "clip_jointly"])
    assert set(label_variants(df)["model"]) == {"FGRU", "FRNN", "REF"}


def test_table_keeps_variants_apart(tmp_path):
    df = pd.DataFrame(rows(False, mse=0.5) + rows(True, mse=0.1))
    table = create_latex_table_val_results_single_ic(
        df, ic="pluck", file=str(tmp_path / "val.tex")
    )
    assert len(table) == 6
    models = table.index.get_level_values("Model")
    row = table.loc[("gamma_100.0-kappa_0.1", "100.0", "0.1", "FGRU")]
    assert row["Displacement"].iloc[0].startswith("0.5000")
    assert "FGRU, full spectrum" in models
    assert (tmp_path / "val.tex").exists()


def test_run_settings_without_plate_parameters():
    cfg = OmegaConf.create(
        {
            "solver": {"name": "wave2d"},
            "data": {"name": "wave2d_ftm"},
            "nnarch": {"width": 8},
            "train": {"ic": "impulse_random", "random_seed": 0},
        }
    )
    settings = run_settings(cfg)
    assert settings["dataset"] == "wave2d_ftm"
    assert settings["gamma"] is None and settings["damping"] is None
    assert format_parameter(settings["gamma"]) == "-"
    assert format_parameter(100.0) == "100.0"


def test_evaluate_run_validates_only_on_the_own_initial_condition(monkeypatch):
    calls = []
    cfg = config(train={"ic": "ftm_impulse_random"})
    monkeypatch.setattr(validate_2d_plate, "load_models_from_dir", lambda d: (None, None, None))
    monkeypatch.setattr(validate_2d_plate, "get_config", lambda d: cfg)
    monkeypatch.setattr(validate_2d_plate, "get_device", lambda c: "cpu")
    monkeypatch.setattr(validate_2d_plate, "load_data", lambda d: (torch.zeros(1), torch.zeros(1)))
    monkeypatch.setattr(validate_2d_plate, "calculate_mse_per_timestep", lambda *a: (None, None, None))
    monkeypatch.setattr(validate_2d_plate, "plot_mse_per_timestep", lambda *a: None)
    monkeypatch.setattr(
        validate_2d_plate, "calculate_mse_crossval", lambda d, **kw: calls.append(kw)
    )
    validate_2d_plate.evaluate_run("run")
    assert calls == [{"ic_eval": ["ftm_impulse_random"]}]


def test_extrapolation_ic_from_the_extrapolation_path():
    cfg = config(train={"ic": "ftm_impulse"})
    cfg.data = {"extrapolation": {"path": "out/datasets/x/ic_ftm_impulse_random-n_30-steps_2000-seed_5.npy"}}
    assert extrapolation_ic(cfg) == "ftm_impulse_random"


def test_extrapolation_ic_of_earlier_runs_is_the_training_ic():
    # Runs saved before data.extrapolation existed
    assert extrapolation_ic(config()) == "pluck"
    # Runs with the default path, which interpolates train.ic
    cfg = config(train={"ic": "ftm_impulse_random"})
    cfg.data = {"extrapolation": {"path": "d/ic_${train.ic}-n_30-steps_2000-seed_5.npy"}}
    assert extrapolation_ic(cfg) == "ftm_impulse_random"


def test_load_extrapolation_data_from_another_path(tmp_path):
    # A run whose own extrapolation set has 1s; the other set has 2s
    run = tmp_path / "run"
    (run / ".hydra").mkdir(parents=True)
    (run / "model").mkdir()
    own, other = tmp_path / "own.npy", tmp_path / "other.npy"
    np.save(own, np.ones((4, 5, 3, 3, 2)))
    np.save(other, np.full((4, 5, 3, 3, 2), 2.0))
    OmegaConf.save({"data": {"extrapolation": {"path": str(own)}}}, run / ".hydra" / "config.yaml")
    torch.save(torch.tensor([10.0, 100.0]), run / "model" / "norms.pt")
    model_input, target = load_extrapolation_data(str(run), 3, 2)
    assert model_input.shape == (2, 1, 3, 3, 2) and target.shape == (2, 2, 3, 3, 2)
    assert np.all(target[..., 0] == 10.0) and np.all(target[..., 1] == 100.0)
    _, target = load_extrapolation_data(str(run), 3, 2, path=str(other))
    assert np.all(target[..., 0] == 20.0) and np.all(target[..., 1] == 200.0)
    _, target = load_extrapolation_data(str(run), 3, 2, path=str(other), scale=0.5)
    assert np.all(target[..., 0] == 10.0) and np.all(target[..., 1] == 100.0)
