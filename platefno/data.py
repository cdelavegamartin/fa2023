"""Generation, splitting and standardisation of the datasets.

A dataset is one raw (unnormalised) array of shape
(trajectories, time steps, x, y, channels), saved as .npy by generate_dataset.py.
solver.name selects the system: "linearplate" (finite-difference stiff plate,
channels displacement and velocity), "modalplate" (the same plate, solved exactly in
its modes) or "wave2d" (FTM 2D wave equation of Parker et al., channels pressure and
the two particle velocities).
"""

import numpy as np
import torch

from platefno.solver.linear_plate_solver import LinearPlateSolver
from platefno.solver.modal_plate_solver import ModalPlateSolver
from platefno.solver.wave_solver_2d import WaveSolver2D
from platefno.util.conf import get_t60


def make_solver(cfg, num_steps=None):
    """Solver of the config for num_steps time steps (default: the training length).

    The domain is [0, 1] x [0, domain.aspect_ratio] with domain.nx points along x.
    """
    fs = cfg.domain.sampling_rate
    duration = (num_steps or cfg.train.num_steps_train) / fs
    if cfg.solver.name == "wave2d":
        return WaveSolver2D(
            Fs=fs,
            dur=duration,
            lx=1.0,
            ly=cfg.domain.aspect_ratio,
            spatial_delta=1.0 / cfg.domain.nx,
            c0=cfg.solver.c0,
            modes=cfg.solver.modes,
        )
    plate = ModalPlateSolver if cfg.solver.name == "modalplate" else LinearPlateSolver
    return plate(
        SR=fs,
        TF=duration,
        gamma=cfg.solver.gamma,
        kappa=cfg.solver.kappa,
        t60=get_t60(cfg),
        aspect_ratio=cfg.domain.aspect_ratio,
        Nx=cfg.domain.nx,
    )


def grid_size(cfg):
    """(x, y) grid points of the config's solver."""
    solver = make_solver(cfg, num_steps=2)
    if cfg.solver.name == "wave2d":
        return solver.numXs, solver.numYs
    return solver.Nx, solver.Ny


def random_pluck(solver, u0_max, v0_max):
    ctr = 0.6 * np.random.rand(2) + 0.2  # centre between 0.2 and 0.8 of the side lengths
    wid = 0.1 + np.random.rand(1) * 0.1  # width between 0.1 and 0.2
    return solver.create_pluck(ctr, wid, u0_max, v0_max)


FTM_MODES = 25  # modes per dimension of the FTM initial conditions (as wave2d.yaml)


def ftm_mode_amplitudes(ic, index, num, nx, aspect_ratio):
    """Amplitudes (FTM_MODES, FTM_MODES), indexed [m - 1, n - 1], of the initial state of
    the wave2d dataset: an impulse at a random position or a random field, drawn with
    the same random numbers as wave_initial_condition (same data seed, same draws).

    In the FTM, each mode is a conjugate pair, and the initial field of mode (m, n) has
    the amplitude fe[mu] + fe[mu + Mu]: 8 cos(m pi xe) cos(n pi ye / ly) for an impulse
    (Ka3 in both halves) and the sum of two random draws for a random field.
    For an impulse, the plate amplitudes use sines in place of cosines, so the field is an
    impulse at the same position with u = 0 at the edges.
    """
    ws = WaveSolver2D(lx=1.0, ly=aspect_ratio, spatial_delta=1.0 / nx, modes=FTM_MODES)
    if ic == "ftm_impulse" or (ic == "ftm_impulse_random" and index < num // 2):
        xe, ye = np.random.rand(1), np.random.rand(1)  # the draws of create_impulse
        m = np.arange(1, FTM_MODES + 1)
        return 8 * np.outer(np.sin(m * np.pi * xe), np.sin(m * np.pi * ye))
    if ic in ("ftm_random", "ftm_impulse_random"):
        fe = np.ravel(ws.create_random_initial())
        half = FTM_MODES**2
        # mode index mu = (n - 1) * FTM_MODES + (m - 1), as in WaveSolver2D
        return (fe[:half] + fe[half:]).reshape(FTM_MODES, FTM_MODES).T
    raise ValueError("Invalid type of initial condition")


def ftm_initial_condition(solver, ic, index, num):
    """Plate at rest, with the initial displacement sum_{m, n <= FTM_MODES} of
    a[m, n] sin(m pi x) sin(n pi y / ly): the modes, frequencies (for kappa = 0) and random
    draws of the wave2d dataset, with sine in place of cosine modes."""
    a = ftm_mode_amplitudes(ic, index, num, solver.Nx, solver.aspect_ratio)
    m = np.arange(1, FTM_MODES + 1)
    x = np.arange(solver.Nx) * solver.hx
    y = np.arange(solver.Ny) * solver.hy
    sx = np.sin(np.outer(m, x) * np.pi)
    sy = np.sin(np.outer(m, y) * np.pi / solver.aspect_ratio)
    u0 = np.einsum("mn,mx,ny->xy", a, sx, sy)
    return np.concatenate((u0.ravel(), np.zeros(solver.ss)))


def initial_condition(solver, ic, index, num, u0_max=1.0, v0_max=0.0):
    """Plate: pluck, random field, alternating mix of both, or the impulses and random
    fields of the wave2d dataset (ftm_impulse, ftm_random, ftm_impulse_random)."""
    if ic.startswith("ftm_"):
        return ftm_initial_condition(solver, ic, index, num)
    if ic == "pluck" or (ic == "mix" and index % 2 == 0):
        return random_pluck(solver, u0_max, v0_max)
    if ic in ("random", "mix"):
        return solver.create_random_initial(u0_max=u0_max, v0_max=v0_max)
    raise ValueError("Invalid type of initial condition")


def wave_initial_condition(solver, ic, index, num):
    """2D wave: impulse at a random position or random field; "impulse_random" gives
    impulses for the first half and random fields for the second (as in Parker et al.)."""
    if ic == "impulse" or (ic == "impulse_random" and index < num // 2):
        return solver.create_impulse(np.random.rand(1), np.random.rand(1))
    if ic in ("random", "impulse_random"):
        return solver.create_random_initial()
    raise ValueError("Invalid type of initial condition")


def trajectory(cfg, solver, index):
    """One simulated trajectory (time steps, x, y, channels)."""
    n = cfg.train.num_variations
    if cfg.solver.name == "wave2d":
        _, _, pressure, velocity_x, velocity_y = solver.solve(
            wave_initial_condition(solver, cfg.train.ic, index, n)
        )
        state = [pressure, velocity_x, velocity_y]
    else:
        u, v, _ = solver.solve(initial_condition(solver, cfg.train.ic, index, n))
        state = [u, v]
    return np.stack(state, axis=-1).transpose(2, 0, 1, 3)


def simulate(cfg):
    """Simulate cfg.train.num_variations trajectories of cfg.train.num_steps_train
    steps, seeding numpy with cfg.data.seed.

    Returns a float32 array (trajectories, time steps, x, y, channels).
    """
    np.random.seed(cfg.data.seed)
    solver = make_solver(cfg)
    return np.stack(
        [trajectory(cfg, solver, i) for i in range(cfg.train.num_variations)]
    ).astype(np.float32)


def split(data, val_split):
    """Training and validation trajectories; the last ceil(val_split * n) validate."""
    num_validation = int(np.ceil(val_split * data.shape[0]))
    return data[:-num_validation], data[-num_validation:]


def channel_stats(data):
    """Per-channel mean and standard deviation over trajectories, time and space."""
    axes = tuple(range(data.ndim - 1))
    return data.mean(axis=axes), data.std(axis=axes)


def standardize(data, mean, std):
    """(data - mean) / std per channel, as a float32 torch tensor."""
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return torch.from_numpy(((data - mean) / std).astype(np.float32))
