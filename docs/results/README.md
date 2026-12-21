# Full-spectrum sweep and the 340 m/s datasets: results

Status: results of tasks 1–216 of `slurm/fullsweep.sbatch`.

This document gives the results of the full sweep: the replication of the paper, the effect of the full spectrum and of separate gradient clipping, and the comparison of the datasets with a wave speed of 340 m/s.
It replaces the earlier reports `full-spectrum-sweep/README.md` (PR #13) and `plate-vs-wave2d-spectra/README.md` (PRs #14 and #17), which are in the history of the repository.

The scripts in this directory make all the tables and figures from the result files and the datasets (see [Reproduce](#reproduce)): `tables.py` the tables of section 3, `spectra.py` and `plucks.py` the numbers and figures of section 4, `ic_split.py` the relative MSE by IC type of section 7, `pluck_extrapolation.py` the evaluation on plucks of section 7.

## 1. Definitions and assumptions

### Glossary

The report uses these terms; the code names, configuration values, dataset names and paths do not change.

| Term | Short name | Meaning | Code |
|---|---|---|---|
| Stiff membrane | SM | The linear membrane with stiffness of the paper, u_tt = γ² ∇²u − κ² ∇⁴u with damping; with κ=0, the 2D wave equation. "Plate" in the code. | `solver=linearplate`, `solver=modalplate` |
| Acoustic wave | AW | The 2D acoustic wave equation in pressure and particle velocity (p, vx, vy), with rigid walls, as in Parker et al. | `solver=wave2d` |
| FD solver | FD | The finite-difference solver of the SM: 5-point Laplacian and an adaptive Runge–Kutta integration in time. | `LinearPlateSolver` |
| Modal solver | modal | The solver of the SM in its sine modes, with the closed-form solution of each mode in time. For a free vibration, it gives the same samples as an FTM with impulse invariance. | `ModalPlateSolver` |
| FTM solver | FTM | The functional transformation method solver of the AW in its cosine modes 1–25 per dimension; it advances each mode with the exact matrix exponential of one time step. | `WaveSolver2D` |
| Plucks | plucks | Raised-cosine initial displacements, at rest. | `train.ic=pluck` |
| Impulse/random mix | IR mix | Initial conditions of which the first half are impulses and the second half random fields, in the modes of the solver, at rest. | `train.ic=impulse_random` (AW), `train.ic=ftm_impulse_random` (SM) |

A dataset label gives the system, its parameters, the solver and the initial conditions, for example "SM γ=340, κ=0, modal, IR mix".
The four datasets of the paper use the FD solver and plucks, and their labels give only the parameters, for example "SM γ=1, κ=0.1".
The AW dataset is "AW, FTM, IR mix".

### Models and variants

- **Models:** FGRU, FRNN and REF, as in the paper. FGRU and FRNN use `FourierConv2d`; REF uses `SpectralConv2d`.
- **Spectrum:** "original" is the `FourierConv2d` of the paper, which keeps only the kx >= 0 half of the 2D spectrum; "full" (`nnarch.full_spectrum=true`) also keeps the kx < 0 half. The option does not change REF.
- **Clipping:** "joint" clips the concatenated gradients of the three models together, as in the paper; "separate" (`train.clip_jointly=false`) clips the gradients of each model on its own.
- **Variants:** the four combinations of spectrum and clipping. The variant "original, joint" has the training set-up of the paper; the [caveats](#9-caveats) list the differences.
- **Seeds:** 0, 1 and 2. The seed sets only the initial weights; all seeds and variants of a dataset use the same training data and the same batch order.

### Training and data

- Each training dataset has 1024 trajectories of 40 steps (data seed 0); the last 10% (103 trajectories) are the validation set.
- Each extrapolation dataset has 30 trajectories of 2000 steps (data seed 5).
- Training uses 5000 epochs, batch size 400, AdamW and OneCycleLR, with a log10 MSE loss over steps 1–39, as in the paper.
- **Normalisation:** each channel is divided by a scale computed from the training split; no mean is subtracted. The scale is the standard deviation computed by `numpy.std` in float32, which is approximately 1% less than the exact standard deviation (for example −1.4% and −0.7% for the two channels of the modal solver dataset with plucks). Training and evaluation use the same saved scale (`norms.pt`). All MSE values are in these normalised units.
- For the AW dataset, the tables give the pressure as "displacement" and the x-velocity as "velocity"; the model also predicts the y-velocity.

### Metrics

- **Validation MSE:** the MSE over steps 1–39 on the validation set of the run's own dataset; the tables give the mean (std) over the 3 seeds.
- **Rate of diverging runs:** the fraction of (IC, channel) pairs of the 30 extrapolation ICs whose MSE becomes infinite within 2000 steps, as in the paper; the tables give the mean [min, max] over the 3 seeds. A prediction that stays finite does not count as diverging, whatever its error.
- **MSE at a step:** for each run, the displacement MSE at that time step, median over the 30 extrapolation ICs (an IC whose MSE is infinite or NaN counts as infinite). The tables give the median [min, max] of this value over the 3 seeds, at steps 39 (the last step of the training horizon), 100, 1000 and 1999 (the last step of the extrapolation). Time step t is the t-th predicted step; step 0 is the input.
- **Zero prediction:** the MSE of a prediction of 0 at the same step, which is the mean square of the normalised target (median over the ICs and runs of the dataset).
  Each run normalises with the statistics of its own training set, so runs with different training sets can have different zero predictions on the same extrapolation set (section 7).
- **Large values:** the models compute in float32, so a value of approximately 3.4e38 is the largest float32 number (an overflow just before the MSE becomes infinite).

### Summary statistics and significant figures

- **Validation MSE: mean (std) over the 3 seeds.** The values are finite and of similar size for the 3 seeds, and the paper gives the validation MSE as mean (std), so the tables can be compared with the paper's table. The std is rounded to one significant figure, or two if its first figure is 1, and the mean is rounded to the same decimal place (the paper's tables use a fixed 4 decimals, which for its values is the same rule; for values below 0.001 the fixed 4 decimals give, for example, 0.0001 (0.0000)).
- **Rate of diverging runs: mean [min, max] over the 3 seeds,** as in the paper. A rate is bounded to [0, 1] and the seeds often give values at both ends (for example 0.00 and 1.00), so a std does not describe the spread; with 3 seeds, [min, max] gives all of the sample. Two decimals: the resolution of a rate is 1/60.
- **MSE at a step: median [min, max] over the 3 seeds, two significant figures.** The values can be infinite and extend over many orders of magnitude, so the mean and the std are not defined or are dominated by one seed; the median and [min, max] are defined for infinite values. The same statistic is used over the ICs (median) and in the figures (median line, [min, max] band).

### Stored results

The evaluation writes, under the sweep directory:

- `crossval_total.feather`: the validation MSE of every run and model, both channels (float32, the precision of the computation); per run, `validation/crossval.feather`. Each run also keeps its validation predictions and targets (`validation/val_<model>_out.npy`, `validation_input.npy`, `validation_output.npy`), from which any validation statistic can be recomputed.
- `divergence.feather` (and one per evaluated subdirectory): the rate of diverging runs per run and model; per run, `validation/div_rate.feather`.
- `long_term_mse.feather`: the MSE of every run, model (and the zero prediction), extrapolation IC, channel and time step 1–120, 1000 and 1999, in long format with the run settings and the IC type (`long_term_mse.py`).
- `pluck_extrapolation_mse.feather`: the same for the full-spectrum SM, modal runs of every training set on the plucks of SM, modal, plucks, with an `amplitude` column (`pluck_extrapolation.py`, section 7).
- per run, `validation/extrapolation_mse.npz`: the complete per-step record, `mse` with shape (model, IC, step, channel) in float32, for all 1999 steps and all channels, with the axis labels `models`, `steps` and `channels`.

## 2. Datasets

| Dataset | Solver | Initial conditions | Tasks | In the paper |
|---|---|---|---|---|
| SM γ=1, κ=0.1; γ=1, κ=1; γ=100, κ=0.1; γ=100, κ=1 | FD solver, frequency-dependent damping | Plucks | 1–96 | Yes |
| SM γ=340, κ=0, FD, plucks | FD solver with κ=0, no damping; wave speed of the 2D wave equation of Parker et al. | Plucks | 97–120 | No |
| AW, FTM, IR mix | FTM solver of the 2D wave equation of Parker et al. (rigid walls, 25 modes per dimension, 3 channels, damping 1/s) | First half impulses, second half random fields | 121–144 | No |
| SM γ=340, κ=0, modal, plucks | The PDE, grid, boundary conditions and initial conditions of SM γ=340, κ=0, FD, plucks, solved with the modal solver (`solver=modalplate`) | Plucks | 145–168 | No |
| SM γ=340, κ=0, modal, IR mix | `solver=modalplate`, γ=340, κ=0; the impulses and random fields of the AW dataset, in sine modes 1–25 (`train.ic=ftm_impulse_random`) | First half impulses, second half random fields | 169–192 | No |
| SM γ=340, κ=0, modal, impulses | As SM γ=340, κ=0, modal, IR mix, with impulses only (`train.ic=ftm_impulse`); full spectrum only | Impulses | 193–204 | No |
| SM γ=340, κ=0, modal, random fields | As SM γ=340, κ=0, modal, IR mix, with random fields only (`train.ic=ftm_random`); full spectrum only | Random fields | 205–216 | No |

With κ=0, the SM PDE is the 2D wave equation u_tt = γ² ∇²u, with u = 0 and ∇²u = 0 at the edges.
The code labels this boundary condition "clamped"; the difference matrices impose a simply supported condition.

## 3. Results of the sweep

### 3.1 Validation MSE

The paper column is from the paper's validation table: mean (std) over 9 (model, validation set) pairs; * excludes a single diverging evaluation.

Displacement:

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate | Paper |
|---|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.00067 (0.00014) | 0.00008 (0.00004) | 0.00040 (0.00005) | 0.000060 (0.000007) | 0.0007 (0.0001) |
| SM γ=1, κ=0.1 | FRNN | 0.009 (0.007) | 0.00082 (0.00014) | 0.005 (0.004) | 0.0009 (0.0002) | 0.0028 (0.0024) |
| SM γ=1, κ=0.1 | REF | 0.0023 (0.0004) | 0.0023 (0.0004) | 0.0024 (0.0003) | 0.0026 (0.0002) | 0.0019 (0.0009) |
| SM γ=1, κ=1 | FGRU | 0.0048 (0.0007) | 0.00043 (0.00008) | 0.0026 (0.0003) | 0.000365 (0.000008) | 0.0039 (0.0007) |
| SM γ=1, κ=1 | FRNN | 0.006 (0.004) | 0.00080 (0.00019) | 0.004 (0.003) | 0.0008 (0.0004) | 0.0020 (0.0014) |
| SM γ=1, κ=1 | REF | 0.0034 (0.0006) | 0.0036 (0.0005) | 0.0038 (0.0008) | 0.0036 (0.0008) | 0.0023 (0.0005)* |
| SM γ=100, κ=0.1 | FGRU | 0.0045 (0.0008) | 0.00042 (0.00016) | 0.0027 (0.0004) | 0.0006 (0.0003) | 0.0050 (0.0002) |
| SM γ=100, κ=0.1 | FRNN | 0.003 (0.004) | 0.0016 (0.0016) | 0.002 (0.002) | 0.0010 (0.0004) | 0.0011 (0.0007) |
| SM γ=100, κ=0.1 | REF | 0.0024 (0.0006) | 0.0026 (0.0009) | 0.0026 (0.0009) | 0.0026 (0.0008) | 0.0017 (0.0002) |
| SM γ=100, κ=1 | FGRU | 0.0065 (0.0004) | 0.0007 (0.0002) | 0.0040 (0.0005) | 0.0006 (0.0003) | 0.0072 (0.0002) |
| SM γ=100, κ=1 | FRNN | 0.004 (0.005) | 0.0008 (0.0003) | 0.003 (0.003) | 0.00070 (0.00011) | 0.0012 (0.0003) |
| SM γ=100, κ=1 | REF | 0.0024 (0.0007) | 0.0024 (0.0008) | 0.0027 (0.0009) | 0.0026 (0.0009) | 0.0016 (0.0001) |
| SM γ=340, κ=0, FD, plucks | FGRU | 0.028 (0.004) | 0.0027 (0.0005) | 0.013 (0.004) | 0.0016 (0.0004) | – |
| SM γ=340, κ=0, FD, plucks | FRNN | 0.0053 (0.0015) | 0.0006 (0.0003) | 0.0050 (0.0011) | 0.0006 (0.0003) | – |
| SM γ=340, κ=0, FD, plucks | REF | 0.007 (0.003) | 0.008 (0.005) | 0.007 (0.004) | 0.007 (0.004) | – |
| SM γ=340, κ=0, modal, plucks | FGRU | 0.024 (0.003) | 0.00262 (0.00017) | 0.014 (0.003) | 0.0017 (0.0005) | – |
| SM γ=340, κ=0, modal, plucks | FRNN | 0.0061 (0.0009) | 0.0008 (0.0004) | 0.0055 (0.0005) | 0.0008 (0.0003) | – |
| SM γ=340, κ=0, modal, plucks | REF | 0.005 (0.002) | 0.006 (0.003) | 0.006 (0.002) | 0.006 (0.002) | – |
| SM γ=340, κ=0, modal, IR mix | FGRU | 0.184 (0.004) | 0.0051 (0.0017) | 0.170 (0.005) | 0.0013 (0.0004) | – |
| SM γ=340, κ=0, modal, IR mix | FRNN | 0.171 (0.010) | 0.00059 (0.00018) | 0.161 (0.008) | 0.0008 (0.0002) | – |
| SM γ=340, κ=0, modal, IR mix | REF | 0.0051 (0.0004) | 0.009 (0.007) | 0.0052 (0.0003) | 0.0052 (0.0005) | – |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 0.013 (0.006) | – | 0.0035 (0.0010) | – |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.0014 (0.0003) | – | 0.00146 (0.00020) | – |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.010 (0.004) | – | 0.010 (0.003) | – |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 0.0041 (0.0005) | – | 0.0020 (0.0004) | – |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 0.0015 (0.0012) | – | 0.0017 (0.0014) | – |
| SM γ=340, κ=0, modal, random fields | REF | – | 0.0056 (0.0011) | – | 0.0049 (0.0014) | – |
| AW, FTM, IR mix | FGRU | 0.184 (0.006) | 0.0046 (0.0007) | 0.172 (0.003) | 0.0018 (0.0004) | – |
| AW, FTM, IR mix | FRNN | 0.176 (0.004) | 0.00042 (0.00018) | 0.173 (0.004) | 0.00042 (0.00018) | – |
| AW, FTM, IR mix | REF | 0.0039 (0.0005) | 0.006 (0.003) | 0.0040 (0.0006) | 0.0040 (0.0006) | – |

Velocity:

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate |
|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.006 (0.002) | 0.0009 (0.0006) | 0.0030 (0.0003) | 0.00059 (0.00013) |
| SM γ=1, κ=0.1 | FRNN | 0.020 (0.015) | 0.0032 (0.0009) | 0.012 (0.008) | 0.0029 (0.0008) |
| SM γ=1, κ=0.1 | REF | 0.0091 (0.0019) | 0.0089 (0.0013) | 0.0091 (0.0019) | 0.0096 (0.0019) |
| SM γ=1, κ=1 | FGRU | 0.012 (0.002) | 0.00113 (0.00014) | 0.0065 (0.0008) | 0.00096 (0.00014) |
| SM γ=1, κ=1 | FRNN | 0.018 (0.013) | 0.0026 (0.0007) | 0.012 (0.007) | 0.0026 (0.0015) |
| SM γ=1, κ=1 | REF | 0.0095 (0.0015) | 0.0100 (0.0009) | 0.011 (0.002) | 0.011 (0.003) |
| SM γ=100, κ=0.1 | FGRU | 0.0074 (0.0016) | 0.0008 (0.0003) | 0.0041 (0.0008) | 0.0010 (0.0005) |
| SM γ=100, κ=0.1 | FRNN | 0.006 (0.007) | 0.003 (0.004) | 0.005 (0.005) | 0.0017 (0.0006) |
| SM γ=100, κ=0.1 | REF | 0.0042 (0.0008) | 0.0044 (0.0012) | 0.0046 (0.0012) | 0.0046 (0.0011) |
| SM γ=100, κ=1 | FGRU | 0.0123 (0.0012) | 0.0013 (0.0005) | 0.0073 (0.0010) | 0.0012 (0.0005) |
| SM γ=100, κ=1 | FRNN | 0.009 (0.011) | 0.0015 (0.0006) | 0.008 (0.008) | 0.00135 (0.00019) |
| SM γ=100, κ=1 | REF | 0.0055 (0.0013) | 0.0053 (0.0013) | 0.0061 (0.0017) | 0.0060 (0.0017) |
| SM γ=340, κ=0, FD, plucks | FGRU | 0.049 (0.007) | 0.0063 (0.0011) | 0.024 (0.005) | 0.0034 (0.0007) |
| SM γ=340, κ=0, FD, plucks | FRNN | 0.015 (0.004) | 0.0015 (0.0009) | 0.014 (0.003) | 0.0015 (0.0008) |
| SM γ=340, κ=0, FD, plucks | REF | 0.012 (0.003) | 0.013 (0.005) | 0.013 (0.003) | 0.013 (0.004) |
| SM γ=340, κ=0, modal, plucks | FGRU | 0.052 (0.011) | 0.0073 (0.0011) | 0.031 (0.005) | 0.0044 (0.0016) |
| SM γ=340, κ=0, modal, plucks | FRNN | 0.020 (0.002) | 0.0019 (0.0007) | 0.0183 (0.0012) | 0.0019 (0.0007) |
| SM γ=340, κ=0, modal, plucks | REF | 0.012 (0.003) | 0.013 (0.004) | 0.013 (0.003) | 0.013 (0.003) |
| SM γ=340, κ=0, modal, IR mix | FGRU | 0.182 (0.004) | 0.0027 (0.0007) | 0.170 (0.005) | 0.00080 (0.00009) |
| SM γ=340, κ=0, modal, IR mix | FRNN | 0.154 (0.009) | 0.00031 (0.00012) | 0.144 (0.007) | 0.00036 (0.00012) |
| SM γ=340, κ=0, modal, IR mix | REF | 0.0027 (0.0002) | 0.005 (0.004) | 0.0028 (0.0003) | 0.0028 (0.0003) |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 0.013 (0.005) | – | 0.0036 (0.0011) |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.0015 (0.0003) | – | 0.0015 (0.0002) |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.011 (0.004) | – | 0.011 (0.003) |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 0.0019 (0.0003) | – | 0.00091 (0.00006) |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 0.0007 (0.0003) | – | 0.0008 (0.0002) |
| SM γ=340, κ=0, modal, random fields | REF | – | 0.0028 (0.0004) | – | 0.0027 (0.0006) |
| AW, FTM, IR mix | FGRU | 0.205 (0.006) | 0.0053 (0.0011) | 0.195 (0.004) | 0.0019 (0.0005) |
| AW, FTM, IR mix | FRNN | 0.201 (0.004) | 0.0005 (0.0002) | 0.198 (0.005) | 0.0005 (0.0002) |
| AW, FTM, IR mix | REF | 0.0046 (0.0007) | 0.008 (0.004) | 0.0047 (0.0008) | 0.0047 (0.0008) |

### 3.2 Rate of diverging runs in 2000 steps

The paper column is from the paper's table of diverging runs.

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate | Paper |
|---|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| SM γ=1, κ=0.1 | FRNN | 0.35 [0.00, 1.00] | 0.00 [0.00, 0.00] | 0.74 [0.27, 1.00] | 0.00 [0.00, 0.00] | 0.83 [0.50, 1.00] |
| SM γ=1, κ=0.1 | REF | 0.94 [0.90, 1.00] | 0.88 [0.80, 0.97] | 0.83 [0.57, 0.97] | 0.79 [0.70, 0.87] | 0.76 [0.60, 0.93] |
| SM γ=1, κ=1 | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| SM γ=1, κ=1 | FRNN | 0.36 [0.00, 1.00] | 0.27 [0.00, 0.53] | 0.34 [0.00, 1.00] | 0.01 [0.00, 0.03] | 0.33 [0.00, 1.00] |
| SM γ=1, κ=1 | REF | 0.68 [0.07, 1.00] | 0.53 [0.03, 0.90] | 0.70 [0.10, 1.00] | 0.67 [0.07, 1.00] | 0.68 [0.03, 1.00] |
| SM γ=100, κ=0.1 | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| SM γ=100, κ=0.1 | FRNN | 0.80 [0.40, 1.00] | 0.54 [0.00, 1.00] | 0.99 [0.97, 1.00] | 0.33 [0.00, 1.00] | 0.32 [0.00, 0.63] |
| SM γ=100, κ=0.1 | REF | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.93, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] |
| SM γ=100, κ=1 | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| SM γ=100, κ=1 | FRNN | 0.96 [0.87, 1.00] | 0.63 [0.00, 0.97] | 1.00 [1.00, 1.00] | 0.87 [0.60, 1.00] | 0.83 [0.60, 1.00] |
| SM γ=100, κ=1 | REF | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| SM γ=340, κ=0, FD, plucks | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, FD, plucks | FRNN | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 0.97 [0.90, 1.00] | 1.00 [1.00, 1.00] | – |
| SM γ=340, κ=0, FD, plucks | REF | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.33 [0.00, 1.00] | 0.29 [0.00, 0.87] | – |
| SM γ=340, κ=0, modal, plucks | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, plucks | FRNN | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.76 [0.27, 1.00] | 0.82 [0.47, 1.00] | – |
| SM γ=340, κ=0, modal, plucks | REF | 0.28 [0.00, 0.83] | 0.58 [0.00, 1.00] | 0.33 [0.00, 1.00] | 0.33 [0.00, 1.00] | – |
| SM γ=340, κ=0, modal, IR mix | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, IR mix | FRNN | 0.99 [0.97, 1.00] | 0.00 [0.00, 0.00] | 0.98 [0.93, 1.00] | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, IR mix | REF | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – |
| SM γ=340, κ=0, modal, random fields | REF | – | 0.00 [0.00, 0.00] | – | 0.00 [0.00, 0.00] | – |
| AW, FTM, IR mix | FGRU | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | – |
| AW, FTM, IR mix | FRNN | 0.79 [0.43, 1.00] | 0.00 [0.00, 0.00] | 0.79 [0.47, 1.00] | 0.00 [0.00, 0.00] | – |
| AW, FTM, IR mix | REF | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | – |

### 3.3 MSE at steps 39, 100, 1000 and 1999

Step 39 (the last step of the training horizon):

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate | Zero prediction |
|---|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.00078 [0.00071, 0.0011] | 8.3e-05 [3.3e-05, 0.00011] | 0.00048 [0.00044, 0.00061] | 7e-05 [4.7e-05, 8.2e-05] | 0.99 |
| SM γ=1, κ=0.1 | FRNN | 0.012 [0.0014, 0.014] | 0.0012 [0.00091, 0.0012] | 0.0079 [0.0014, 0.0087] | 0.0011 [0.00083, 0.0013] | 0.99 |
| SM γ=1, κ=0.1 | REF | 0.0036 [0.0022, 0.0037] | 0.0035 [0.0023, 0.0038] | 0.0036 [0.0025, 0.004] | 0.0036 [0.003, 0.0041] | 0.99 |
| SM γ=1, κ=1 | FGRU | 0.0069 [0.0065, 0.0088] | 0.00079 [0.00057, 0.00089] | 0.0039 [0.0031, 0.0045] | 0.00059 [0.00051, 0.00076] | 0.74 |
| SM γ=1, κ=1 | FRNN | 0.009 [0.0016, 0.01] | 0.0013 [0.00099, 0.0019] | 0.0066 [0.0017, 0.0079] | 0.001 [0.001, 0.0022] | 0.74 |
| SM γ=1, κ=1 | REF | 0.0081 [0.0065, 0.0091] | 0.0085 [0.0075, 0.0091] | 0.0094 [0.0073, 0.011] | 0.0093 [0.0068, 0.0096] | 0.74 |
| SM γ=100, κ=0.1 | FGRU | 0.011 [0.0082, 0.012] | 0.00083 [0.00059, 0.0012] | 0.0064 [0.0052, 0.007] | 0.0011 [0.00063, 0.0018] | 0.89 |
| SM γ=100, κ=0.1 | FRNN | 0.0014 [0.00095, 0.011] | 0.0011 [0.001, 0.0037] | 0.0015 [0.0013, 0.0064] | 0.0014 [0.001, 0.0027] | 0.89 |
| SM γ=100, κ=0.1 | REF | 0.0034 [0.0032, 0.0046] | 0.0034 [0.0032, 0.0048] | 0.0038 [0.003, 0.0057] | 0.0038 [0.0029, 0.0052] | 0.89 |
| SM γ=100, κ=1 | FGRU | 0.015 [0.013, 0.016] | 0.0009 [0.0009, 0.0017] | 0.0095 [0.0074, 0.011] | 0.0011 [0.00062, 0.0015] | 0.87 |
| SM γ=100, κ=1 | FRNN | 0.0016 [0.0014, 0.014] | 0.0012 [0.00082, 0.0017] | 0.0017 [0.0016, 0.0099] | 0.0012 [0.001, 0.0013] | 0.87 |
| SM γ=100, κ=1 | REF | 0.0032 [0.0026, 0.0058] | 0.0034 [0.0024, 0.0057] | 0.0034 [0.0031, 0.0068] | 0.0035 [0.0026, 0.0063] | 0.87 |
| SM γ=340, κ=0, FD, plucks | FGRU | 0.057 [0.044, 0.076] | 0.0068 [0.0054, 0.0069] | 0.027 [0.017, 0.035] | 0.0042 [0.0031, 0.0047] | 0.98 |
| SM γ=340, κ=0, FD, plucks | FRNN | 0.015 [0.0086, 0.016] | 0.0015 [0.00093, 0.0024] | 0.015 [0.009, 0.015] | 0.0016 [0.00097, 0.0025] | 0.98 |
| SM γ=340, κ=0, FD, plucks | REF | 0.03 [0.0084, 0.034] | 0.03 [0.0081, 0.043] | 0.031 [0.0081, 0.034] | 0.03 [0.0081, 0.034] | 0.98 |
| SM γ=340, κ=0, modal, plucks | FGRU | 0.068 [0.064, 0.069] | 0.0073 [0.006, 0.0075] | 0.044 [0.037, 0.048] | 0.0053 [0.0028, 0.0059] | 0.98 |
| SM γ=340, κ=0, modal, plucks | FRNN | 0.022 [0.013, 0.023] | 0.0023 [0.0013, 0.0027] | 0.017 [0.013, 0.02] | 0.002 [0.0013, 0.0025] | 0.98 |
| SM γ=340, κ=0, modal, plucks | REF | 0.022 [0.0065, 0.028] | 0.029 [0.0065, 0.042] | 0.025 [0.0074, 0.031] | 0.025 [0.0073, 0.034] | 0.98 |
| SM γ=340, κ=0, modal, IR mix | FGRU | 0.3 [0.27, 0.31] | 0.011 [0.0073, 0.014] | 0.23 [0.22, 0.24] | 0.0031 [0.0016, 0.0033] | 1 |
| SM γ=340, κ=0, modal, IR mix | FRNN | 0.21 [0.2, 0.23] | 0.0012 [0.001, 0.0015] | 0.2 [0.19, 0.21] | 0.0015 [0.0011, 0.0015] | 1 |
| SM γ=340, κ=0, modal, IR mix | REF | 0.0096 [0.0083, 0.01] | 0.0095 [0.0088, 0.029] | 0.0096 [0.0089, 0.01] | 0.0099 [0.0085, 0.011] | 1 |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 0.093 [0.048, 0.093] | – | 0.031 [0.017, 0.034] | 0.6 |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.059 [0.051, 0.065] | – | 0.059 [0.054, 0.066] | 0.6 |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.085 [0.072, 0.11] | – | 0.088 [0.073, 0.11] | 0.6 |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 1.7 [1.6, 1.8] | – | 1.6 [1.6, 1.7] | 3.5 |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 0.74 [0.053, 0.8] | – | 0.56 [0.057, 0.78] | 3.5 |
| SM γ=340, κ=0, modal, random fields | REF | – | 1.4 [1.3, 1.4] | – | 1.4 [1.3, 1.4] | 3.5 |
| AW, FTM, IR mix | FGRU | 0.28 [0.25, 0.39] | 0.0072 [0.0057, 0.008] | 0.23 [0.22, 0.23] | 0.0026 [0.0019, 0.0035] | 1 |
| AW, FTM, IR mix | FRNN | 0.24 [0.23, 0.24] | 0.00047 [0.00036, 0.00092] | 0.23 [0.23, 0.24] | 0.00047 [0.00037, 0.00096] | 1 |
| AW, FTM, IR mix | REF | 0.0072 [0.0062, 0.0076] | 0.011 [0.0069, 0.017] | 0.0075 [0.0062, 0.0078] | 0.0074 [0.0061, 0.0077] | 1 |

Step 100:

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate | Zero prediction |
|---|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.016 [0.014, 0.025] | 0.0084 [0.0068, 0.0093] | 0.013 [0.011, 0.013] | 0.0085 [0.0034, 0.01] | 0.92 |
| SM γ=1, κ=0.1 | FRNN | 0.34 [0.18, 7.1e+06] | 0.1 [0.036, 0.11] | 0.3 [0.15, 32] | 0.06 [0.033, 0.15] | 0.92 |
| SM γ=1, κ=0.1 | REF | 0.047 [0.036, 0.055] | 0.053 [0.035, 0.076] | 0.042 [0.035, 0.051] | 0.054 [0.039, 0.064] | 0.92 |
| SM γ=1, κ=1 | FGRU | 0.65 [0.64, 0.68] | 0.67 [0.58, 0.69] | 0.67 [0.65, 0.88] | 0.62 [0.54, 0.71] | 0.65 |
| SM γ=1, κ=1 | FRNN | 0.66 [0.59, 0.76] | 0.54 [0.35, 0.65] | 0.67 [0.62, 0.69] | 0.52 [0.42, 0.92] | 0.65 |
| SM γ=1, κ=1 | REF | 1.8 [1.4, 1.9] | 1.6 [1.6, 1.8] | 1.7 [1.4, 1.9] | 1.8 [1.5, 1.9] | 0.65 |
| SM γ=100, κ=0.1 | FGRU | 0.93 [0.87, 1.2] | 1 [1, 1.1] | 0.91 [0.89, 1] | 1.1 [0.96, 1.3] | 0.89 |
| SM γ=100, κ=0.1 | FRNN | 0.97 [0.92, 1] | 1 [0.96, 1.1] | 0.98 [0.9, 1] | 1 [0.88, 1.1] | 0.89 |
| SM γ=100, κ=0.1 | REF | 1.3e+21 [1.6e+13, 8e+31] | 2.6e+32 [3.2e+12, 3.4e+38] | 4.8e+17 [4.6e+11, 3e+24] | 6.3e+14 [4e+12, 8.6e+19] | 0.89 |
| SM γ=100, κ=1 | FGRU | 0.98 [0.94, 2.2] | 1 [0.88, 1.2] | 0.95 [0.92, 2.4] | 1.1 [0.91, 1.1] | 0.89 |
| SM γ=100, κ=1 | FRNN | 0.95 [0.89, 1] | 0.85 [0.84, 1.9] | 1 [0.93, 1.2] | 0.79 [0.78, 1.9] | 0.89 |
| SM γ=100, κ=1 | REF | 3.1e+12 [1.3e+07, 1.2e+18] | 8.6e+21 [2e+13, 8.3e+31] | 2.4e+18 [2.5, 1.7e+24] | 2.6e+20 [8.2e+07, 1.4e+32] | 0.89 |
| SM γ=340, κ=0, FD, plucks | FGRU | 1.3 [1.1, 1.9] | 1.2 [1, 1.4] | 1.4 [1.2, 1.6] | 1.2 [1.2, 1.2] | 1 |
| SM γ=340, κ=0, FD, plucks | FRNN | 1.4 [1.1, 8.9] | 1.3 [1.1, 6.6] | 2 [1.1, 9.3] | 1.2 [1.1, 2.9] | 1 |
| SM γ=340, κ=0, FD, plucks | REF | 1.3 [1.2, 1.5] | 1.3 [1.1, 1.5] | 1.2 [1.1, 2.8e+10] | 1.2 [1.2, 3.1e+06] | 1 |
| SM γ=340, κ=0, modal, plucks | FGRU | 1.2 [1.1, 1.2] | 1.2 [1.2, 1.2] | 1.3 [1.1, 2.1] | 1.2 [1.2, 1.6] | 1 |
| SM γ=340, κ=0, modal, plucks | FRNN | 1.6 [1, 8.2] | 9.8 [2.8, 68] | 2.3 [1.1, 4.2] | 6.7 [2.3, 77] | 1 |
| SM γ=340, κ=0, modal, plucks | REF | 1.2e+02 [1.1, 1.6e+02] | 2.3 [1.1, 45] | 1.1 [1, 4.8e+03] | 1.2 [1.1, 1.2e+13] | 1 |
| SM γ=340, κ=0, modal, IR mix | FGRU | 1.7 [1.2, 1.8] | 0.11 [0.098, 0.12] | 1.2 [0.86, 1.4] | 0.039 [0.032, 0.049] | 1 |
| SM γ=340, κ=0, modal, IR mix | FRNN | 1 [0.88, 1.2] | 0.024 [0.013, 0.039] | 0.99 [0.97, 1.1] | 0.027 [0.017, 0.03] | 1 |
| SM γ=340, κ=0, modal, IR mix | REF | 0.15 [0.12, 0.16] | 0.14 [0.13, 0.37] | 0.16 [0.12, 0.16] | 0.15 [0.13, 0.16] | 1 |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 0.53 [0.38, 0.57] | – | 0.19 [0.16, 0.31] | 0.6 |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.22 [0.18, 0.33] | – | 0.22 [0.18, 0.32] | 0.6 |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.31 [0.23, 0.52] | – | 0.31 [0.22, 0.53] | 0.6 |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 1.8 [1.8, 2.3] | – | 1.7 [1.7, 1.8] | 3.5 |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 1.4 [1.4, 2] | – | 1.5 [1.4, 1.9] | 3.5 |
| SM γ=340, κ=0, modal, random fields | REF | – | 1.4 [1.3, 1.4] | – | 1.5 [1.3, 1.5] | 3.5 |
| AW, FTM, IR mix | FGRU | 1.3 [1.1, 1.3] | 0.092 [0.055, 0.1] | 1.2 [0.85, 1.4] | 0.026 [0.02, 0.03] | 0.98 |
| AW, FTM, IR mix | FRNN | 0.84 [0.84, 0.98] | 0.0024 [0.0012, 0.0085] | 0.99 [0.8, 1] | 0.0023 [0.0012, 0.0078] | 0.98 |
| AW, FTM, IR mix | REF | 0.093 [0.081, 0.11] | 0.18 [0.1, 0.19] | 0.088 [0.083, 0.11] | 0.092 [0.08, 0.11] | 0.98 |

Step 1000:

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate | Zero prediction |
|---|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.48 [0.48, 0.57] | 1 [0.74, 1] | 0.49 [0.48, 0.49] | 1 [0.91, 1.1] | 0.47 |
| SM γ=1, κ=0.1 | FRNN | 7.5 [2, ∞] | 9.8 [3.6, 13] | ∞ [3.1e+02, ∞] | 5.1 [1.9, 2.6e+02] | 0.47 |
| SM γ=1, κ=0.1 | REF | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.47 |
| SM γ=1, κ=1 | FGRU | 0.54 [0.51, 0.64] | 0.82 [0.72, 0.94] | 0.72 [0.55, 1.2] | 0.68 [0.56, 0.75] | 0.51 |
| SM γ=1, κ=1 | FRNN | 1.2 [1.1, ∞] | 1.4 [0.52, 1.5] | 1.3 [0.7, ∞] | 1.4 [1.2, 1.6] | 0.51 |
| SM γ=1, κ=1 | REF | ∞ [2.4, ∞] | 2.4 [2.2, ∞] | ∞ [2.4, ∞] | ∞ [2.3, ∞] | 0.51 |
| SM γ=100, κ=0.1 | FGRU | 0.94 [0.91, 1.4] | 0.94 [0.82, 0.94] | 1.3 [1.2, 1.4] | 1.1 [1, 1.2] | 0.82 |
| SM γ=100, κ=0.1 | FRNN | ∞ [0.95, ∞] | 1.4e+35 [8.5e+11, ∞] | ∞ [∞, ∞] | 1.1 [0.85, ∞] | 0.82 |
| SM γ=100, κ=0.1 | REF | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.82 |
| SM γ=100, κ=1 | FGRU | 1.1 [1, 1.3] | 0.85 [0.83, 0.91] | 1.1 [1.1, 1.7] | 0.85 [0.85, 1.1] | 0.82 |
| SM γ=100, κ=1 | FRNN | ∞ [∞, ∞] | ∞ [1.2e+05, ∞] | ∞ [∞, ∞] | 1.7e+38 [1.4, ∞] | 0.82 |
| SM γ=100, κ=1 | REF | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.82 |
| SM γ=340, κ=0, FD, plucks | FGRU | 1.2 [1.1, 1.3] | 1.3 [1.1, 1.6] | 1.4 [1.1, 1.5] | 1.2 [1.2, 1.8] | 0.97 |
| SM γ=340, κ=0, FD, plucks | FRNN | ∞ [∞, ∞] | ∞ [1.2e+32, ∞] | ∞ [∞, ∞] | ∞ [1.3e+34, ∞] | 0.97 |
| SM γ=340, κ=0, FD, plucks | REF | 0.98 [0.97, 1.3] | 1.2 [0.97, 1.6] | 0.99 [0.97, ∞] | 0.98 [0.97, ∞] | 0.97 |
| SM γ=340, κ=0, modal, plucks | FGRU | 1.2 [1.1, 1.4] | 1.3 [1.1, 1.4] | 1.3 [1.2, 1.5] | 1.3 [1.3, 2.4] | 1 |
| SM γ=340, κ=0, modal, plucks | FRNN | ∞ [3.4e+38, ∞] | 3.4e+38 [2.2e+25, ∞] | ∞ [1.4, ∞] | 3.4e+38 [1.5e+05, ∞] | 1 |
| SM γ=340, κ=0, modal, plucks | REF | 3.3e+09 [1, 3.4e+38] | 3.4e+38 [1, ∞] | 1.2 [1, 3.4e+38] | 1.3 [1, ∞] | 1 |
| SM γ=340, κ=0, modal, IR mix | FGRU | 1.8 [1.2, 2.5] | 1.1 [0.94, 1.4] | 1.7 [1.6, 2.1] | 1.4 [0.49, 1.8] | 0.98 |
| SM γ=340, κ=0, modal, IR mix | FRNN | 3.4e+38 [1.4e+15, ∞] | 0.24 [0.23, 0.32] | ∞ [3.4e+38, ∞] | 0.32 [0.3, 0.68] | 0.98 |
| SM γ=340, κ=0, modal, IR mix | REF | 0.72 [0.67, 1.4] | 0.77 [0.7, 2.9] | 0.68 [0.67, 1.4] | 0.72 [0.67, 1.5] | 0.98 |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 1.6 [0.84, 2.1] | – | 3.2 [3, 4.5] | 0.56 |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.57 [0.56, 1] | – | 0.57 [0.56, 1.6] | 0.56 |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.56 [0.56, 0.62] | – | 0.56 [0.56, 0.64] | 0.56 |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 4.8 [1.8, 5.4] | – | 3.3 [2.5, 3.4] | 3.3 |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 2.1 [1.6, 2.8] | – | 2.1 [1.7, 2.4] | 3.3 |
| SM γ=340, κ=0, modal, random fields | REF | – | 1.4 [1.4, 1.5] | – | 1.4 [1.3, 1.5] | 3.3 |
| AW, FTM, IR mix | FGRU | 2 [1.7, 3.8] | 1.7 [1.1, 4.1] | 2.5 [2, 45] | 1.1 [0.39, 2.1] | 0.95 |
| AW, FTM, IR mix | FRNN | ∞ [4.2, ∞] | 0.045 [0.018, 0.24] | 4.8e+30 [2.7, ∞] | 0.043 [0.02, 0.23] | 0.95 |
| AW, FTM, IR mix | REF | 1.4 [1.3, 1.6] | 1.6 [1.4, 2.4] | 1.4 [1.2, 1.8] | 1.3 [1.1, 1.4] | 0.95 |

Step 1999 (the last step of the extrapolation):

| Dataset | Model | Original, joint | Full, joint | Original, separate | Full, separate | Zero prediction |
|---|---|---|---|---|---|---|
| SM γ=1, κ=0.1 | FGRU | 0.42 [0.42, 0.43] | 0.73 [0.45, 0.76] | 0.42 [0.42, 0.43] | 0.68 [0.61, 1] | 0.42 |
| SM γ=1, κ=0.1 | FRNN | 8.7 [2.4, ∞] | 13 [2.8, 84] | ∞ [1.6e+04, ∞] | 4.6 [1.9, 1.4e+05] | 0.42 |
| SM γ=1, κ=0.1 | REF | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.42 |
| SM γ=1, κ=1 | FGRU | 0.47 [0.46, 0.51] | 0.77 [0.59, 0.86] | 0.51 [0.49, 1.2] | 0.62 [0.5, 0.68] | 0.46 |
| SM γ=1, κ=1 | FRNN | 1.1 [1, ∞] | 1.4 [0.46, 3.4e+38] | 1.2 [0.53, ∞] | 1.4 [1.2, 1.5] | 0.46 |
| SM γ=1, κ=1 | REF | ∞ [2.4, ∞] | ∞ [2.3, ∞] | ∞ [2.6, ∞] | ∞ [2.4, ∞] | 0.46 |
| SM γ=100, κ=0.1 | FGRU | 0.98 [0.76, 1.1] | 1.1 [0.86, 1.3] | 1 [0.94, 1] | 1.3 [0.94, 1.5] | 0.76 |
| SM γ=100, κ=0.1 | FRNN | ∞ [0.93, ∞] | ∞ [5.3e+25, ∞] | ∞ [∞, ∞] | 1.2 [0.74, ∞] | 0.76 |
| SM γ=100, κ=0.1 | REF | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.76 |
| SM γ=100, κ=1 | FGRU | 1 [0.9, 1] | 0.82 [0.76, 0.89] | 0.88 [0.77, 1.3] | 0.82 [0.81, 0.93] | 0.69 |
| SM γ=100, κ=1 | FRNN | ∞ [∞, ∞] | ∞ [2.4e+10, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.69 |
| SM γ=100, κ=1 | REF | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 0.69 |
| SM γ=340, κ=0, FD, plucks | FGRU | 1.2 [1.1, 1.5] | 1.4 [1.1, 1.6] | 1.3 [1.2, 2.4] | 1.3 [1.3, 1.7] | 1.1 |
| SM γ=340, κ=0, FD, plucks | FRNN | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | ∞ [∞, ∞] | 1.1 |
| SM γ=340, κ=0, FD, plucks | REF | 1.1 [1.1, 1.4] | 1.6 [1.1, 1.8] | 1.1 [1.1, ∞] | 1.1 [1.1, ∞] | 1.1 |
| SM γ=340, κ=0, modal, plucks | FGRU | 1.1 [1, 1.2] | 1.3 [1.1, 1.3] | 1.1 [1.1, 1.4] | 1.3 [1.2, 2.4] | 1 |
| SM γ=340, κ=0, modal, plucks | FRNN | ∞ [∞, ∞] | ∞ [3.4e+38, ∞] | ∞ [1.4, ∞] | ∞ [2.3e+09, ∞] | 1 |
| SM γ=340, κ=0, modal, plucks | REF | 7.5e+16 [1, ∞] | ∞ [1, ∞] | 1.1 [1, ∞] | 1.3 [1, ∞] | 1 |
| SM γ=340, κ=0, modal, IR mix | FGRU | 1.9 [1.6, 2.1] | 1.8 [1.5, 3.8] | 1.9 [1.8, 2.1] | 1.4 [1.2, 2] | 1 |
| SM γ=340, κ=0, modal, IR mix | FRNN | ∞ [3.4e+38, ∞] | 0.94 [0.58, 1.8] | ∞ [∞, ∞] | 0.53 [0.47, 1.3] | 1 |
| SM γ=340, κ=0, modal, IR mix | REF | 1.5 [1.2, 1.6] | 1.9 [1.3, 2.5] | 1.8 [1.2, 1.9] | 1.7 [1.2, 1.9] | 1 |
| SM γ=340, κ=0, modal, impulses | FGRU | – | 1.4 [0.84, 1.5] | – | 3.6 [3.2, 4.8] | 0.6 |
| SM γ=340, κ=0, modal, impulses | FRNN | – | 0.6 [0.6, 1.5] | – | 0.62 [0.6, 2.1] | 0.6 |
| SM γ=340, κ=0, modal, impulses | REF | – | 0.6 [0.6, 0.72] | – | 0.6 [0.6, 0.74] | 0.6 |
| SM γ=340, κ=0, modal, random fields | FGRU | – | 4.9 [2.2, 5.5] | – | 4.7 [3.6, 5.1] | 3.5 |
| SM γ=340, κ=0, modal, random fields | FRNN | – | 2.7 [1.7, 3.4] | – | 2.5 [1.8, 3.2] | 3.5 |
| SM γ=340, κ=0, modal, random fields | REF | – | 1.6 [1.5, 1.7] | – | 1.6 [1.5, 1.7] | 3.5 |
| AW, FTM, IR mix | FGRU | 2 [1.7, 2.3] | 2.6 [2.1, 5.5] | 2.2 [2, 51] | 1.6 [1.6, 3.7] | 0.92 |
| AW, FTM, IR mix | FRNN | ∞ [4.2, ∞] | 0.12 [0.078, 0.5] | ∞ [1.2e+18, ∞] | 0.11 [0.084, 0.45] | 0.92 |
| AW, FTM, IR mix | REF | 3 [1.5, 3.1] | 2.6 [2.5, 4.1] | 2.8 [1.7, 3.1] | 2.5 [1.6, 3.2] | 0.92 |

### 3.4 MSE against time step (steps 1–120)

For each run, the median over the ICs of the displacement MSE (the pressure MSE for the AW dataset) at each step; the line is the median over the 3 seeds and the band their [min, max]. The dashed line is the zero prediction, the grey band the training horizon (steps 1–39). Steps 1–120 are three times the training horizon. A line that leaves the top of an axis has diverged (more than half of the ICs of that seed have an infinite MSE).

| Dataset | Figure |
|---|---|
| SM γ=1, κ=0.1 | ![](fig_long_term_gamma_1.0-kappa_0.1-damping_freqdependent-ic_pluck.png) |
| SM γ=1, κ=1 | ![](fig_long_term_gamma_1.0-kappa_1.0-damping_freqdependent-ic_pluck.png) |
| SM γ=100, κ=0.1 | ![](fig_long_term_gamma_100.0-kappa_0.1-damping_freqdependent-ic_pluck.png) |
| SM γ=100, κ=1 | ![](fig_long_term_gamma_100.0-kappa_1.0-damping_freqdependent-ic_pluck.png) |
| SM γ=340, κ=0, FD, plucks | ![](fig_long_term_gamma_340.0-kappa_0.0-damping_nodamping-ic_pluck.png) |
| SM γ=340, κ=0, modal, plucks | ![](fig_long_term_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_pluck.png) |
| SM γ=340, κ=0, modal, IR mix | ![](fig_long_term_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_ftm_impulse_random.png) |
| SM γ=340, κ=0, modal, impulses | ![](fig_long_term_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_ftm_impulse.png) |
| SM γ=340, κ=0, modal, random fields | ![](fig_long_term_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_ftm_random.png) |
| AW, FTM, IR mix | ![](fig_long_term_wave2d_ftm-ic_impulse_random.png) |

### 3.5 Example extrapolations (2000 steps)

MSE per step of the 30 extrapolation ICs for the 3 seeds, joint clipping, original spectrum (top row) and full spectrum (bottom row); one line per IC and seed, IC 4 of seed 0 in red, the blue band the training horizon (`extrapolation_examples.py`). The y-axis is linear from 0 to 5; a line that leaves the top of an axis has a larger MSE. For the AW dataset, the channel is the pressure; [section 4.5](#45-initial-condition-types-in-the-aw-dataset) explains the two groups of curves.

| Dataset | Figure |
|---|---|
| SM γ=1, κ=0.1 | ![](fig_extrapolation_gamma_1.0-kappa_0.1-damping_freqdependent-ic_pluck.png) |
| SM γ=1, κ=1 | ![](fig_extrapolation_gamma_1.0-kappa_1.0-damping_freqdependent-ic_pluck.png) |
| SM γ=100, κ=0.1 | ![](fig_extrapolation_gamma_100.0-kappa_0.1-damping_freqdependent-ic_pluck.png) |
| SM γ=100, κ=1 | ![](fig_extrapolation_gamma_100.0-kappa_1.0-damping_freqdependent-ic_pluck.png) |
| SM γ=340, κ=0, FD, plucks | ![](fig_extrapolation_gamma_340.0-kappa_0.0-damping_nodamping-ic_pluck.png) |
| SM γ=340, κ=0, modal, plucks | ![](fig_extrapolation_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_pluck.png) |
| SM γ=340, κ=0, modal, IR mix | ![](fig_extrapolation_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_ftm_impulse_random.png) |
| SM γ=340, κ=0, modal, impulses | ![](fig_extrapolation_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_ftm_impulse.png) |
| SM γ=340, κ=0, modal, random fields | ![](fig_extrapolation_modalplate_gamma_340.0-kappa_0.0-damping_nodamping-ic_ftm_random.png) |
| AW, FTM, IR mix | ![](fig_extrapolation_wave2d_ftm-ic_impulse_random.png) |

### 3.6 Observations

Quantities from the tables above; ranges are over the datasets or variants named.

1. **Original, joint, compared with the paper (the 4 SM datasets of the paper):** FGRU validation MSE 0.0007–0.0065 against 0.0007–0.0072 in the paper; FRNN 0.0031–0.0093 against 0.0011–0.0028 (about 3x); REF 0.0023–0.0034 against 0.0016–0.0023 (1.2–1.5x). FGRU has a rate of diverging runs of 0 on all 4 datasets, as in the paper; FRNN 0.35–0.96 against 0.32–0.83; REF 0.68–1.00 against 0.68–1.00.
2. **Spectrum, validation MSE:** with the full spectrum, the validation MSE of FGRU is 7–12 times less on the six datasets with plucks (FD solver and modal solver, joint clipping), 40–100 times less on the AW dataset and 36–130 times less on the SM, modal, IR mix dataset. For FRNN, it is 5–12 times less on the datasets with plucks, except at γ=100, κ=0.1 (about 2 times), about 400 times less on the AW dataset and 210–290 times less on the SM, modal, IR mix dataset. With separate clipping, the REF values are identical for the two spectra.
3. **Original spectrum on the AW dataset and the SM, modal, IR mix dataset:** validation MSE of FGRU and FRNN 0.17–0.18 (AW) and 0.16–0.18 (SM, modal, IR mix), against 0.0039–0.0040 (AW) and 0.0051–0.0052 (SM, modal, IR mix) for REF.
4. **Clipping:** with the original spectrum, separate clipping gives a 1.6–2.1 times smaller FGRU validation MSE than joint clipping on the six datasets with plucks. With the full spectrum and joint clipping, the REF validation MSE is 0.0065 on the AW dataset and 0.009 on the SM, modal, IR mix dataset, against 0.0039 and 0.0051 with the original spectrum.
5. **Spectrum, divergence:** with the full spectrum, the rate of diverging runs of FRNN is 0 on SM γ=1, κ=0.1, on the AW dataset and on the SM, modal, IR mix dataset (both clipping modes); with the original spectrum, it is 0.79 on the AW dataset and 0.98–0.99 on the SM, modal, IR mix dataset. On the FD solver γ=340 and SM, modal, plucks, it is 0.76–1.00 for all four variants. REF has a rate of 0 on the AW dataset and on the SM, modal, IR mix dataset for all four variants.
6. **MSE at step 1999:** on all six datasets with plucks, the FGRU MSE at step 1999 is 0.42–1.4 (medians over the seeds), against a zero prediction of 0.42–1.1 for the same datasets. The full-spectrum FRNN has a median MSE at step 1999 of 0.11–0.12 on the AW dataset (zero prediction 0.92) and of 0.53 (separate clipping) and 0.94 (joint clipping) on the SM, modal, IR mix dataset (zero prediction 1.0); these are the only (dataset, model, variant) of tasks 1–192 with a median MSE at step 1999 less than the zero prediction. Section 7 gives the results of tasks 193–216, whose absolute MSE is in other normalised units.
7. **Time after the training horizon:** on the two SM γ=340 pluck datasets, the median MSE of all models and variants is 0.0015–0.068 at step 39, 0.55–1.0 at step 60 and 1.1 or more at step 100, against a zero prediction of approximately 1.0. On the AW dataset and the SM, modal, IR mix dataset, the median MSE of REF and of the full-spectrum FGRU and FRNN increases by a factor of 2–6 between steps 39 and 60 (AW: 2.1–4.1; SM, modal, IR mix: 3.3–6.2). The full-spectrum FRNN has a median MSE of 0.00047 at step 39 and 0.0023–0.0024 at step 100 on the AW dataset, and of 0.0012–0.0015 at step 39 and 0.024–0.027 at step 100 on the SM, modal, IR mix dataset.
8. **Spectrum, MSE at step 39:** with the full spectrum, the median FGRU MSE at step 39 is 8.3–17 times less (joint clipping) and 5.7–8.5 times less (separate clipping) on the six datasets with plucks, and 27–88 times less on the AW dataset and the SM, modal, IR mix dataset.
9. **Full spectrum against REF:** with the full spectrum, FGRU and FRNN have a lower validation MSE than REF with the same clipping mode on all eight datasets.
10. **Clipping with the full spectrum:** the ratio of the FGRU validation MSE with joint clipping to that with separate clipping is 0.71–1.3 on the four datasets of the paper, 1.5–1.7 on the two datasets with plucks and γ=340, and 2.6–3.9 on the AW dataset and the SM, modal, IR mix dataset.
11. **SM γ=1, κ=0.1:** the full-spectrum FRNN does not diverge, but its median MSE becomes larger than the zero prediction between steps 202 and 301 (the first step at which the median over the ICs is larger, for the 3 seeds and both clipping modes).

## 4. Analysis of the 340 m/s datasets

The SM γ=340, κ=0 datasets (FD solver and modal solver) and the AW dataset have the same wave speed (340 m/s), grid (40 x 38 on [0, 1] x [0, 0.95] m), sample rate (48 kHz) and training horizon (40 steps).
`spectra.py` and `plucks.py` give the numbers and figures of this section.

### 4.1 Solvers

| | SM γ=340, κ=0, FD solver | SM γ=340, κ=0, modal solver | AW, FTM solver |
|---|---|---|---|
| PDE | u_tt = c² ∇²u | u_tt = c² ∇²u | acoustic wave equation in (p, vx, vy) |
| Boundary condition | u = 0 | u = 0 | rigid walls, ∂p/∂n = 0 |
| Spatial modes | sine | sine, all that the grid resolves (indices up to 38 x 36) | cosine, indices 1–25 per dimension |
| Spatial operator | 5-point finite-difference Laplacian | exact per mode | exact per mode |
| Time integration | `solve_ivp`, DOP853, rtol 1e-12 | exact per mode | exact per mode |
| Damping | none | none | 1/s |
| Channels | u, ∂u/∂t | u, ∂u/∂t | p, vx, vy |

The finite-difference Laplacian gives the angular frequency ω_FD = 2c √( sin²(kx hx / 2) / hx² + sin²(ky hy / 2) / hy² ) instead of ω = c|k|; the relative frequency error is approximately (kh)²/24 for small kh and depends on the direction of k. On this grid, the error is more than 1% for wavelengths shorter than approximately 13 grid points, and it is larger along the axes than along the diagonal.

### 4.2 Representation of the temporal spectra

1. **Average the power over all grid points and all ICs.**
   For a linear modal system, the spectrum at one point is the sum of the mode lines, weighted by the mode shapes at that point.
   The modes are orthogonal, so the power averaged over the whole grid is the energy of each mode at its frequency, independent of the observation point.
   An average of magnitudes, or of a small number of points, does not have this property.
   Equivalently, the fields can be projected on the solver's modes (orthonormal DST-I of the interior points for the FD solver and the modal solver, DCT-I for the FTM), and the power spectra of the mode coefficients summed.
   `spectra.py` calculates both: they agree to a relative difference of 3e-16 to 5e-16 for all four extrapolation datasets.
2. **Compare the SM displacement u with the AW pressure p.**
   The FTM starts with an initial pressure and zero particle velocity, so ∂p/∂t = −ρc² ∇·v = 0 at t = 0.
   The pressure obeys the same scalar wave equation as u, so an FTM state "p = f, at rest" is the same initial-value problem as a pluck "u = f, at rest".
   The velocity v = ∂u/∂t has the spectrum of u multiplied by ω² (+6 dB per octave); the figures show it as a dotted line.
3. **Use the 2000-step trajectories.**
   A 40-step window gives a frequency resolution of 1.2 kHz, which is too coarse.
   Both systems are approximately lossless, so the energy per mode is constant in time, and a 2000-step window shows the same distribution with a resolution of 24 Hz.
   The raw spectrum is a set of mode lines, so the figures show the power in 200 Hz bands (dB, for the band limits and the floor) and the cumulative power (linear).
4. **Show the cumulative power as the loss weights it.**
   The models predict each channel normalised by its scale, and the loss is an MSE of the normalised values, so the cumulative fraction of the channel power shows which frequencies the loss weights.
   The top axis gives the phase advance per time step, 2πf / fs, which the one-step operator of the model must apply.
5. **Separate the modes from the dispersion with a wavenumber–frequency map.**
   A temporal spectrum mixes two properties: which modes the ICs excite, and the frequency of each mode (the dispersion relation of the solver).
   A transform into the solver's own spatial modes and an FFT in time separate them.

![Temporal spectra](fig_temporal_spectra.png)

![Wavenumber-frequency energy](fig_wavenumber_frequency.png)

### 4.3 Spectral results

Frequency below which a fraction of the channel power lies (extrapolation datasets):

| Dataset | Channel | 50% | 90% | 99% |
|---|---|---|---|---|
| SM γ=340, κ=0, FD, plucks | u | 1.51 kHz | 2.71 kHz | 3.79 kHz |
| | v | 2.30 kHz | 3.48 kHz | 4.44 kHz |
| SM γ=340, κ=0, modal, plucks | u | 1.54 kHz | 2.88 kHz | 4.34 kHz |
| | v | 2.47 kHz | 4.03 kHz | 5.78 kHz |
| AW, FTM, impulses | p | 3.67 kHz | 5.06 kHz | 5.93 kHz |
| | vx | 3.62 kHz | 5.04 kHz | 5.93 kHz |
| AW, FTM, random fields | p | 3.62 kHz | 4.97 kHz | 5.81 kHz |
| | vx | 3.58 kHz | 4.94 kHz | 5.81 kHz |

- In the AW data, the impulses and the random fields have the same spectrum. The AW data have more power at high frequencies than the plucks (90% of the power below 5.0 kHz, against 2.7–2.9 kHz).
- The AW energy follows f = c|k| / 2π up to |k| ≈ 36π (its highest mode, 6.17 kHz).
- Stationarity: the 50% / 90% quantiles of the displacement or pressure power in steps 0–499 and 1500–1999 are equal (SM, FD, plucks 1.54 / 2.69 kHz; SM, modal, plucks 1.54 / 2.88 kHz; AW impulses 3.65 / 5.09 kHz; AW random fields 3.65 / 4.99 kHz).

- The SM, FD, plucks energy follows the finite-difference dispersion relation; its spectrum ends at approximately 6 kHz. 65% of its displacement energy (92% of its velocity energy) is in modes with a frequency error of more than 1%, and 13% (37%) in modes with an error of more than 5%. The accumulated phase lag relative to c|k| is more than π for 0.8% (4.1%) of the energy after 39 steps and for 64% (92%) after 2000 steps.
- The SM, modal, plucks energy follows f = c|k| / 2π up to |k| ≈ 54π (9.1 kHz). In modes with an index above 25, it has 0.5% of the displacement energy and 3.6% of the velocity energy; above |k| = 36π, 0.05% and 0.6%.
- The training sets of SM, FD, plucks and SM, modal, plucks have the same initial states (relative RMS difference of u: 3e-16); the relative RMS difference of u is 0.17 at step 10, 0.30 at step 20 and 0.48 at step 39.
- Power at step 1999 relative to step 0 (steps 1500–1999 against 0–499): 1.001 for the two SM γ=340 pluck datasets, 0.939 for the AW dataset.

### 4.4 The same plucks in four solvers

`plucks.py` solves the first 10 plucks of the SM γ=340, κ=0, FD, plucks extrapolation dataset (same centres and widths, regenerated from numpy seed 5) with four solvers:

- **FD solver:** the dataset.
- **Modal solver:** the same PDE, boundary conditions, grid and plucks, solved exactly in the sine modes that the grid resolves (m ≤ 38, n ≤ 36). The initial coefficients are the sine transform of the continuous pluck (the same method as `solver=modalplate`, which projects the pluck on the grid).
- **FTM, indices 1–25:** `WaveSolver2D`, with an initial pressure equal to the pluck, at rest. The modal input is the integral of the pluck times the eigenfunction `Ka3`; `create_impulse` uses `Ka3` at one point, which is the same integral for a delta.
- **FTM, indices 0–25:** the same, with the modes that have one index 0 added (not the static (0, 0) mode). The norm of cos(0) over a side is two times the norm of the other modes, so the scaling factor of these modes is multiplied by 2.

![Plucks in four solvers](fig_plucks.png)

- With indices 1–25, the FTM modes cannot represent 40% (in norm) of a pluck (its mean and its profiles that are constant in x or y); with indices 0–25, 8% (its mean).
- Initial fields (median relative error over 10 ICs, against the part of the pluck that the modes can represent): modal solver 0.023 (against the pluck on the grid); FTM indices 1–25 0.075; FTM indices 0–25 0.072.
- Temporal spectra of the plucks (50 / 90 / 99% of the power, same 10 ICs): FD solver 1.61 / 2.83 / 3.82 kHz; modal solver 1.63 / 3.05 / 4.37 kHz; FTM indices 1–25 1.75 / 3.12 / 4.27 kHz; FTM indices 0–25 1.66 / 3.02 / 4.20 kHz.
- Correlation of the fields (median over 10 ICs; FTM pairs at least 5 grid points from the walls):

| Pair | Step 10 | 20 | 39 | 60 | 100 | 200 | 1999 |
|---|---|---|---|---|---|---|---|
| SM, FD vs SM, modal | 0.97 | 0.92 | 0.78 | 0.64 | 0.50 | 0.25 | 0.08 |
| SM, modal vs AW, FTM, indices 0–25 | 1.00 | 1.00 | 1.00 | 0.57 | −0.82 | 0.32 | 0.08 |
| SM, FD vs AW, FTM, indices 0–25 | 0.97 | 0.93 | 0.78 | 0.52 | −0.41 | 0.03 | 0.19 |
| SM, FD vs AW, FTM, indices 1–25 | 0.91 | 0.87 | 0.73 | 0.51 | −0.28 | 0.10 | 0.18 |

The FD-modal correlation at step 39 (0.78) is less than in the SM, modal, plucks dataset (0.89, median over the 30 extrapolation ICs), because `plucks.py` projects the continuous pluck (2.3% different from the pluck on the grid) and `solver=modalplate` starts from the pluck on the grid.

### 4.5 Initial condition types in the AW dataset

**Order and split.** In the training/validation file (1024 trajectories), trajectories 0–511 start from an impulse and 512–1023 from a random field. The validation set is the last 103 trajectories, so:

- training: all 512 impulses and 409 of the 512 random fields (79.9%);
- validation: 103 random fields (20.1% of the random fields), no impulses.

The original code of Parker et al. (DAFX22_FNO, `train_2d_wave.py`) generates the trajectories in the same order and takes the same last 10% for validation, so the split is the same as in the original. The validation MSE tables of this report for the AW dataset are therefore measured on random fields only. The extrapolation set has 15 impulses (ICs 0–14) and 15 random fields (ICs 15–29).

**Amplitude.** The mean target power (the zero-prediction MSE) is 1.68 for the impulse ICs and 0.335 for the random-field ICs, a ratio of 5.0 (the RMS ratio of the two types is approximately 0.45). In the training split, the impulses give approximately 86% of the sum of squares from which the normalisation scale is computed, from 56% of the trajectories.

**MSE by IC type.** Mean pressure MSE over steps 1900–1999 of the full-spectrum, joint-clipping runs, impulses / random fields:

| Seed | FRNN, raw | FRNN, divided by the target power | FGRU, raw | FGRU, divided by the target power | REF, raw | REF, divided by the target power |
|---|---|---|---|---|---|---|
| 0 | 0.199 / 0.0373 | 0.124 / 0.116 | 2.41 / 3.38 | 1.50 / 10.6 | 6.91 / 3.08 | 4.28 / 9.72 |
| 1 | 0.131 / 0.0228 | 0.0815 / 0.0701 | 6.59 / 5.49 | 4.09 / 17.2 | 6.04 / 3.96 | 3.78 / 11.9 |
| 2 | 0.973 / 0.116 | 0.602 / 0.361 | 3.57 / 2.09 | 2.21 / 6.49 | 4.57 / 1.39 | 2.84 / 4.36 |

![MSE by initial condition type](fig_ic_types_wave2d.png)

- For FRNN, the impulse ICs have a 5–8 times larger raw MSE than the random-field ICs in each seed; divided by the target power, the ratio is 1.07 (seed 0), 1.16 (seed 1) and 1.67 (seed 2). The upper group of FRNN curves in the example figure of section 3.5 (MSE approximately 1 at step 2000) is the 15 impulse ICs of seed 2.
- For FGRU and REF, divided by the target power, the random-field ICs have a larger MSE than the impulse ICs in all three seeds.
- `ic_types.py` prints the same comparison for the other three variants: with the full spectrum and separate clipping, the FRNN values are similar (raw 0.195 / 0.0359, 0.140 / 0.0243, 0.863 / 0.113); with the original spectrum, all FRNN runs are infinite at steps 1900–1999.

## 5. SM γ=340, κ=0, modal, plucks (tasks 145–168)

**Question:** with the same plucks, boundary conditions, grid and training set-up as SM γ=340, κ=0, FD, plucks, does the absence of numerical dispersion change the results?

**Change:** `solver=modalplate` in place of the finite-difference solver; everything else as tasks 97–120.

**Results** (from the tables of section 3; SM, FD, plucks → SM, modal, plucks):

| Quantity | FGRU | FRNN | REF |
|---|---|---|---|
| Validation MSE (mean over seeds), original, joint | 0.0278 → 0.0235 | 0.0053 → 0.0061 | 0.0069 → 0.0051 |
| Validation MSE (mean over seeds), full, separate | 0.0016 → 0.0017 | 0.0006 → 0.0008 | 0.0074 → 0.0057 |
| Rate of diverging runs, range over the 4 variants | 0 → 0 | 0.97–1.00 → 0.76–1.00 | 0–0.33 → 0.28–0.58 |
| Median MSE at step 1999, range over the 4 variants | 1.2–1.4 → 1.1–1.3 | ∞ → ∞ | 1.1–1.6 → 1.1–∞ |
| Zero prediction at step 1999 | 1.1 → 1.0 | | |

For comparison, on the AW dataset the full-spectrum FRNN has a rate of diverging runs of 0 and an MSE at step 1999 of 0.11–0.12 (both clipping modes).

## 6. SM γ=340, κ=0, modal, IR mix (tasks 169–192)

**Question:** with the initial conditions and the band limit of the AW dataset, but the boundary conditions, channels and (no) damping of SM, modal, plucks, are the results similar to the AW dataset or to the SM γ=340 pluck datasets?

**Change:** `solver=modalplate`, γ=340, κ=0, no damping, with `train.ic=ftm_impulse_random` in place of plucks; everything else as tasks 145–168.
Its initial conditions use the random draws of the AW dataset (same data seed): the impulses are at the same positions, with amplitudes 8 sin(mπxe) sin(nπye) in place of the AW dataset's 8 cos(mπxe) cos(nπye); the random fields have the same mode amplitudes as the FTM, in sine modes.
Modes 1–25 per dimension have the same frequencies in both datasets, and the data stays in these modes (a linear system does not couple modes).

**Properties of the dataset** (from the generation, before training):

- Temporal spectrum of the random half: 50 / 90 / 99% of the power below 3.62 / 4.97 / 5.81 kHz, equal to the AW pressure; impulse half: 3.50 / 4.92 / 5.81 kHz, against 3.67 / 5.06 / 5.93 kHz for the AW dataset.
- RMS of the random fields over the RMS of the impulses: 0.43 (AW: 0.45).
- Energy constant over 2000 steps to a relative change of 2.6e-8.
- Impulses: correlation with the AW pressure at least 8 grid points from the walls of 0.84–0.93 up to step 39 and −0.42 at step 100.

**Differences from the other datasets:**

| Compared with | Differences |
|---|---|
| AW, FTM, IR mix | boundary conditions, channels, damping |
| SM γ=340, κ=0, modal, plucks | initial conditions, band limit |
| SM γ=340, κ=0, FD, plucks | initial conditions, band limit, numerical dispersion |

As for the AW dataset, the validation set is the last 103 trajectories, so it contains only random fields.

**Results** (from the tables of section 3; SM, modal, plucks → SM, modal, IR mix, and the AW dataset for comparison):

| Quantity | Model | SM, modal, plucks | SM, modal, IR mix | AW, FTM, IR mix |
|---|---|---|---|---|
| Validation MSE (mean over seeds), original, joint | FGRU | 0.024 | 0.184 | 0.184 |
| | FRNN | 0.0061 | 0.171 | 0.176 |
| | REF | 0.005 | 0.0051 | 0.0039 |
| Validation MSE (mean over seeds), full, separate | FGRU | 0.0017 | 0.0013 | 0.0018 |
| | FRNN | 0.0008 | 0.0008 | 0.00042 |
| | REF | 0.006 | 0.0052 | 0.0040 |
| Rate of diverging runs, full spectrum (both clipping modes) | FGRU | 0 | 0 | 0 |
| | FRNN | 0.82–1.00 | 0 | 0 |
| | REF | 0.33–0.58 | 0 | 0 |
| Rate of diverging runs, original spectrum (both clipping modes) | FRNN | 0.76–1.00 | 0.98–0.99 | 0.79 |
| Median MSE at step 39, full spectrum | FRNN | 0.002–0.0023 | 0.0012–0.0015 | 0.00047 |
| Median MSE at step 60, full spectrum | FRNN | 0.61–0.66 | 0.0077–0.0095 | 0.0010 |
| Median MSE at step 100, full spectrum | FRNN | 6.7–9.8 | 0.024–0.027 | 0.0023–0.0024 |
| Median MSE at step 1000, full spectrum | FRNN | 3.4e+38 | 0.24–0.32 | 0.043–0.045 |
| Median MSE at step 1999, full spectrum | FRNN | ∞ | 0.53–0.94 | 0.11–0.12 |
| | FGRU | 1.3 | 1.4–1.8 | 1.6–2.6 |
| | REF | 1.3–∞ | 1.7–1.9 | 2.5–2.6 |
| Zero prediction at step 1999 | | 1.0 | 1.0 | 0.92 |

The ranges are over the two clipping modes; the values at steps 39–1999 are medians over the seeds. The values at step 60 are from `long_term_mse.feather` (the tables of section 3 do not include step 60).

**Observations:**

1. **Original spectrum:** on the SM, modal, IR mix dataset and on the AW dataset, the validation MSE of FGRU and FRNN is 0.16–0.18; on SM, modal, plucks, 0.0055–0.024 (section 3.1).
2. **Divergence:** with the full spectrum, no run of the SM, modal, IR mix dataset diverges (all models, both clipping modes), as on the AW dataset; on SM, modal, plucks, the rate of FRNN is 0.82–1.00.
3. **After the training horizon:** on the SM, modal, IR mix dataset, the median MSE of the full-spectrum models and of REF increases by a factor of 3.3–6.2 between steps 39 and 60 (AW: 2.1–4.1). On SM, modal, plucks, the full-spectrum FRNN increases from 0.002–0.0023 at step 39 to 0.61–0.66 at step 60 (a factor of approximately 300).
4. **Long-term MSE of the full-spectrum FRNN:** at step 1999, 0.53–0.94 on the SM, modal, IR mix dataset against 0.11–0.12 on the AW dataset (4–9 times larger), with zero predictions of 1.0 and 0.92. At step 1000, 0.24–0.32 against 0.043–0.045. The validation MSE of the full-spectrum FRNN is 0.0006–0.0008 on the SM, modal, IR mix dataset and 0.00042 on the AW dataset.
5. **Large finite values:** in the full-spectrum, joint-clipping FRNN run of seed 0, some impulse ICs reach an MSE of the order of 1e25 at steps 1900–1999 without becoming infinite, so they do not count as diverging (section 1, metrics).

**MSE by IC type.** Extrapolation ICs 0–14 are impulses and 15–29 random fields, as in the AW dataset (section 4.5). The mean target power is 1.85 for the impulse ICs and 0.34 for the random-field ICs (AW: 1.68 and 0.335). Mean displacement MSE over steps 1900–1999 of the full-spectrum, joint-clipping runs, impulses / random fields (`ic_types.py`):

| Seed | FRNN, raw | FRNN, divided by the target power | FGRU, raw | FGRU, divided by the target power | REF, raw | REF, divided by the target power |
|---|---|---|---|---|---|---|
| 0 | 6.71e+25 / 0.065 | 3.56e+25 / 0.193 | 6.44 / 2.63 | 3.50 / 7.94 | 2.77 / 0.837 | 1.51 / 2.51 |
| 1 | 2.48 / 1.02 | 1.35 / 3.03 | 2.54 / 0.859 | 1.37 / 2.55 | 3.54 / 1.94 | 1.93 / 5.76 |
| 2 | 2.78 / 0.122 | 1.50 / 0.361 | 2.29 / 0.814 | 1.24 / 2.41 | 3.53 / 0.466 | 1.92 / 1.37 |

![MSE by initial condition type, SM, modal, IR mix](fig_ic_types_modal_ftm.png)

- For the full-spectrum FRNN, divided by the target power, the impulse ICs have an MSE of 1.35–1.50 (seeds 1 and 2) and 3.56e+25 (seed 0); on the AW dataset, 0.0815–0.602. The random-field ICs have 0.193, 3.03 and 0.361 (AW: 0.0701–0.361).
- With separate clipping, the full-spectrum FRNN values divided by the target power are 0.629 / 0.321, 1.09 / 1.44 and 0.651 / 0.316 (impulses / random fields, seeds 0–2).
- Divided by the target power, the random-field ICs have a larger MSE than the impulse ICs for FGRU in all three seeds and for REF in seeds 0 and 1 (seed 2: 1.92 / 1.37); on the AW dataset, for FGRU and REF in all three seeds.

**Outcome for the conditional statements** (written before the results):

- *If the results of the SM, modal, IR mix dataset are similar to the AW dataset, the remaining candidates for the difference between the AW dataset and the SM γ=340 pluck datasets are the initial conditions and the band limit, which this dataset changes together.* In the rate of diverging runs, the validation MSE and the increase of the MSE between steps 39 and 60, the SM, modal, IR mix dataset is similar to the AW dataset (observations 1–3). For these quantities, the remaining candidates are the initial conditions and the band limit; a plucks dataset truncated to 25 modes per dimension would separate them.
- *If they are similar to the SM γ=340 pluck datasets, the remaining candidates are the boundary conditions, the channels and the damping.* In the long-term MSE of the full-spectrum FRNN, the SM, modal, IR mix dataset differs from both: 0.53–0.94 at step 1999, against 0.11–0.12 (AW) and ∞ (SM γ=340 pluck datasets). The SM, modal, IR mix dataset and the AW dataset differ in the boundary conditions, the channels and the damping, so these are the candidates for this difference. FTM plucks (modes 0–25) or an FTM with the channels (p, ∂p/∂t) would separate them.

## 7. SM γ=340, κ=0, modal, impulses and random fields (tasks 193–216)

**Question:** which half of the IR mix lets the full-spectrum models extrapolate on SM γ=340, κ=0, modal?
On SM, modal, IR mix, no full-spectrum run diverges; on SM, modal, plucks, the full-spectrum FRNN fails at about step 60 and then diverges (sections 5 and 6).

**Change:** the training set of SM, modal, IR mix is replaced by impulses only (`train.ic=ftm_impulse`, tasks 193–204) or random fields only (`train.ic=ftm_random`, tasks 205–216).
Full spectrum only, both clipping modes, seeds 0–2; everything else as tasks 169–192.
All these runs use the extrapolation set of SM, modal, IR mix (`data.extrapolation.path`): the same 30 ICs (15 impulses, then 15 random fields), so the results compare directly with section 6, and each model is also evaluated on the IC type that it did not see in training.

**Properties of the training sets** (from the generation, before training):

- The first 512 trajectories of the impulses-only set are the 512 impulses of the IR mix, bit for bit; the last 512 are new draws. The random fields of the random-fields-only set are new draws of the same distribution as the random half of the IR mix.
- Temporal spectrum of u (40-step Hann window): 50 / 90 / 99% of the power below 3.55 / 5.26 / 6.46 kHz for the impulses and 3.53 / 5.26 / 6.46 kHz for the random fields, the same as in the matching half of the IR mix.
- RMS of u: 34.74 (impulses; IR mix 34.84) and 15.30 (random fields; IR mix 15.31).

**Conditional statements** (written before the results). The criterion is the full-spectrum FRNN: its median relative MSE at step 60 (MSE divided by the MSE of a zero prediction of the same IC and step) and its rate of diverging runs. For reference, at step 60: SM, modal, plucks 0.57–0.64 (rate of diverging runs 0.82–1.00); SM, modal, IR mix 0.006–0.010 (rate 0).

- *If the runs trained on impulses only have a relative MSE at step 60 of the order of 0.6 and diverging runs, impulses alone are not enough, and the random fields are necessary for the result of the IR mix.*
- *If the runs trained on impulses only stay of the order of 0.01 at step 60 with no diverging runs, impulses alone are enough.*
- *If the runs trained on random fields only stay of the order of the IR-mix values with no diverging runs, random fields alone are enough.*
- *If both single-type training sets are enough, the difference from the plucks comes from a property of both IC types that the plucks do not have (for example, the band limit or the positions anywhere in the domain). If neither is enough, the mix of the two types is necessary.*
- *A result between these values (for example, 0.05–0.3 at step 60, or a rate of diverging runs between 0 and the plucks' rate) does not decide the question.*

**Results.** Relative MSE of the displacement (MSE divided by the MSE of a zero prediction of the same IC and step; per run the median over the 15 ICs of a type, then median [min, max] over the 3 seeds), full spectrum, joint / separate clipping (`ic_split.py`; all models and steps 10–1999 in its output):

| Training set | Model | Extrapolation ICs | Step 39 | Step 60 | Step 100 | Step 1999 |
|---|---|---|---|---|---|---|
| Plucks | FRNN | plucks | 0.0027 / 0.0021 | 0.64 [0.57, 1.1] / 0.57 [0.53, 1.3] | 8 / 7.8 | ∞ / ∞ |
| IR mix | FRNN | impulses | 0.0011 / 0.0011 | 0.0082 [0.0052, 0.012] / 0.010 [0.0050, 0.010] | 0.025 / 0.029 | 1.4 / 0.57 |
| IR mix | FRNN | random fields | 0.0020 / 0.0027 | 0.0059 [0.0045, 0.0073] / 0.0067 [0.0062, 0.0082] | 0.0094 / 0.011 | 0.35 / 0.37 |
| Impulses | FRNN | impulses | 0.0018 / 0.0020 | 0.051 [0.049, 0.092] / 0.052 [0.051, 0.091] | 0.39 / 0.38 | 1.0 / 1.0 |
| Impulses | FRNN | random fields | 0.64 / 0.65 | 0.78 [0.72, 0.83] / 0.81 [0.73, 0.83] | 0.89 / 0.92 | 1.0 / 1.0 |
| Random fields | FRNN | impulses | 0.47 / 0.46 | 0.64 [0.46, 0.76] / 0.65 [0.47, 0.72] | 0.67 / 0.69 | 1.0 / 1.0 |
| Random fields | FRNN | random fields | 0.00095 / 0.0011 | 0.0017 [0.0016, 0.0037] / 0.0020 [0.0019, 0.0039] | 0.0026 / 0.0027 | 0.11 [0.077, 0.55] / 0.12 [0.083, 0.43] |
| Impulses | FGRU | impulses | 0.011 / 0.0032 | 0.20 / 0.063 | 0.91 / 0.31 | 1.5 / 3.7 |
| Impulses | REF | impulses | 0.014 / 0.014 | 0.23 / 0.24 | 0.74 / 0.76 | 1.1 / 1.0 |
| Random fields | FGRU | random fields | 0.0038 / 0.0019 | 0.012 / 0.0052 | 0.025 / 0.020 | 2.8 / 2.4 |
| Random fields | REF | random fields | 0.0060 / 0.0055 | 0.0089 / 0.0083 | 0.013 / 0.013 | 0.23 / 0.21 |

For comparison, the full-spectrum FRNN on the AW dataset (same computation, in the output of `ic_split.py`): 0.0013 at step 60 and 0.12–0.13 at step 1999 on the random-field ICs; 0.0017–0.0018 and 0.13 on the impulse ICs.

| Training set | Figure |
|---|---|
| Impulses | ![MSE by initial condition type, SM, modal, impulses](fig_ic_types_modal_ftm_impulse.png) |
| Random fields | ![MSE by initial condition type, SM, modal, random fields](fig_ic_types_modal_ftm_random.png) |

1. **Divergence:** no run diverges, for all models and both clipping modes, on both training sets (section 3.2).
2. **Own IC type, random fields:** the full-spectrum FRNN trained on random fields only has a relative MSE on the random-field ICs of 0.0016–0.0039 at step 60 and 0.077–0.55 at step 1999 (range over seeds and clipping modes), against 0.0045–0.0082 and 0.21–3.1 for the IR-mix runs on the same ICs. The medians are lower at every step of the table (step 1999: 0.11 / 0.12 against 0.35 / 0.37).
3. **Own IC type, impulses:** the full-spectrum FRNN trained on impulses only has a relative MSE on the impulse ICs of 0.049–0.092 at step 60, against 0.0050–0.012 for the IR-mix runs, and 1.0–2.4 from step 1000.
4. **Output amplitude** (FRNN, joint clipping, seed 0; IC 0, an impulse, and IC 15, a random field; RMS of the predicted displacement divided by the RMS of the target, at steps 39 / 100 / 500 / 1999): trained on impulses only, 1.0 / 0.68 / 0.13 / 0.050 on the impulse and 0.38 / 0.22 / 0.13 / 0.17 on the random field; trained on random fields only, 1.0 / 1.0 / 1.0 / 1.0 on the random field and 0.63 / 0.52 / 0.42 / 0.41 on the impulse; trained on the IR mix, 1.0 / 0.95 / 0.94 / 1.1 and 1.0 / 1.0 / 0.95 / 0.93. The flat MSE at the target power after about step 100 in the figure of the impulses-only runs agrees with an output that decays to almost zero, not with a divergence. This check uses one run and two ICs.
5. **Other IC type:** on the IC type that they did not see in training, all models have a median relative MSE of 0.46–0.82 at step 39 (step 10: 0.011–0.62), except FGRU trained on impulses with separate clipping (0.18 [0.15, 0.31] at step 39).
6. **Absolute MSE:** the zero prediction in the tables of section 3 is 1.0 for the IR mix, 0.6 for impulses only and 3.5 for random fields only, on the same 30 ICs. Each run normalises the data with the statistics of its own training set, and the random fields have about half the RMS of the impulses (section 7, properties). The absolute MSE of these runs therefore does not compare across training sets; the relative MSE does.
7. **FGRU and REF** (relative MSE on the IC type of the training set, medians over the seeds, joint / separate clipping; [min, max] over the seeds of both clipping modes):
   - REF trained on random fields only: 0.0089 / 0.0083 at step 60, 0.10 / 0.090 at step 1000 and 0.23 / 0.21 at step 1999 [0.19, 0.28]. With the IR mix, REF has 1.5–2.1 at step 1999 on the random-field ICs; on the AW dataset, 3.1–5.1. Of the full-spectrum REF runs of section 7, the AW dataset and SM, modal, IR mix, only the random-fields-only runs have a relative MSE at step 1999 less than 1.
   - FGRU trained on random fields only: 0.012 / 0.0052 at step 60 and 0.025 / 0.020 at step 100, then 2.8 / 1.0 at step 1000 and 2.8 / 2.4 at step 1999 [0.44, 3.8]. With the IR mix, FGRU has 2.0–2.5 at step 1999 on the random-field ICs; on the AW dataset, 2.9–8.8.
   - Trained on impulses only: FGRU 0.20 / 0.063 and REF 0.23 / 0.24 at step 60; at step 1999, FGRU 1.5 / 3.7 and REF 1.1 / 1.0.
   - On the IC type that they did not see in training, see observation 5. REF trained on random fields only has 0.48–0.59 on the impulse ICs at all steps of the table, from step 10.

**Outcome for the conditional statements:**

- *Impulses fail like the plucks:* does not apply. The relative MSE at step 60 is 0.049–0.092, not of the order of 0.6, and no run diverges.
- *Impulses alone are enough:* does not apply. The relative MSE at step 60 is 5–6 times that of the IR-mix runs on the same ICs, and 1.0 from step 1000 (observation 3).
- For the impulses, the result is in the range that the statements define as not decisive (0.05–0.3 at step 60). The impulses-only runs neither diverge, as the pluck runs do, nor keep the amplitude, as the IR-mix runs do: their output decays (observation 4).
- *Random fields alone are enough:* applies to the random-field ICs. The relative MSE at step 60 is 0.0016–0.0039 and no run diverges. On the impulse ICs, the same runs have 0.46–0.76 at step 60 (observation 5).
- *Both, or neither:* not decided, because the impulses-only result is not decisive.

**Caveats:**

- The impulses-only training set has twice the impulses of the IR mix (1024 against 512); its first 512 are the impulses of the IR mix. The random-fields-only set has 1024 new random draws.
- The validation set (last 103 trajectories) has one IC type only, so the validation MSE of section 3.1 does not compare with the IR mix.
- Normalisation per training set (observation 6).
- The output amplitude (observation 4) is from one run and two ICs.

**Evaluation on plucks.** The full-spectrum runs of every SM, modal training set, evaluated on the 30 plucks of the extrapolation set of SM, modal, plucks (`pluck_extrapolation.py`), with the normalisation of the run's own training set:

- **As generated:** with the normalisation of an FTM training set, the plucks have a displacement RMS of 0.001–0.003, against about 1 for the training data. All models trained on FTM ICs then have a median relative MSE of 29–1.5e3 at step 10 and larger later. This tests an amplitude about 500 times smaller than the training data, not the shape of the plucks, because the networks are not scale-equivariant.
- **Matched:** the raw plucks multiplied by one factor per run (358 for random fields only, 653 for the IR mix, 861 for impulses only; 0.996 for plucks), so that their normalised displacement RMS in steps 0–39 is equal to the displacement std of the training set. The factor is the same for both channels, so the data is still a solution of the linear PDE; the normalised velocity RMS is then 0.52.

Relative MSE on plucks, matched amplitude, full spectrum, median over the seeds, joint / separate clipping; the last column is the fraction of the (run, IC) pairs with an infinite MSE at step 1999, joint / separate:

| Training set | Model | Step 10 | Step 39 | Step 60 | Step 100 | Step 1000 | Step 1999 | Infinite at step 1999 |
|---|---|---|---|---|---|---|---|---|
| Plucks | FRNN | 0.00045 / 0.00046 | 0.0027 / 0.0021 | 0.64 / 0.57 | 8.0 / 7.8 | 3.3e+38 / 5.0e+38 | ∞ / ∞ | 0.82 / 0.81 |
| IR mix | FRNN | 0.031 / 0.029 | 0.049 / 0.067 | 0.10 / 0.12 | 0.15 / 0.14 | 0.98 / 1.1 | 2.9 / 1.5 | 0 / 0 |
| Impulses | FRNN | 0.10 / 0.087 | 0.21 / 0.20 | 0.50 / 0.50 | 0.91 / 0.91 | 1.0 / 1.0 | 1.0 / 1.0 | 0.01 / 0.01 |
| Random fields | FRNN | 0.028 / 0.033 | 0.086 / 0.084 | 0.14 / 0.13 | 0.18 / 0.17 | 1.0 / 1.1 | 1.7 / 2.1 | 0 / 0 |
| Plucks | REF | 0.0030 / 0.0034 | 0.027 / 0.026 | 0.90 / 0.89 | 2.8 / 1.0 | 4.3e+38 / 1.0 | ∞ / 1.0 | 0.58 / 0.33 |
| IR mix | REF | 0.075 / 0.058 | 0.35 / 0.26 | 0.53 / 0.41 | 0.82 / 0.66 | 1.9 / 1.4 | 2.3 / 2.1 | 0 / 0 |
| Impulses | REF | 0.11 / 0.076 | 0.60 / 0.55 | 0.94 / 0.93 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 0 / 0 |
| Random fields | REF | 0.13 / 0.13 | 0.15 / 0.16 | 0.25 / 0.24 | 0.36 / 0.34 | 0.67 / 0.69 | 1.2 / 1.1 | 0 / 0 |
| Plucks | FGRU | 0.0029 / 0.0018 | 0.0068 / 0.0052 | 0.69 / 0.61 | 1.2 / 1.2 | 1.3 / 1.3 | 1.3 / 1.3 | 0 / 0 |
| IR mix | FGRU | 0.25 / 0.10 | 0.30 / 0.10 | 0.42 / 0.19 | 0.52 / 0.25 | 1.4 / 1.5 | 1.5 / 1.4 | 0 / 0 |
| Impulses | FGRU | 0.51 / 0.32 | 1.8 / 1.8 | 1.4 / 1.6 | 1.2 / 0.90 | 1.3 / 4.3 | 1.3 / 5.1 | 0 / 0 |
| Random fields | FGRU | 0.096 / 0.075 | 0.19 / 0.13 | 0.43 / 0.23 | 0.80 / 0.59 | 3.7 / 1.2 | 3.4 / 2.4 | 0 / 0 |

8. **Within the training horizon:** at step 39, the models trained on FTM ICs have 0.049–1.8 on the plucks, against 0.0021–0.027 for the models trained on plucks. The FRNN trained on random fields only has 0.084–0.086, about 30–40 times the FRNN trained on plucks.
9. **After the training horizon:** at step 60, the models trained on plucks have 0.57–0.90. The FRNN trained on random fields only has 0.13–0.14 and the FRNN trained on the IR mix 0.10–0.12; REF trained on random fields only, 0.24–0.25. No (run, IC) pair of the models trained on FTM ICs has an infinite MSE at step 1999, except one of the 90 pairs in each clipping mode of the FRNN trained on impulses only.
10. **Long term:** at step 1999, all medians are 1.0 or more. At step 1000, the medians less than 1 are REF trained on random fields only (0.67 / 0.69) and the FRNN trained on the IR mix with joint clipping (0.98). The FRNN and REF trained on impulses only reach 1.0 by step 1000 (REF by step 100), as on the FTM ICs (observation 4).

Caveats of the evaluation on plucks: the matched amplitude is a choice (the displacement RMS in steps 0–39); the normalised velocity of the matched plucks has an RMS of 0.52, not 1. Without the matching, the result is that of the amplitude, not of the IC type.

## 8. Candidate explanations of the difference between the AW dataset and the SM γ=340 pluck datasets

The candidates are the differences between the datasets.
The first three come from the list of untested explanations in the thesis chapter on the FNO membrane results; the full sweep tests the wave speed alone (SM γ=340, κ=0, FD, plucks has the wave speed of the AW dataset).

| Candidate | Datasets that differ only in this property | Status |
|---|---|---|
| Band limit (AW: modes 1–25 per dimension) | none yet; SM, modal, plucks truncated to 25 modes per dimension would differ from SM, modal, plucks only in the band limit | tested only together with the initial conditions (section 6) |
| Initial conditions (AW: wideband impulses and random fields anywhere in the domain; SM γ=340 pluck datasets: plucks) | SM, modal, IR mix against SM, modal, plucks, which also differ in the band limit | tested together with the band limit (section 6): the SM, modal, IR mix dataset has the rate of diverging runs and the increase of the MSE after the training horizon of the FTM, not of the SM γ=340 pluck datasets. Each half of the IR mix (section 7): with random fields only, no run diverges and the full-spectrum FRNN on random-field ICs has a relative MSE of 0.0017–0.0020 at step 60 and 0.11–0.12 at step 1999 (medians; AW: 0.0013 and 0.12–0.13); with impulses only, no run diverges, but the output decays (one run checked) and the relative MSE on impulse ICs is 0.051–0.052 at step 60 and 1.0 from step 1000 |
| Boundary conditions (rigid walls against u = 0) | SM, modal, IR mix against the AW dataset, which also differ in the channels and the damping | tested together with the channels and the damping (section 6): the same rate of diverging runs (0 for the full spectrum); a 4–9 times larger median MSE of the full-spectrum FRNN at step 1999 on the SM, modal, IR mix dataset |
| Damping (AW: 1/s, an amplitude factor of 0.9992 over the training horizon; SM γ=340 pluck datasets: none) | none | tested only together with the boundary conditions and the channels (section 6) |
| Channels (AW: p, vx, vy; SM γ=340 pluck datasets: u, ∂u/∂t) | none | tested only together with the boundary conditions and the damping (section 6) |
| Numerical dispersion of the FD solver (not in the thesis list) | SM, modal, plucks against SM, FD, plucks | tested: section 5 |

## 9. Caveats

### Replication compared with the paper

1. **One dataset for all seeds.** In the paper, each seed simulated its own training data; here all seeds and variants share one dataset (data seed 0), so the seed-to-seed variation does not include the variation of the data. The paper's validation table averages 9 (model, validation set) pairs; the tables here average 3.
2. **Batch order.** In the paper, the batch order came from the global random state after the initialisation of the models, so it changed with the seed; here the data seed sets it, so it is the same for all seeds and variants.
3. **Initial weights.** In the paper, the three models drew their initial weights one after the other from the same seed; here each model has its own seed (3 x seed + model index). Thus "seed 0" does not give the same initial weights as seed 0 in the paper.
4. **Normalisation.** Both normalise each channel by a scale without subtracting a mean. The paper used the standard deviation of output steps 1–39 of all 1024 trajectories, validation included; here the scale comes from all 40 steps of the training split only (see [section 1](#training-and-data) for the float32 calculation).
5. **Optimisers.** The paper used one AdamW optimiser and one schedule for all three models; here each model has its own, with the same settings. The updates are the same in exact arithmetic; this was not checked numerically.
6. **Software and hardware.** The paper used PyTorch 2.0.0 (Python 3.9) and an A100 GPU; this sweep used PyTorch 2.14.1 with CUDA 12.6, NumPy 2, and Ampere or Hopper GPUs. The `torch.nn.DataParallel` wrapper is removed.
7. **Extrapolation data.** The paper simulated the extrapolation ICs during the evaluation, with numpy seed 5; here they are read from a dataset made with the same generator and seed, not compared bit for bit with the paper's data.
8. **Excluded evaluation.** The paper's validation table excludes one diverging evaluation (REF, γ=1, κ=1); that exclusion does not apply here, and with one shared dataset there are no evaluations on the validation set of another seed.

### Consequences of the changes

9. **Number of parameters.** The full-spectrum layer has two times the parameters of the original layer (FGRU: 3 x 194,560 to 3 x 389,120 in the Fourier layers). There is no parameter-matched control.
10. **Coupling under joint clipping.** The full spectrum does not change the REF architecture, but under joint clipping the gradients of FGRU and FRNN change the clipping of REF.
11. **Separate jobs.** With separate clipping, each model trains in its own job, and the three jobs share the run directory. With per-model seeds and a fixed batch order, this is equivalent to training the three models together; the REF results with separate clipping are identical for the two spectra.

### Datasets

12. **SM γ=340, κ=0, FD, plucks:** plucks; simply supported edges (u = 0).
13. **AW dataset:** a port of the solver of Parker et al. The trajectory order and the training/validation split are the same as in the original code (section 4.5); the validation set has only random fields. Differences from the original: 40 steps per trajectory (original: 34, from a duration of 0.7 ms at 48 kHz); the normalisation scale from the training split and all 40 steps (original: all 1024 trajectories, validation included, output steps only); a fixed data seed (the original sets no numpy seed). In `create_random_initial`, the `trapezoid(xs, funX)` calls give the grid and the integrand in the opposite order to the numpy signature; this changes the mode amplitudes of the random fields, not the dynamics, and is unchanged.
14. **SM, modal, plucks:** keeps all the modes that the grid resolves, so it differs from the AW dataset also in the band limit.
15. **Copies on two machines.** The datasets were made on the cluster and on the local machine; the copies agree bit for bit or to within rounding (largest relative difference 2.7e-9; for the modal datasets, 7e-13 or less). The evaluations use the datasets that the runs trained on.

### Evaluation and analysis

16. **Evaluation code.** The evaluation runs the models one at a time to use less memory (PR #12); the results are the same.
17. **Number of ICs.** The pluck comparison of section 4.4 uses 10 of the 30 extrapolation ICs and gives medians. The AW plucks with indices 0–25 use a mode set that is different from the `wave2d_ftm` dataset; the scripts do not change `WaveSolver2D`.

## Reproduce

From the repository root, with the runs in `$FA2023_OUTPUT/fullspectrumsweep` and the datasets in `$FA2023_OUTPUT/datasets`:

```bash
uv sync --extra cu126
uv run python validate_2d_plate.py $FA2023_OUTPUT/fullspectrumsweep
uv run python evaluate_extrapolation.py $FA2023_OUTPUT/fullspectrumsweep
uv run python docs/results/long_term_mse.py $FA2023_OUTPUT/fullspectrumsweep $FA2023_OUTPUT/fullspectrumsweep/long_term_mse.feather
uv run python docs/results/tables.py $FA2023_OUTPUT/fullspectrumsweep
uv run python docs/results/plots.py $FA2023_OUTPUT/fullspectrumsweep
uv run python docs/results/ic_types.py $FA2023_OUTPUT/fullspectrumsweep
uv run python docs/results/ic_split.py $FA2023_OUTPUT/fullspectrumsweep/long_term_mse.feather
uv run python docs/results/pluck_extrapolation.py $FA2023_OUTPUT/fullspectrumsweep
uv run python docs/results/extrapolation_examples.py $FA2023_OUTPUT/fullspectrumsweep
uv run python docs/results/spectra.py $FA2023_OUTPUT/datasets
uv run python docs/results/plucks.py $FA2023_OUTPUT/datasets 10
uv run python docs/results/thesis_figures.py $FA2023_OUTPUT --out-dir <thesis>/figs/chapters/results_fno_membrane/full_spectrum_sweep
```

`thesis_figures.py` draws the figures of the thesis chapter on this sweep, in the thesis style (`thesis.mplstyle`: Computer Modern, 135 mm wide), as PDFs without suptitles, named in the thesis terms (for example `aw-ftm-irmix-mse-median-steps-120.pdf`).
They are the figures of `plots.py`, `ic_types.py`, `extrapolation_examples.py`, `spectra.py` and `plucks.py` that the thesis uses, and the predicted and true fields of IC 4 of two seed-0 runs (model inference).
`SOURCES.csv` in the same folder names every input file of each figure, relative to `$FA2023_OUTPUT`, with its SHA-256.
The runs give the path of their extrapolation set relative to the repository root, so run the script from there.

Durations on an RTX 3060 Laptop GPU (6 GB), for the 96 runs: `validate_2d_plate.py` about 4 min; `evaluate_extrapolation.py` about 20 min per dataset (12 runs); `long_term_mse.py` about 40 min; `spectra.py` and `plucks.py` a few minutes on the CPU; `thesis_figures.py` about 5 min (mostly `spectra.py` and `plucks.py`); the other scripts seconds.

`evaluate_extrapolation.py` can also run on one subdirectory of the sweep (for example, one dataset); `tables.py` reads every `divergence.feather` under the sweep directory.
For tasks 193–216, `validate_2d_plate.py` and `long_term_mse.py` took about 20 s per run; `pluck_extrapolation.py` about 15 min for its 48 evaluations (24 runs, 2 amplitudes).
