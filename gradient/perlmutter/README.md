# Perlmutter mixed-precision ENA experiments

These scripts run the March 4 case on one 80 GiB A100. The grid is
128 × 128 × 155 with 100 m horizontal spacing. Model fields, profile forcing,
SST and active P3 parameters use Float32. Observation records and the loss
use Float64. The model uses anelastic dynamics, WENO5, prognostic aerosols,
P3 and ecCKD radiation with a continued column. The time step is 1 s.

| Mode | Driver | Scope |
| --- | --- | --- |
| `gradient` | [Gradient and timings](atlantic_breeze_gradient_test.jl) | Differentiate the [short-window cost](short_window.jl) from a saved cloudy state over 10 minutes and a 20 s radar tail. |
| `short` | [Short calibration](calibrate_fp32.jl) | Evaluate bounded updates from the saved gradient on that same window. |
| `day` | [Full forecast](calibrate_day_128.jl) | Start from the sounding at 11:30 UTC and evaluate the changes through 23:31 UTC plus 20 s of radar sampling. |

The full forecast **scores** the short-window gradient proposals over 43,280 steps.
It does not compute a 12-hour derivative. Only forcing knots that affect the
short window can receive nonzero updates. Treat the gradients as experimental.
A lower forward loss alone cannot establish the accuracy of the derivative.

## Inputs

Place the prepared files in one directory. The [input checksums](inputs.sha256)
refer to the March case. The initial cloudy state is needed only for
`gradient` and `short`. The full forecast uses the sounding and a saved gradient.
Keep observations, initial states and all model output outside the repository.

* The interval uses `interval.toml`, `faces.csv`, `initial.csv` and `forcing.csv`.
* The [observation operator](../objective.jl) uses `20160304_obs.cdf`,
  `targets_radar.jls` and `table.jls`. See the [parent README](../README.md)
  for environment variables that override those paths.
* Supply the matching 128² state as `cloudy128.jls` or set `ATLANTIC_WINDOW_STATE`.
  [The short driver](short_window.jl) verifies the state checksum.

## Run from the repository root

Use Julia 1.13.5 and supply your Slurm account and absolute input path. Set
`JULIA` to the path of that Julia executable if it is not on your PATH.
The [launcher](run.sbatch) selects `-O0`, runs Julia on the compute node and
writes to a new directory under `$SCRATCH`. The first run needs packages in the
depot or network access to install them.

```bash
sbatch -A "$ACCOUNT" -t 20:00:00 gradient/perlmutter/run.sbatch gradient "$INPUT"
```

Once the first gradient is saved, use that job ID in both comparisons.

```bash
direction="$SCRATCH/atlantic-gradient-$GRADIENT_JOB_ID/gradient.jls"
sbatch -A "$ACCOUNT" -t 04:00:00 gradient/perlmutter/run.sbatch short "$INPUT" "$direction"
sbatch -A "$ACCOUNT" -t 1-23:00:00 gradient/perlmutter/run.sbatch day "$INPUT" "$direction"
```

The [setup](prepare_breeze.jl) copies the pinned Breeze source to the job
directory, checks the timestepper source hash and enables Reactant's
`Binomial(2)` in the traced SSP RK3 loop. The outer loop also uses
`Binomial(2)`. The package depot's source is unchanged. The FP32 drivers
share the [case](case.jl), [compiler options](compile_options.jl) and
[seven observation terms](../objective.jl). The checkpointing and
recomputation are managed by Reactant.

The gradient run saves `timing.toml` and `gradient.jls`. Its memory plan and
the XLA allocator high-water mark are different quantities. Exit 42 means
the planned temporary buffer alone exceeded the physical GPU capacity.
Set `ATL_DUMP_XLA=true` for the optional compiler dump used in the memory
experiments. Set `ATLANTIC_CHECK_GRADIENT=false` to skip the trailing
finite-difference checks.

The [optimizer](optimizer.jl) compares profile forcing plus SST, 17 warm-rain
P3 parameters, and their joint update against one baseline. It leaves
sedimentation, ice and activation parameters fixed. The [trial evaluator](trials.jl)
saves `results.toml` and per-trial controls, predictions and component scores.
An improvement must repeat and exceed the measured difference between repeats.
The day driver also saves the changes actually represented in Float32.
The first hour of the full forecast is excluded from scoring.

For the CPU-only syntax and synthetic optimizer checks, run
`julia -O0 --startup-file=no gradient/perlmutter/check.jl` on an allocated
compute node. The example scores in that check are synthetic.
