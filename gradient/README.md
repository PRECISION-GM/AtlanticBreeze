# Trajectory gradients

For the mixed-precision 128² experiments on Perlmutter, see the
[gradient, calibration drivers and Slurm launcher](perlmutter/README.md).
They use a separate pinned Julia environment.

[`atlantic_breeze_gradient_test.jl`](atlantic_breeze_gradient_test.jl) is the current ENA gradient entry point, derived from
the frozen `atl-gradient-r24` experiment with warm-rain-only P3 controls. It builds the case, runs the simulation,
computes the trajectory loss, and calls `Enzyme.gradient(ReverseWithPrimal, ...)`
inside `Reactant.@compile`. The simulation uses Reactant's automatic
`Binomial` checkpointing. There is no application-managed adjoint tape or replay loop.
The entry point is a plain Julia script: running it executes the setup, compilation,
and gradient calculation directly. `cost` and `cost_and_gradient` are defined directly in the script.
The script records setup, compilation, first-call, and three synchronized warm-call timings separately.

The controls are the complete height/time arrays for temperature and moisture
forcing, large-scale vertical velocity, and geostrophic winds; the SST time knots;
and the enabled P3 parameter coordinates. The seven loss blocks cover water paths,
cloud geometry, cloud presence, PWV, and radar velocity, width, and reflectivity.
The default case is 128 × 128 × 155 at 100 m, anelastic, WENO5, no explicit closure,
prognostic aerosol, P3, and ecCKD with the continued column. The default window is
90 minutes from the supplied cloudy initial state, plus the radar sampling tail.
Initial-state and frozen observation-target derivatives are excluded.

P3 calibration currently uses the 17 coordinates in
`P3T_WARM_RAIN_NAMES` in [`microphysics/p3_registry.jl`](microphysics/p3_registry.jl):
warm-rain formation, collection, breakup, evaporation, and cloud/rain size distributions.
Fall-speed scales, exponents, transition diameters, plateau velocity, and the
air-density correction stay at their baseline values. Ice and aerosol-activation
parameters also stay fixed. The sedimentation process still operates and responds
to the evolving particle distributions; its parameter values are not calibrated.
Stock rain tables are constructed once, and `cost` no longer regenerates tables
or differentiates their construction. Every cost call resets inactive multipliers
and table increments, so a previous candidate cannot change the fixed values.

## Source dependencies

| File | Purpose |
| --- | --- |
| `atlantic_breeze_gradient_test.jl` | Case setup, cost, gradient, compilation and timing |
| `case.jl` | Model construction, forcing inputs, SST interpolation, and solar position |
| `objective.jl` | Device records and the seven-block trajectory objective |
| `p3_tables.jl` | Earlier fall-law calibration helper; not included by the current driver |
| `microphysics/` | P3 parameter registry, traced wrappers, and fall-law helpers |
| `observations/` | Observation reader, frozen targets, and pure loss functions |
| `radar/`, `radar_batched.jl` | Radar operator and batched device implementation |
| `compile_options.jl` | Shared Oceananigans compiler options plus `while_deadresult` exclusion |
| `gradient_checks.jl` | Optional coordinate finite differences after timing |
| `prepare_resolution_states.jl` | Initial states for the fixed-domain compile benchmark |
| `preflight_options.jl` | Small compiler-option diagnostic |
| `check_warm_rain.jl` | CPU checks of the warm-rain mask, fixed values, and candidate reset |

All application source includes are in this repository. The Breeze package's
`examples/lasso_ena/LassoENA.jl` is also imported; use the pinned Breeze checkout.
`provenance.json` retains the original r24 publication hashes and records the
subsequent warm-rain control restriction separately. The original publication
changed only imports, optional data paths, and a usage comment. The present
revision changes the calibration coordinates and removes table regeneration;
it retains the trajectory objective and the model's baseline parameter values.

## Environment and execution

Use **Julia 1.13.5 with `-O0`** for current work. Historical 1.12.7 timings remain
labeled with that version and are not matched resolution benchmarks. Run Julia, package setup, compilation, and
tests on an allocated compute node, never the cluster login node.

`environment/Project.toml` and `environment/Manifest.toml` are the exact r24
environment snapshot. They retain the original paths for experimental Breeze and
Reactant checkouts. They are provenance, not a portable stock-package environment:

- Breeze: `e14ff9287f27e1e0bc1ddb96eadc38fb9bee3fc1` (0.15.0).
- Reactant: `60eefa3f7ee8100a5266d593597b38c0b6057606` (0.2.312 with local compiler work).
- Oceananigans: 0.117.2, tree `10751f2a96272e0caa66b342c2990b9885f4a21b`.
- Enzyme: 0.13.220; NumericalRadiation: 0.2.1; CUDA: 6.4.1.
- The manifest lists Reactant_jll 0.0.451+0, but the experiment overrides its
  library with a local build. Loaded `libReactantExtra.so` SHA256:
  `ff065aed87784ec69f5feb985d68e3b76fffddb708afc47c65ee8965868d74d3`.

The custom compiler binary and package checkouts are external dependencies, not
vendored here. Do not infer the loaded library from the manifest version alone or
silently replace these packages with current registry releases. P3 source-hash
checks in `microphysics/p3_traced.jl` and `p3_phase2.jl` reject a different model.
The older `gradient/Project.toml` and `gradient/Manifest.toml` belong to the legacy
`scripts/check_gradients.jl` diagnostic, not this driver.

The new Julia 1.13.5 environment is being checked in an isolated project at
`/shared/greg_aeolus_earth/compile-src/atl-resolution-julia1135/env`. The r24
manifest is the starting point; inspect `manifest.diff` before interpreting timings.
Inside an allocated GPU job, use the verified project and existing compiler library:

```sh
source /shared/greg_aeolus_earth/compile-src/upstream-c02c14b5/env.sh
export ATLANTIC_COMPILER_ROOT=/shared/greg_aeolus_earth/compile-src/upstream-c02c14b5
export BENCHMARK_ROOT=/shared/greg_aeolus_earth/compile-src/atl-resolution-julia1135
export JULIA_DEPOT_PATH="$BENCHMARK_ROOT/depot:$JULIA_DEPOT_PATH"
export REACTANT_TINY_CACHE=1 REACTANT_TINY_HOST=1 REACTANT_DEDUPE_RAISED=1
export XLA_REACTANT_GPU_PREALLOCATE=false
export XLA_FLAGS=--xla_disable_hlo_passes=multi_output_fusion
julia +1.13.5 -O0 --startup-file=no --project="$BENCHMARK_ROOT/env" \
  -L "$ATLANTIC_COMPILER_ROOT/assert_lib.jl" \
  /path/to/AtlanticBreeze/gradient/atlantic_breeze_gradient_test.jl /path/to/interval-v2 128 12
```

The library assertion retains the experiment's loaded-library provenance check.
The fourth script argument is the duration in minutes (default 90). For a short
compile test use 10 minutes, a matching state file, and checkpoint budget 16.
Set `ATLANTIC_CHECK_GRADIENT=true` to run the coordinate finite-difference checks
after timing. Short windows are engineering diagnostics, not full-case calibration.

The resolution benchmark uses 16², 32², 64², and 128² horizontal grids over the
same 12.8 km square, all with 155 vertical levels, Δt=1 s, 10 minutes plus a
20 s radar tail, and automatic Binomial16 checkpointing. Initial states are
horizontal block averages of the same cloudy 128² state; this is a compiler
scaling experiment, not a physical convergence study. `ATLANTIC_DX` sets grid
spacing and the radar shear operator consistently. Each case runs in a fresh
process with the same compiler options. Full IR dumps and nsys profiling are
disabled during timing. The old dump-heavy r24 timings are therefore not an
isolated compiler-version comparison.

`ATLANTIC_TIMING_FILE` selects the TOML timing output. Compile timings are saved
before execution so an execution OOM does not erase a completed compile result.
A finite gradient or a completed timing is not a gradient-validation claim.

Raw observations, prepared targets, scattering tables, and initial-state files
remain external. Defaults retain the r24 cluster locations. To relocate them:

| Environment variable | Required artifact |
| --- | --- |
| `ATLANTIC_OBS_FILE` | Virendra's `20160304_obs.cdf` |
| `ATLANTIC_RADAR_TARGETS` | Prepared `targets_radar.jls` with the existing masks/sign convention |
| `ATLANTIC_RADAR_TABLE` | Approved 512-knot 35 GHz Mie spline `table.jls` |
| `ATLANTIC_WINDOW_STATE` | Full-grid `window_state_n128_4fe67da.jls` |
| `ATLANTIC_WINDOW_STATE_SHA256` | Expected checksum when using another initial-state file |

The initial-state SHA256 checks remain unchanged. The positional input directory
must contain `interval.toml`, `faces.csv`, `initial.csv`, and `forcing.csv`.
Neither external data nor package/compiler binaries are included in this source publication.

## Validation status

Publication checks: all 16 Julia source files passed parsing with Julia 1.12.7
`-O0` on a CPU compute node (job 30700); all 15 local source includes resolve;
the 19 copied source/environment files match their recorded hashes. This check
did not rerun a simulation or establish gradient correctness.

This is experimental source, not a validated calibration result. The completed
r23 and r24 620-step, nx8 tests produced finite gradients but disagreed with finite
differences by many orders of magnitude. Those tests included fall-law controls.
The warm-rain-only revision passed all 16 parameter-selection/reset checks and
parsing of the four affected source files with Julia 1.12.7 `-O0` on a CPU compute
node (job 30745). It still requires a matched model/gradient check; its compile-time
benefit has not been measured. No validated full128 trajectory gradient is claimed.

Runtime profiling also found small device-to-host readbacks inside compiled
execution (620 in the 620-step forward range). Their source is unresolved. Thus
the requirement of no CPU/GPU transfer during stepping has **not** been met, even
though application-managed checkpoint/replay code has been removed. These known
issues are retained explicitly rather than hidden by the source publication.

The renamed, self-contained driver passed 16/16 warm-rain checks and all six
source parse checks on Julia 1.13.5 with `-O0` (CPU job 30750). The isolated
environment/GPU smoke is job 30749; resolution benchmark 30751 waits for its
success. Those compilation results are pending. The superseded Julia 1.12
job 30748 was cancelled before Julia or a test started.
