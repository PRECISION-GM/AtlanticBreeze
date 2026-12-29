# Trajectory gradients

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
| `compile_options.jl` | Oceananigans' compiler options (bf8acf7); `while_deadresult` exclusion is opt-in |
| `gradient_checks.jl` | Optional coordinate finite differences after timing |
| `prepare_resolution_states.jl` | Initial states for the fixed-domain compile benchmark |
| `preflight_options.jl` | Small compiler-option diagnostic |
| `check_warm_rain.jl` | CPU checks of the warm-rain mask, fixed values, and candidate reset |
| `p3_tendency_jacobian.jl` | Per-cell Jacobian of P3's tendencies at the restored state; locates non-finite derivatives |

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

Compile options now default to Oceananigans' `reactant_compile_options` at
CliMA/Oceananigans.jl `bf8acf7` (`ATL_PASS_SET=oa`): raise, raise-first, sync, all
optimization passes, and six excluded patterns. The helper is called when the loaded
Oceananigans provides it (0.119 or later) and its list is checked against the copy in
`compile_options.jl`. The r24 set with `while_deadresult` remains `ATL_PASS_SET=oa+deadresult`;
the resolution benchmark sets it explicitly, so its timings remain comparable.

Set `ATLANTIC_COMPILE_PROFILE_DIR` to compile under Reactant's host profiler
(`Reactant.Profiler.profile_compile_timings`, Reactant 0.2.314 or later). Each compile
writes an XSpace trace to `<dir>/cost_compile` or `<dir>/gradient_compile` and records
total, Julia-tracing, MLIR-pass, and XLA-compile microseconds in the timing TOML.
Profiled compile timings are diagnostics, not benchmark timings.

The target stock release is Reactant 0.2.314 (2026-12-12). No released Breeze admits it:
Breeze main allows Reactant 0.2.268-0.2.274 and 0.2.278, and the pinned `ded92c9` adds 0.2.299.
Breeze PR #1332 (`glw/relax-reactant-compat`) widens this to 0.2, but lacks
`examples/lasso_ena` and four P3 sources pinned by `microphysics/p3_traced.jl`.
Runs since 2026-12-16 use Breeze PR #1354 (the three SSP RK3 stages as one traced loop) on top of
PR #1332 and `examples/lasso_ena` from `ded92c9`, plus a `safe_divide` change that treats denominators
below `sqrt(floatmin)` as zero. Without it, P3's rain-evaporation number rate divides by subnormal rain
mass near the model top and its derivative is NaN, which made every gradient non-finite. These Breeze
commits are local test branches, so the P3 source hashes differ and the runs set
`ATLANTIC_ALLOW_P3_SOURCE_DRIFT=true`; the wiring is then checked by statement, not by file hash, and
activation multipliers are refused as controls if other code reads them. Reactant 0.2.314 and 0.2.318
(Reactant_jll 0.0.457) both compile and run this case.

The model runs in single precision by default (`ATLANTIC_FLOAT_TYPE=Float32`): grid, fields,
tendencies, radiation and P3. The controls, observation operators, records and loss stay in
Float64, and the clock time stays Float64. `ATLANTIC_FLOAT_TYPE=Float64` reproduces the earlier
runs. The restored state is stored in Float64 and converted when it is loaded. Float32 P3
gradients need `ATLANTIC_WENO_RELATIVE_EPSILON=true` (the fixed WENO cutoff amplifies rounding noise)
and, for SST at 90 minutes, `ATLANTIC_STAGE_ROUNDING=stochastic`. With both, four
90-minute runs at 16 × 16 (rounding seeds 0-3) give SST gradient norms of 0.212-0.253 (Float64 0.231;
Float32 with default rounding 0.099) and zonal geostrophic wind norms of 0.182, 0.148, 0.156 and 0.153
(Float64 0.146). Seed 0's wind gradient is an outlier that its own finite differences (0.118-0.144) do
not support, so repeat a gradient with another seed before relying on the wind controls.

Diagnostic switches, all off by default:

| Setting | Effect |
| --- | --- |
| checkpoint budget `0` | No checkpointing: every step is stored (memory diagnostic for short windows) |
| `ATLANTIC_MICROPHYSICS=one_moment` | Breeze's warm one-moment scheme with fixed aerosol instead of P3; no P3 controls or radar terms |
| `ATLANTIC_PRIMAL_ONLY=true` | Stop after compiling the cost |
| `ATLANTIC_CHECK_DIRECTIONS=true` | After the gradient: central differences along the gradient, one control field at a time |
| `ATLANTIC_INITIAL_GRADIENT=true` | Also compile and save the gradient with respect to the starting state |
| `ATLANTIC_SAVE_FINAL_STATE=<path>` | Run the cost once, save the final state as a window state, then stop |
| `ATLANTIC_PROBE_INITIAL=<initial_state_gradient.jls>` | Compare cost changes with a saved starting-state gradient, then stop |
| `ATLANTIC_PROBE_SST=<gradient.jls>` | SST response at several step sizes and perturbed starting states, then stop |
| `ATLANTIC_RADIATION` | `none`, `clear_sky` or `night` instead of `ecckd`; changes the model |
| `ATLANTIC_SCALAR_LIMITERS` | `no_condensates` or `none` removes bounds-preserving WENO limiters; changes the model |
| `ATLANTIC_WENO_EPSILON` | Replace the fixed WENO cutoff 1e-8 with this value; changes the model |
| `ATLANTIC_RAIN_FALL_FLOOR` | One-moment only: constant rain fall speed below this mixing ratio; changes the model |
| `ATLANTIC_RADAR_MAXIMUM_HEIGHT=2500` | Mask radar observations above this height (m); changes the loss; unset keeps all |
| `ATLANTIC_WENO_RELATIVE_EPSILON=true` | Scale the WENO smoothness cutoff by the size of the advected field instead of using a fixed 1e-8 |
| `ATLANTIC_STAGE_ROUNDING=stochastic` | Float32 only: round each stage update randomly so tendencies below one ulp per step are kept on average; the default `nearest` drops them |
| `ATLANTIC_STAGE_ROUNDING_SEED` | Random sequence used by the stochastic stage rounding (default 0) |
| `ATLANTIC_OBJECTIVE_PROTOCOL=pilot60` | Use 30 min water, geometry and PWV averages with 60% of their minutes instead of the default `strict` 95%; changes the loss |
| `ATLANTIC_CALIBRATION` | `p3`, `forcing` or `joint` fits controls, `evaluate` runs saved ones; the options are described in `calibrate.jl` |
| `ATLANTIC_RAIN_SHAPE` | P3 only: gamma shape μ of the rain sizes in the fall speeds, evaporation and radar operator; default 0 is P3's exponential rain; changes the model |
| `ATLANTIC_RAIN_EVAPORATION_NUMBER` | P3 only: γ in dn/n = γ dq/q, the drops lost as rain evaporates; default 1 is P3; changes the model |
| `ATLANTIC_UNOPTIMIZED_HLO_DIR` | Write the traced, unoptimized MLIR of cost and gradient, then stop |
| `ATLANTIC_MLIR_DUMP_DIR` | Dump MLIR before and after each Reactant pass pipeline |
| `ATL_DISABLE_PASS_GROUPS` | Comma-separated Reactant pass groups to disable, e.g. `pad_optimization,concat_to_batch,licm_optimization` |
| `ATL_STRIP` | `none` keeps Julia file and line locations in the HLO and buffer-assignment dumps (default `all`) |

The gradient now passes fresh shadows (`Enzyme.make_zero`) into the compiled program, as in
Oceananigans' `test/reactant/simulation_gradients.jl`, instead of building them while tracing.
The timing TOML also records non-finite gradient entries by control field, knot and level.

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

With the Breeze changes above and the real inputs, the 16² case over 90 minutes (Binomial12,
Reactant 0.2.314) gives a finite gradient, J = 19.2294. Coordinate finite differences agree to
0.3-0.8 % for moisture forcing, 0.6 % for SST and 0.1-0.5 % for autoconversion; temperature
forcing agrees to 2.5-3.5 %, where the finite differences themselves are noisy. Peak device memory
is 5.0 GB and does not depend on the number of steps. It grows with the horizontal grid, about
19 MB per column (125 KB per grid cell): 32² peaks at 19.9 GB, and 64² and 128² exceed a 32 GB GPU (69.6 GiB and
267.5 GiB requested). No 128² gradient has run.

The renamed, self-contained driver passed 16/16 warm-rain checks and all six
source parse checks on Julia 1.13.5 with `-O0` (CPU job 30750). The isolated
environment/GPU smoke is job 30749; resolution benchmark 30751 waits for its
success. Those compilation results are pending. The superseded Julia 1.12
job 30748 was cancelled before Julia or a test started.
