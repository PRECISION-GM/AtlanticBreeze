# March 4 ENA results on Perlmutter

Eastern North Atlantic • March 4, 2016 • Measurements through December 21, 2026

**The original inputs still give the lowest full-forecast loss, 64.8503.** All six proposals
increased it. The closest trial changed warm-rain microphysics alone and scored 77.9740,
a 20.24% increase. The liquid and drizzle water paths accounted for most of the increase
in every trial.

**Both mixed-precision 90-minute gradient pilots fit on one 80 GiB A100.**
Compilation took 168–173 minutes, well above the 30-minute target. Both pilots returned
nonfinite derivatives, even with the P3 parameters fixed in the second pilot.
The full 43,280-step forecast completed, but we do not yet have a gradient for that trajectory.

## What each experiment measures

| Steps | Initial state | Calculation |
| ---: | --- | --- |
| 43,280 | 11:30 UTC sounding | Score the original inputs and each proposed update through 23:31 UTC. |
| 620 | Saved cloudy state | Differentiate a 10-minute window with 5-minute observation averages. Use this derivative to propose updates. |
| 5,420 | 11:30 UTC sounding | Test memory, runtime and derivative finiteness over the first 90 minutes before attempting the full gradient. |

Each run includes 20 extra one-second steps to finish the last radar sample. The short
window holds its initial state fixed. Its derivative omits the evolution leading up to that state.

The full forecast produces 721 one-minute records. Scoring excludes the first hour and
uses fixed observation masks. The loss sums four non-radar terms and the mean of three
radar terms. Lower scores are better. The model drizzle water path (DWP) is a proxy
for retrieved drizzle.

| Baseline term | Contribution to loss |
| --- | ---: |
| Liquid water path (LWP) and DWP, scored jointly | 32.6815 |
| Cloud base and top, scored jointly | 1.6794 |
| Cloud presence | 0.0000 |
| Precipitable water | 2.6370 |
| Radar Doppler velocity, spectral width and reflectivity, averaged | 27.8525 |
| **Total** | **64.8503** |

The full forecast uses 30-minute windows for the non-radar terms. The strict window rule
requires at least 95% coverage and skips gaps longer than two minutes. The radar operator
uses 16 columns, masks missing observations and excludes negative observed widths.
The [observation operator][objective] and [scoring equations][score] specify the masks and scales.

## Full-forecast calibration trials

We applied a bounded, preconditioned step along the negative gradient from the original
620-step run, then tested the opposite sign. Each forecast restarted from the same sounding.
We independently rescored the saved forecasts. The last column gives the change in the
joint LWP and DWP term in loss units.

| Controls changed | Step | Loss | Change from baseline | Change in water term |
| --- | --- | ---: | ---: | ---: |
| Original inputs | None | 64.8503 | — | — |
| Forcing and sea surface temperature (SST) | Proposed | 97.8372 | +50.87% | +32.83 |
| Forcing and SST | Opposite | 90.6277 | +39.75% | +24.45 |
| Warm-rain P3 | Proposed | 85.4446 | +31.76% | +19.55 |
| Warm-rain P3 | Opposite | 77.9740 | +20.24% | +11.66 |
| Forcing, SST and warm-rain P3 | Proposed | 85.2726 | +31.49% | +19.20 |
| Forcing, SST and warm-rain P3 | Opposite | 85.1450 | +31.29% | +20.33 |

**Forcing.** Heating, moistening, vertical velocity and both geostrophic wind components
each have 155 levels and 14 time knots. SST has one value per knot. Only knots 3 and 4
changed because the derivative covered a short window. The proposed forcing-only step
changed heating by up to 0.079 K/day and moistening by up to 0.083 g/kg/day. SST rose
by about 0.045 K at both knots. The largest absolute changes in vertical velocity and the
two geostrophic wind components were 0.000819, 0.167 and 0.161 m/s, respectively.
These trials leave the other 12 knots untested.

**Microphysics.** Of 17 active warm-rain P3 multipliers, 15 changed after conversion to
FP32. Sedimentation, ice and activation parameters stayed fixed. In the P3-only trials,
the largest absolute multiplier changes were 7.02% and 6.67% for the two signs.

All three searches retained the baseline. The trials test these particular steps. They
leave open whether a full-trajectory gradient or a smaller step could improve the fit.

## Forward and gradient costs

The grid has 128 × 128 × 155 cells, 100 m horizontal spacing, a 12.8 km square domain
and an 8 km top. The anelastic model uses SSP RK3, WENO5, `closure=nothing`, P3 with
prognostic aerosol (`aer1`) and ecCKD radiation every 30 seconds with a moving sun
and an overlying column. The sounding supplies the initial profiles. ERA5 supplies
the large-scale forcing and SST. Mixed precision uses FP32 fields and controls with
FP64 observation records and loss.

### Full forecast on one A100

| Precision | Forward compile | First forecast | Time per step | Loss |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 1,006.56 s | 12,915.05 s | 298.4 ms | 64.850334 |
| FP64, run 1 | 1,047.26 s | 21,013.53 s | 485.5 ms | 74.837562 |
| FP64, run 2 | 1,003.07 s | 20,903.70 s | 483.0 ms | 74.837562 |

Compilation excludes setup. The first mixed-precision trial reused the compiled forecast
and took 12,913.80 s. The separate FP64 runs provide timing context. Differences between
runs prevent attributing the score change to precision alone.

### Cloudy 620-step window

Reactant manages binomial checkpointing. The two budgets count checkpoints in the
simulation loop and inside RK3, respectively. A failed allocation is a single request.
The planned peak comes from the XLA buffer assignment. The measured peak is the
XLA device allocator's cumulative high-water mark and excludes memory it does not track.

| Precision and schedule | Outer / RK3 | Forward compile | Gradient compile | GPU memory (GiB) |
| --- | --- | ---: | ---: | --- |
| FP64 | 16 / off | 17.29 min | 157.98 min | 179.21 requested, allocation failed |
| FP64 | 4 / 2 | 17.06 min | 177.82 min | 124.10 requested, allocation failed |
| FP64 | 2 / 2 | Skipped | 179.88 min | 122.17 planned, stopped before execution |
| Mixed, original | 2 / 2 | 16.83 min | 164.08 min | 55.62 planned, 55.80 measured |
| Mixed, revised | 2 / 2 | 16.66 min | 173.35 min | 52.26 planned, 52.33 measured |

The original mixed-precision executable took 5,359.76 s for its first loss and gradient
evaluation. The warm repeat took 5,347.45 s versus 186.57 s for a warm forward loss,
a **28.66× ratio**. This includes the forward computation and recomputation inside the
gradient call. We did not time a standalone backward pass. The revised executable took
5,469.66 s on its first gradient call. We have no warm repeat for that variant.

## How reliable were the derivatives?

The revised schedule represents each due radiation or observation update with a loop
that runs zero or one time. The physical cadence stays the same. On the cloudy window,
the original reverse derivative for log autoconversion was −2,178.11 versus centered
slopes of +1.82747 and +1.83363. The revision brought it within 2.1–2.8% of the new
centered slopes. The six full-forecast trials above used the original gradient.

| Revised derivative check | Reverse mode | Larger perturbation → centered slope | Smaller perturbation → centered slope |
| --- | ---: | ---: | ---: |
| Log autoconversion multiplier | +1.86738 | 0.01 → +1.82937 | 0.003 → +1.81598 |
| Heating, level 20, knot 4 | +1,085.28 | 10⁻⁶ K/s → +30.71 | 10⁻⁷ K/s → −227.29 |
| Moistening, level 20, knot 4 | +194,198 | 10⁻⁹ s⁻¹ → +15,819 | 10⁻¹⁰ s⁻¹ → +215,080 |
| SST, knot 4 | +0.125962 | 0.05 K → +0.001537 | 0.0125 K → +0.001269 |

The heating slope changed sign and the moistening slope varied by more than a factor
of ten. The reverse SST derivative was 82–99 times the centered slopes. The separately
compiled forward and gradient programs also returned slightly different unperturbed
losses (18.675537 and 18.675596). These comparisons leave the forcing gradient unvalidated.

We also projected the revised gradient onto the original trial directions. For each
direction, we evaluated both signs at three fractions of the original step and divided
the loss difference by twice the fraction. The forcing and SST slopes had the opposite
sign to the prediction at all three scales. The P3 slopes agreed in sign, but the
predicted magnitude was about 2.6 times larger.

| Direction | Predicted slope | 1/4 step | 1/16 step | 1/64 step |
| --- | ---: | ---: | ---: | ---: |
| Forcing and SST | −236.156 | +0.00325 | +0.00596 | +0.00498 |
| Vertical velocity alone | −206.149 | +0.00367 | +0.00435 | −0.00379 |
| Warm-rain P3 | +0.69656 | +0.26562 | +0.26464 | +0.26217 |

The executable used for these nine pairs repeated its baseline exactly, but that
baseline differed from the separate forward reference by 0.0000934.

## Longer gradient pilots

Both 5,420-step pilots selected the first 90 radar records, subject to the spinup and
observation masks. No complete non-radar observation windows contributed. Their losses
therefore cannot be compared directly with the seven-term forecast score.

| Active controls | Outer / RK3 | Gradient compile | Execution | Planned / measured GiB | Nonfinite derivatives by group |
| --- | --- | ---: | ---: | ---: | --- |
| Forcing, SST, warm-rain P3 | 12 / 2 | 168.45 min | 17,850.58 s | 64.79 / 64.97 | 2,319 forcing, 3 SST, 17 P3 |
| Forcing, SST, initial profiles | 10 / 2 | 173.29 min | 19,037.39 s | 59.93 / 60.29 | 2,319 forcing, 3 SST, 620 initial |

An earlier fixed-P3 plan with 12 outer checkpoints exceeded the 69.6 GiB safety limit
at 70.34 GiB, so it stopped before allocation. The 10-checkpoint version also used the
revised schedule. It differentiated all 155 levels of initial potential temperature,
water vapor and both horizontal winds. All 620 initial derivatives were nonfinite.
Holding the P3 coefficients fixed still leaves rain processes in the differentiated model.

On a separate 16² grid, the endpoint precipitable-water derivative was finite through
60 minutes and failed at 90 minutes. Each radar term failed separately at 90 minutes.
An isolated GPU test of rain evaporation found nonfinite derivatives for 4 of 22 FP32
inputs and 3 of 22 FP64 inputs. The guard proposed in [Breeze #1397][guard] produced
finite derivatives in all 44 cases, but also changed eight forward values. Its effect
on the 128² trajectory remains unverified.

## Reproduction scope

The [Perlmutter scripts at `5acd689`][scripts] cover the original mixed-precision
620-step gradient and full-forecast trial design. The revised schedule and longer
pilots used separate driver variants. The [pinned environment][manifest] uses
Julia 1.13.5 with `-O0`, Oceananigans 0.120.0, [Breeze `998f9bb`][breeze],
Reactant 0.2.318 and Reactant_jll 0.0.457+0.

See the [March input release][inputs] and [file checksums][checksums]. The short run
also requires an independently saved cloudy state, which the release omits. The
[short-window driver][short] checks its SHA-256 before use.

[objective]: https://github.com/PRECISION-GM/AtlanticBreeze/blob/5acd689f7077dc6a797b694b2e9d35c868f0eb64/gradient/objective.jl
[score]: https://github.com/PRECISION-GM/AtlanticBreeze/blob/5acd689f7077dc6a797b694b2e9d35c868f0eb64/gradient/perlmutter/score.jl
[guard]: https://github.com/NumericalEarth/Breeze.jl/pull/1397
[scripts]: https://github.com/PRECISION-GM/AtlanticBreeze/tree/5acd689f7077dc6a797b694b2e9d35c868f0eb64/gradient/perlmutter
[manifest]: https://github.com/PRECISION-GM/AtlanticBreeze/blob/5acd689f7077dc6a797b694b2e9d35c868f0eb64/gradient/perlmutter/Manifest.toml
[breeze]: https://github.com/NumericalEarth/Breeze.jl/tree/998f9bb5ab632a36b614296eebb4777ebf9b27a2
[inputs]: https://github.com/PRECISION-GM/AtlanticBreeze/releases/tag/march2016-inputs-v1
[checksums]: https://github.com/PRECISION-GM/AtlanticBreeze/blob/5acd689f7077dc6a797b694b2e9d35c868f0eb64/gradient/perlmutter/inputs.sha256
[short]: https://github.com/PRECISION-GM/AtlanticBreeze/blob/5acd689f7077dc6a797b694b2e9d35c868f0eb64/gradient/perlmutter/short_window.jl
