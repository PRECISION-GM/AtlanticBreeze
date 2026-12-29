# ENA trajectory loss and its gradients with respect to profile forcing, SST, and warm-rain P3.
# Reactant compiles run! and manages its time-loop checkpointing automatically.
#
# julia +1.13.5 -O0 --project=<env> atlantic_breeze_gradient_test.jl <input> [nx=128] [budget=12] [minutes=90]
# budget = 0 stores every step for the reverse sweep (no checkpointing): a memory diagnostic for short windows.
# Short windows are compile/gradient diagnostics, not full-trajectory calibration.

script_start = time_ns()
const OBSOP = joinpath(@__DIR__, "observations")
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
const OBS_FILE = get(ENV, "ATLANTIC_OBS_FILE", "/shared/greg_aeolus_earth/AtlanticBreeze-observed-20261203/20160304_obs.cdf")
const RADAR_TARGETS = get(ENV, "ATLANTIC_RADAR_TARGETS", "/shared/greg_aeolus_earth/compile-src/obsop-12h/v2/targets_radar.jls")
const RADAR_V3 = joinpath(@__DIR__, "radar")
const RADAR_TABLE = get(ENV, "ATLANTIC_RADAR_TABLE", "/shared/greg_aeolus_earth/compile-src/codex-radar-validation-20261211/v3/table.jls")
const WINDOW_STATE_128 = get(ENV, "ATLANTIC_WINDOW_STATE", "/shared/greg_aeolus_earth/AtlanticBreeze-restored-ic-20261212/window_state_n128_4fe67da.jls")
const WINDOW_STATE_128_SHA256 = get(ENV, "ATLANTIC_WINDOW_STATE_SHA256", "0ea44d22145dcff382f974b5e12c6be41c2e2ad29cd51af87182470e2dabfeb5")

using Enzyme, Reactant, Printf, Dates, TOML
using Oceananigans.Simulations: AutomaticDifferentiation
using Oceananigans.Fields: interior
using Oceananigans: prognostic_fields
include("case.jl")
include("objective.jl")
include("compile_options.jl")

# Calibrate warm-rain formation, collection, breakup, evaporation, and size distributions.
# Fall-speed, ice, and aerosol-activation parameters remain at their baseline values.
# The stock rain tables are constructed once; no table regeneration enters the gradient.
const P3_ENABLED = findall(p3t_enabled_mask(:warm_rain))
p3t_assert_mask(p3t_enabled_mask(:warm_rain))
!ATL_P3 || P3F2_ACTIVATION_READERS_PINNED || isdisjoint(P3_ENABLED, (P3F2_I_TAU, P3F2_I_RAD, P3F2_I_SAT)) ||
    error("FAIL-CLOSED: activation multipliers are controls but unpinned Breeze code reads the activation fields")

"""
    cost(x, s, θ, simulation, initial, frozen)

Run the case from `initial` with forcing increments `x` (T, q, w, ug, vg on every level and
time knot), SST knot increments `s` and warm-rain P3 log-multipliers `θ`, and
return the trajectory loss. `frozen` holds the reference values and the observation targets.
"""
function cost(x, s, θ, simulation, initial, frozen)
    model = simulation.model
    state = simulation.callbacks[:case].func
    h = state.handles

    Nz, Nt = frozen.shape
    for (i, name) in enumerate(keys(CONTROL_FIELDS))
        data = parent(h.series[name])
        data .= frozen.references.series[name]
        increment = reshape(view(x, (i - 1) * Nz * Nt + 1:i * Nz * Nt), Nz, Nt)
        view(data, 1, 1, frozen.interior_z, :) .+= increment
    end
    h.sst .= frozen.references.sst .+ s
    ATL_P3 && p3t_set_warm_rain!(h.multipliers, θ, frozen.p3_enabled)

    for (field, value) in zip(prognostic_fields(model), initial)
        parent(field) .= value
    end
    for G in model.timestepper.Gⁿ
        fill!(parent(G), 0)
    end
    Oceananigans.Models.reset!(model.clock)
    model.clock.time = typeof(model.clock.time)(frozen.t0)
    update_surface_temperature!(h, frozen.t0)
    Breeze.TimeSteppers.prepare_first_time_step!(model, frozen.Δt)

    run!(simulation)
    J, _ = CUDA.@allowscalar trajectory_loss(state.records, frozen.targets, frozen.radar_targets)   # loss_v2 element reads
    return J
end

# The shadows are made outside the compiled program (Oceananigans test/reactant/simulation_gradients.jl), so the
# program receives dsimulation as an argument instead of building it while tracing. The control shadows are
# zeroed here; dsimulation must be a fresh `Enzyme.make_zero(simulation)` for every call.
function cost_and_gradient(x, dx, s, ds, θ, dθ, simulation, dsimulation, initial, frozen)
    dx .= 0
    ds .= 0
    dθ .= 0
    _, J = Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
                           cost, Enzyme.Active,
                           Enzyme.Duplicated(x, dx),
                           Enzyme.Duplicated(s, ds),
                           Enzyme.Duplicated(θ, dθ),
                           Enzyme.Duplicated(simulation, dsimulation),
                           Enzyme.Const(initial),
                           Enzyme.Const(frozen))
    return J, dx, ds, dθ
end

# Fresh shadows for one gradient call: device buffers set up between calls, not during stepping.
gradient_arguments(x, s, θ, simulation) =
    (x, Enzyme.make_zero(x), s, Enzyme.make_zero(s), θ, Enzyme.make_zero(θ), simulation, Enzyme.make_zero(simulation))

# ATLANTIC_INITIAL_GRADIENT also differentiates with respect to the initial prognostic state, a diagnostic for where
# the adjoint is large when the reverse pass reaches the window start. The calibration controls are unchanged.
const ATL_INITIAL_GRADIENT = get(ENV, "ATLANTIC_INITIAL_GRADIENT", "false") == "true"

function cost_and_state_gradient(x, dx, s, ds, θ, dθ, simulation, dsimulation, initial, dinitial, frozen)
    dx .= 0
    ds .= 0
    dθ .= 0
    _, J = Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
                           cost, Enzyme.Active,
                           Enzyme.Duplicated(x, dx),
                           Enzyme.Duplicated(s, ds),
                           Enzyme.Duplicated(θ, dθ),
                           Enzyme.Duplicated(simulation, dsimulation),
                           Enzyme.Duplicated(initial, dinitial),
                           Enzyme.Const(frozen))
    return J, dx, ds, dθ, dinitial
end

# Case, cloudy initial state, and observation trajectory.

VERSION == v"1.13.5" || error("Use Julia 1.13.5 for this driver")
Base.JLOptions().opt_level == 0 || error("Use -O0 for Reactant")
input = get(ARGS, 1, expanduser("~/AtlanticBreeze-data/interval-v2"))
nx = parse(Int, get(ARGS, 2, "128"))
budget = parse(Int, get(ARGS, 3, "12"))
minutes = parse(Int, get(ARGS, 4, "90"))
dx = parse(Float64, get(ENV, "ATLANTIC_DX", "100"))
result_file = get(ENV, "ATLANTIC_TIMING_FILE", "gradient_timings.toml")
measurements = Dict{String, Any}("julia_version" => string(VERSION), "opt_level" => Base.JLOptions().opt_level,
    "nx" => nx, "dx_m" => dx, "domain_side_m" => nx * dx, "minutes" => minutes,
    "checkpoint_budget" => budget, "loss_window" => minutes < 90 ? "short diagnostic" : "MA30",
    "package_load_s" => (time_ns() - script_start) / 1e9,
    "state_file" => WINDOW_STATE_128, "state_sha256" => WINDOW_STATE_128_SHA256,
    "compile_pass_set" => ATL_PASS_SET, "oceananigans_compile_helper" => OA_HELPER_PRESENT,
    "reactant_version" => string(pkgversion(Reactant)), "mlir_dumps" => false)

# Write each completed stage so a later compile or execution failure retains earlier timings.
function save_measurements()
    mkpath(dirname(abspath(result_file)))
    open(result_file, "w") do io
        TOML.print(io, measurements; sorted = true)
    end
    flush(stdout)
    flush(stderr)
end

function stage(name)
    println("STAGE ", name, " ", Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS"), "Z")
    flush(stdout)
end

stage("build")
measurements["build_s"] = @elapsed case = build_case_on_device(input; nx, dx,
    state_file = WINDOW_STATE_128, state_sha256 = WINDOW_STATE_128_SHA256, window = 60.0 * minutes)
Δt = case.config["dt"]
# A short diagnostic window can end before the 12.5 UTC spin-up end, leaving no target window; it starts its
# targets at the model start instead. Windows that start after 12.5 UTC get the same targets as before.
epoch = DateTime(case.config["epoch"])
model_start_h = Dates.hour(epoch) + Dates.minute(epoch) / 60 + case.t0 / 3600
spec = minutes < 90 ? SpecV21(; width_h = min(5, minutes / 2) / 60, spinup_end_h = min(SpecV21().spinup_end_h, model_start_h)) :
       SpecV21(; protocol = OBJECTIVE_PROTOCOL)
measurements["objective_protocol"] = string(OBJECTIVE_PROTOCOL)
measurements["objective_setup_s"] = @elapsed objective = freeze_objective(case; Δt, spec)
ρ = reshape(Array(interior(case.model.dynamics.reference_state.density, 1, 1, :)), 1, 1, :)
cloud = Array(interior(case.model.microphysical_fields.ρqᶜˡ)) ./ ρ
measurements["cloudy_cells"] = count(>(1e-5), cloud)
measurements["cloudy_cells"] > 0 || error("expected cloudy initial state")
simulation = Simulation(case.model; Δt, stop_time = case.t0 + case.window + last(RADAR_OFFSETS), verbose = false,
    automatic_differentiation = AutomaticDifferentiation(checkpointing = budget > 0 ? Reactant.Binomial(budget) : false))
simulation.callbacks[:case] = Callback(CaseState(case.handles, objective.constants, objective.records), IterationInterval(1))

initial = map(f -> copy(parent(f)), prognostic_fields(case.model))
Nz = length(case.z)
Nknots = size(parent(case.handles.series.T), 4)
# Constants for differentiation: observations, reference controls, and indexing, not checkpoints.
frozen = (; references = case.references, targets = objective.targets, radar_targets = objective.radar_targets,
    shape = (Nz, Nknots), interior_z = 6:Nz + 5, Δt, t0 = case.t0, p3_enabled = P3_ENABLED)
x = Reactant.to_rarray(zeros(length(CONTROL_FIELDS) * Nz * Nknots))
s = Reactant.to_rarray(zeros(length(case.handles.sst)))
# The one-moment case has no microphysics controls; θ is one unused entry with a zero gradient.
θ = Reactant.to_rarray(zeros(ATL_P3 ? length(P3_ENABLED) : 1))
measurements["nz"] = Nz
measurements["dt_s"] = Δt
measurements["time_steps"] = round(Int, (case.window + last(RADAR_OFFSETS)) / Δt)
measurements["forcing_knots"] = Nknots
measurements["microphysics"] = ATL_MICROPHYSICS
measurements["float_type"] = string(ATL_FT)
measurements["scalar_limiters"] = ATL_SCALAR_LIMITERS
measurements["radiation"] = ATL_RADIATION
measurements["rain_fall_floor"] = isempty(ATL_RAIN_FALL_FLOOR) ? "none" : ATL_RAIN_FALL_FLOOR
measurements["rain_shape"] = ATL_RAIN_SHAPE
measurements["rain_evaporation_number"] = ATL_RAIN_EVAPORATION_NUMBER
measurements["weno_relative_epsilon"] = ATL_WENO_RELATIVE_EPSILON
measurements["stage_rounding"] = ATL_STAGE_ROUNDING
measurements["stage_rounding_seed"] = Int(ATL_STAGE_ROUNDING_SEED)
measurements["radar_maximum_height"] = ATL_RADAR_MAXIMUM_HEIGHT
measurements["weno_epsilon"] = isempty(ATL_WENO_EPSILON) ? "default" : ATL_WENO_EPSILON
measurements["p3_controls"] = ATL_P3 ? [P3T_NAMES[i] for i in P3_ENABLED] : String[]
print_compile_options()
save_measurements()

# ATLANTIC_UNOPTIMIZED_HLO_DIR writes the traced, unoptimized MLIR of the cost and reverse pass and stops before
# compiling. Reactant ignores @code_hlo's optimize keyword when compile_options is given, so the dump uses
# the same options with optimization_passes = false.
unoptimized_hlo_dir = get(ENV, "ATLANTIC_UNOPTIMIZED_HLO_DIR", "")
if !isempty(unoptimized_hlo_dir)
    mkpath(unoptimized_hlo_dir)
    unoptimized_options = Reactant.CompileOptions(; optimization_passes = false,
                                                    raise = ATL_COMPILE_OPTIONS.raise,
                                                    raise_first = ATL_COMPILE_OPTIONS.raise_first,
                                                    sync = ATL_COMPILE_OPTIONS.sync,
                                                    excluded_passes = ATL_COMPILE_OPTIONS.excluded_passes)
    stage("unoptimized_hlo_cost")
    measurements["cost_unoptimized_hlo_s"] = @elapsed cost_module = @code_hlo compile_options = unoptimized_options cost(x, s, θ, simulation, initial, frozen)
    write(joinpath(unoptimized_hlo_dir, "cost.mlir"), string(cost_module))
    save_measurements()
    stage("unoptimized_hlo_gradient")
    measurements["gradient_unoptimized_hlo_s"] = @elapsed gradient_module = @code_hlo compile_options = unoptimized_options cost_and_gradient(gradient_arguments(x, s, θ, simulation)..., initial, frozen)
    write(joinpath(unoptimized_hlo_dir, "cost_and_gradient.mlir"), string(gradient_module))
    measurements["unoptimized_hlo_dir"] = abspath(unoptimized_hlo_dir)
    measurements["complete"] = true
    save_measurements()
    println("UNOPTIMIZED_HLO ", abspath(unoptimized_hlo_dir))
    exit(0)
end

# ATLANTIC_MLIR_DUMP_DIR writes the MLIR module before and after each of Reactant's pass pipelines for both
# compiles (Reactant.MLIR.IR.DUMP_MLIR_ALWAYS). The dumps slow the compile, so these timings are not benchmarks.
mlir_dump_dir = get(ENV, "ATLANTIC_MLIR_DUMP_DIR", "")
if !isempty(mlir_dump_dir)
    Reactant.MLIR.IR.DUMP_MLIR_DIR[] = mkpath(mlir_dump_dir)
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
    measurements["mlir_dumps"] = true
    measurements["mlir_dump_dir"] = abspath(mlir_dump_dir)
end

# Compile the same cost and reverse pass once. No IR dumps in these timings unless requested above.
# ATLANTIC_COMPILE_PROFILE_DIR runs each compile under Reactant's host profiler and records its split of
# compile time into Julia tracing, MLIR pass pipelines, and XLA compilation (microseconds). Off by default
# so benchmark timings stay comparable; the XSpace traces in <dir>/<name>/plugins/profile open in xprof/Perfetto.
compile_profile_dir = get(ENV, "ATLANTIC_COMPILE_PROFILE_DIR", "")
measurements["compile_profiler"] = !isempty(compile_profile_dir)

function profiled_compile(compile, name)
    isempty(compile_profile_dir) && return compile()
    trace_directory = mkpath(joinpath(compile_profile_dir, name))
    compiled, timings = Reactant.Profiler.profile_compile_timings(compile, trace_directory)
    measurements[name * "_profile"] = Dict("trace_directory" => abspath(trace_directory),
        "total_compile_us" => timings.total_compile_time_μs, "tracing_us" => timings.tracing_time_μs,
        "mlir_us" => timings.mlir_time_μs, "xla_us" => timings.xla_time_μs)
    println(name, " ", timings)
    return compiled
end

# ATLANTIC_ADJOINT_FRAMES=gradient, state or check saves slices of the state adjoint through the window, then stops.
adjoint_frames_mode = get(ENV, "ATLANTIC_ADJOINT_FRAMES", "")
if !isempty(adjoint_frames_mode)
    include("adjoint_frames.jl")
    adjoint_frames(adjoint_frames_mode, x, s, θ, simulation, initial, frozen, case, measurements, dirname(abspath(result_file)))
    measurements["complete"] = true
    save_measurements()
    exit(0)
end

stage("compile_cost")
measurements["cost_compile_s"] = @elapsed compiled_cost = profiled_compile("cost_compile") do
    @compile compile_options = ATL_COMPILE_OPTIONS cost(x, s, θ, simulation, initial, frozen)
end
save_measurements()
# ATLANTIC_PRIMAL_ONLY stops after the cost compile: a compile test, with no gradient or execution.
if get(ENV, "ATLANTIC_PRIMAL_ONLY", "false") == "true"
    measurements["primal_only"] = true
    measurements["complete"] = true
    save_measurements()
    println("PRIMAL_ONLY ", abspath(result_file))
    exit(0)
end

# ATLANTIC_SAVE_FINAL_STATE=<path> runs the compiled cost once and writes the final prognostic fields (Float64, in
# the window-state format build_case reads), then stops: a starting state for diagnostics later in the window.
final_state_file = get(ENV, "ATLANTIC_SAVE_FINAL_STATE", "")
if !isempty(final_state_file)
    stage("save_final_state")
    measurements["J"] = Float64(compiled_cost(x, s, θ, simulation, initial, frozen))
    fields = Dict(String(name) => Float64.(Array(interior(field))) for (name, field) in pairs(prognostic_fields(case.model)))
    serialize(final_state_file, (; time = Float64(Reactant.to_number(case.model.clock.time)), fields))
    measurements["final_state"] = abspath(final_state_file)
    measurements["final_state_sha256"] = bytes2hex(open(SHA.sha256, final_state_file))
    measurements["complete"] = true
    save_measurements()
    println("FINAL_STATE ", abspath(final_state_file), " ", measurements["final_state_sha256"])
    exit(0)
end

# ATLANTIC_PROBE_INITIAL compares cost changes with a saved starting-state adjoint and stops before the gradient compile.
probe_adjoint_file = get(ENV, "ATLANTIC_PROBE_INITIAL", "")
if !isempty(probe_adjoint_file)
    stage("probe_initial_state")
    include("initial_state_probe.jl")
    probe_initial_state(compiled_cost, x, s, θ, simulation, initial, frozen, probe_adjoint_file)
    measurements["complete"] = true
    save_measurements()
    exit(0)
end

# ATLANTIC_PROBE_SST compares SST responses across step sizes and perturbed starting states, and also stops there.
probe_sst_file = get(ENV, "ATLANTIC_PROBE_SST", "")
if !isempty(probe_sst_file)
    stage("probe_sst")
    include("sst_probe.jl")
    probe_sst(compiled_cost, x, s, θ, simulation, initial, frozen, probe_sst_file, joinpath(dirname(abspath(result_file)), "sst_probe.jls"))
    measurements["complete"] = true
    save_measurements()
    exit(0)
end

# ATLANTIC_CALIBRATION=p3, forcing, joint or evaluate fits the controls, or runs saved ones forward, then stops.
calibration_mode = get(ENV, "ATLANTIC_CALIBRATION", "")
if !isempty(calibration_mode)
    include("calibrate.jl")
    calibrate(calibration_mode, compiled_cost, x, s, θ, simulation, initial, frozen, case, model_start_h, measurements, dirname(abspath(result_file)))
    measurements["complete"] = true
    save_measurements()
    exit(0)
end

stage("compile_gradient")
measurements["gradient_compile_s"] = @elapsed compiled_gradient = profiled_compile("gradient_compile") do
    @compile compile_options = ATL_COMPILE_OPTIONS cost_and_gradient(gradient_arguments(x, s, θ, simulation)..., initial, frozen)
end
save_measurements()

if ATL_INITIAL_GRADIENT
    stage("initial_state_gradient")
    measurements["initial_gradient_compile_s"] = @elapsed compiled_state_gradient =
        @compile compile_options = ATL_COMPILE_OPTIONS cost_and_state_gradient(gradient_arguments(x, s, θ, simulation)...,
                                                                               initial, Enzyme.make_zero(initial), frozen)
    _, _, _, _, initial_adjoint = compiled_state_gradient(gradient_arguments(x, s, θ, simulation)...,
                                                          initial, Enzyme.make_zero(initial), frozen)
    # Interior cells only (halo 5); halo entries are overwritten by halo fills, so their adjoint is zero.
    adjoint_fields = Dict(String(name) => Float64.(Array(a)[6:end-5, 6:end-5, 6:end-5]) for (name, a) in pairs(initial_adjoint))
    state_fields = Dict(String(name) => Float64.(Array(a)[6:end-5, 6:end-5, 6:end-5]) for (name, a) in pairs(initial))
    initial_gradient_file = joinpath(dirname(abspath(result_file)), "initial_state_gradient.jls")
    serialize(initial_gradient_file, (; t0 = case.t0, adjoint = adjoint_fields, state = state_fields, z = case.z))
    measurements["initial_gradient_file"] = initial_gradient_file
    measurements["initial_gradient_norm_by_field"] = Dict(name => sqrt(sum(abs2, a)) for (name, a) in adjoint_fields)
    measurements["initial_gradient_nonfinite_by_field"] = Dict(name => count(!isfinite, a) for (name, a) in adjoint_fields)
    measurements["initial_gradient_max_level_by_field"] = Dict(name => Tuple(argmax(abs.(a)))[3] for (name, a) in adjoint_fields)
    save_measurements()
end

# sync=true in ATL_COMPILE_OPTIONS waits for execution; readbacks below are result I/O.

stage("first_execution")
measurements["cost_first_s"] = @elapsed J = compiled_cost(x, s, θ, simulation, initial, frozen)
# Save the cost before the gradient executes, so it survives a gradient that runs out of memory.
measurements["J"] = Float64(J)
save_measurements()
arguments = gradient_arguments(x, s, θ, simulation)
measurements["gradient_first_s"] = @elapsed (J_gradient, gx, gs, gθ) = compiled_gradient(arguments..., initial, frozen)
measurements["J_gradient"] = Float64(J_gradient)
measurements["primal_abs_difference"] = abs(Float64(J) - Float64(J_gradient))
measurements["finite_gradient"] = all(isfinite, Array(gx)) && all(isfinite, Array(gs)) && all(isfinite, Array(gθ))
measurements["gradient_norms"] = [sqrt(sum(abs2, Array(g))) for g in (gx, gs, gθ)]
# Where non-finite entries sit: per forcing control field and knot, per SST entry, per P3 control.
measurements["gradient_nonfinite"] = [count(!isfinite, Array(g)) for g in (gx, gs, gθ)]
forcing_gradient = reshape(Array(gx), Nz, Nknots, length(CONTROL_FIELDS))
measurements["forcing_gradient_nonfinite_by_field"] = Dict(String(name) => count(!isfinite, forcing_gradient[:, :, i])
                                                           for (i, name) in enumerate(keys(CONTROL_FIELDS)))
measurements["forcing_gradient_nonfinite_by_knot"] = [count(!isfinite, forcing_gradient[:, n, :]) for n in 1:Nknots]
measurements["forcing_gradient_nonfinite_by_level"] = [count(!isfinite, forcing_gradient[k, :, :]) for k in 1:Nz]
measurements["forcing_gradient_max_by_field"] = Dict(String(name) => maximum(abs, forcing_gradient[:, :, i])
                                                     for (i, name) in enumerate(keys(CONTROL_FIELDS)))
measurements["forcing_gradient_max_by_level"] = [maximum(abs, forcing_gradient[k, :, :]) for k in 1:Nz]
# The whole gradient, for entry-by-entry comparisons between runs.
gradient_file = joinpath(dirname(abspath(result_file)), "gradient.jls")
serialize(gradient_file, (; forcing = forcing_gradient, sst = Array(gs), p3 = Array(gθ), controls = keys(CONTROL_FIELDS), z = case.z))
measurements["gradient_file"] = gradient_file
measurements["sst_gradient"] = Array(gs)
measurements["p3_gradient"] = Array(gθ)
save_measurements()

# ATLANTIC_WARM_REPEATS (default 3) is the number of timed repeats; 0 skips them.
warm_repeats = parse(Int, get(ENV, "ATLANTIC_WARM_REPEATS", "3"))
stage("warm_execution")
measurements["cost_warm_s"] = [(@elapsed compiled_cost(x, s, θ, simulation, initial, frozen)) for _ in 1:warm_repeats]
measurements["gradient_warm_s"] = map(1:warm_repeats) do _
    arguments = gradient_arguments(x, s, θ, simulation)
    @elapsed compiled_gradient(arguments..., initial, frozen)
end
try
    statistics = Reactant.XLA.allocatorstats()
    measurements["peak_device_bytes"] = statistics.peak_bytes_in_use
catch exception
    measurements["allocator_stats_error"] = sprint(showerror, exception)
end
measurements["complete"] = true
save_measurements()
@printf "J = %.10g (gradient call: %.10g)\n" Float64(J) Float64(J_gradient)
@printf "COMPILE cost=%.1f s gradient=%.1f s\n" measurements["cost_compile_s"] measurements["gradient_compile_s"]
println("RESULT ", abspath(result_file))

if get(ENV, "ATLANTIC_CHECK_GRADIENT", "false") == "true"
    include("gradient_checks.jl")
    check_gradient(compiled_cost, x, s, θ, gx, gs, gθ, case, simulation, initial, frozen)
end

if get(ENV, "ATLANTIC_CHECK_DIRECTIONS", "false") == "true"
    include("gradient_checks.jl")
    measurements["directional_checks"] = check_gradient_directions(compiled_cost, x, s, θ, gx, gs, gθ, simulation, initial,
                                                                   ATL_INITIAL_GRADIENT ? initial_adjoint : nothing, frozen)
    save_measurements()
end
