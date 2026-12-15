# ENA trajectory loss and its gradients with respect to profile forcing, SST, and warm-rain P3.
# Reactant compiles run! and manages its time-loop checkpointing automatically.
#
# julia +1.13.5 -O0 --project=<env> atlantic_breeze_gradient_test.jl <input> [nx=128] [budget=12] [minutes=90]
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
    p3t_set_warm_rain!(h.multipliers, θ, frozen.p3_enabled)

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

function cost_and_gradient(x, s, θ, simulation, initial, frozen)
    mode = Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal)
    result = Enzyme.gradient(mode, cost, x, s, θ, simulation, Enzyme.Const(initial), Enzyme.Const(frozen))
    return result.val, result.derivs[1], result.derivs[2], result.derivs[3]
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
    "compile_pass_set" => ATL_PASS_SET, "mlir_dumps" => false)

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
spec = minutes < 90 ? SpecV21(; width_h = min(5, minutes / 2) / 60) : SpecV21()
measurements["objective_setup_s"] = @elapsed objective = freeze_objective(case; Δt, spec)
ρ = reshape(Array(interior(case.model.dynamics.reference_state.density, 1, 1, :)), 1, 1, :)
cloud = Array(interior(case.model.microphysical_fields.ρqᶜˡ)) ./ ρ
measurements["cloudy_cells"] = count(>(1e-5), cloud)
measurements["cloudy_cells"] > 0 || error("expected cloudy initial state")
simulation = Simulation(case.model; Δt, stop_time = case.t0 + case.window + last(RADAR_OFFSETS), verbose = false,
    automatic_differentiation = AutomaticDifferentiation(checkpointing = Reactant.Binomial(budget)))
simulation.callbacks[:case] = Callback(CaseState(case.handles, objective.constants, objective.records), IterationInterval(1))

initial = map(f -> copy(parent(f)), prognostic_fields(case.model))
Nz = length(case.z)
Nknots = size(parent(case.handles.series.T), 4)
# Constants for differentiation: observations, reference controls, and indexing, not checkpoints.
frozen = (; references = case.references, targets = objective.targets, radar_targets = objective.radar_targets,
    shape = (Nz, Nknots), interior_z = 6:Nz + 5, Δt, t0 = case.t0, p3_enabled = P3_ENABLED)
x = Reactant.to_rarray(zeros(length(CONTROL_FIELDS) * Nz * Nknots))
s = Reactant.to_rarray(zeros(length(case.handles.sst)))
θ = Reactant.to_rarray(zeros(length(P3_ENABLED)))
measurements["nz"] = Nz
measurements["dt_s"] = Δt
measurements["time_steps"] = round(Int, (case.window + last(RADAR_OFFSETS)) / Δt)
measurements["forcing_knots"] = Nknots
measurements["p3_controls"] = [P3T_NAMES[i] for i in P3_ENABLED]
print_compile_options()
save_measurements()

# Compile the same cost and reverse pass once. No IR dumps or profiler in these timings.

stage("compile_cost")
measurements["cost_compile_s"] = @elapsed compiled_cost = @compile compile_options = ATL_COMPILE_OPTIONS cost(x, s, θ, simulation, initial, frozen)
save_measurements()
stage("compile_gradient")
measurements["gradient_compile_s"] = @elapsed compiled_gradient = @compile compile_options = ATL_COMPILE_OPTIONS cost_and_gradient(x, s, θ, simulation, initial, frozen)
save_measurements()

# sync=true in ATL_COMPILE_OPTIONS waits for execution; readbacks below are result I/O.

stage("first_execution")
measurements["cost_first_s"] = @elapsed J = compiled_cost(x, s, θ, simulation, initial, frozen)
measurements["gradient_first_s"] = @elapsed (J_gradient, gx, gs, gθ) = compiled_gradient(x, s, θ, simulation, initial, frozen)
measurements["J"] = Float64(J)
measurements["J_gradient"] = Float64(J_gradient)
measurements["primal_abs_difference"] = abs(Float64(J) - Float64(J_gradient))
measurements["finite_gradient"] = all(isfinite, Array(gx)) && all(isfinite, Array(gs)) && all(isfinite, Array(gθ))
measurements["gradient_norms"] = [sqrt(sum(abs2, Array(g))) for g in (gx, gs, gθ)]
save_measurements()

stage("warm_execution")
measurements["cost_warm_s"] = [(@elapsed compiled_cost(x, s, θ, simulation, initial, frozen)) for _ in 1:3]
measurements["gradient_warm_s"] = [(@elapsed compiled_gradient(x, s, θ, simulation, initial, frozen)) for _ in 1:3]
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
