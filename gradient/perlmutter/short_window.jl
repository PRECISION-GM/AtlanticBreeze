# The derivative and short-window line search share a 10-minute cloudy trajectory.
script_start = time_ns()
input, output = abspath.(ARGS)
include("common.jl")
const WINDOW_STATE_128 = get(ENV, "ATLANTIC_WINDOW_STATE", joinpath(input, "cloudy128.jls"))
const WINDOW_STATE_128_SHA256 = get(ENV, "ATLANTIC_WINDOW_STATE_SHA256",
    "0ea44d22145dcff382f974b5e12c6be41c2e2ad29cd51af87182470e2dabfeb5")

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

nx = 128
budget = 2
minutes = 10
dx = 100.0
result_file = joinpath(output, "timing.toml")
measurements = Dict{String, Any}("julia_version" => string(VERSION), "opt_level" => Base.JLOptions().opt_level,
    "breeze_version" => string(pkgversion(Breeze)), "oceananigans_version" => string(pkgversion(Oceananigans)),
    "nx" => nx, "dx_m" => dx, "domain_side_m" => nx * dx, "minutes" => minutes,
    "checkpoint_budget" => budget, "loss_window" => minutes < 90 ? "short diagnostic" : "MA30",
    "package_load_s" => (time_ns() - script_start) / 1e9,
    "state_file" => WINDOW_STATE_128, "state_sha256" => WINDOW_STATE_128_SHA256,
    "compile_pass_set" => ATL_PASS_SET, "mlir_dumps" => false)

# Write each completed stage so a later compile or execution failure retains earlier timings.
function save_measurements()
    mkpath(dirname(abspath(result_file)))
    open(result_file * ".tmp", "w") do io
        TOML.print(io, measurements; sorted = true)
    end
    mv(result_file * ".tmp", result_file; force = true)
    flush(stdout)
    flush(stderr)
end

stage("build")
measurements["build_s"] = @elapsed case = build_case_on_device(input; nx, dx,
    state_file = WINDOW_STATE_128, state_sha256 = WINDOW_STATE_128_SHA256, window = 60.0 * minutes)
Δt = Float32(case.config["dt"])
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
x = Reactant.to_rarray(zeros(Float32, length(CONTROL_FIELDS) * Nz * Nknots))
s = Reactant.to_rarray(zeros(Float32, length(case.handles.sst)))
θ = Reactant.to_rarray(zeros(Float32, length(P3_ENABLED)))
measurements["nz"] = Nz
measurements["dt_s"] = Δt
measurements["time_steps"] = round(Int, (case.window + last(RADAR_OFFSETS)) / Δt)
measurements["forcing_knots"] = Nknots
measurements["p3_controls"] = [P3T_NAMES[i] for i in P3_ENABLED]
print_compile_options()
save_measurements()

# Compile the same cost and reverse pass once. The launcher can enable XLA buffer dumps.

@assert ATL_COMPILE_OPTIONS.sync
@assert Nz == 155 && nx == 128 && length(P3_ENABLED) == 17
@assert measurements["time_steps"] == 620
measurements["reactant_version"] = string(pkgversion(Reactant))
measurements["checkpointing"] = "Binomial"
measurements["sync"] = true
measurements["memory_fraction"] = get(ENV, "XLA_REACTANT_GPU_MEM_FRACTION", "default")

function record_peak!(key)
    try
        measurements[key] = Reactant.XLA.allocatorstats().peak_bytes_in_use
    catch exception
        measurements["allocator_stats_error"] = sprint(showerror, exception)
    end
    save_measurements()
end

include("memory_stats.jl")
@assert budget == 2 && Nknots == 14
model_precision = Dict(string(k) => string(eltype(parent(f))) for (k, f) in pairs(prognostic_fields(case.model)))
forcing_precision = Dict(string(k) => string(eltype(parent(f))) for (k, f) in pairs(case.handles.series))
measurements["field_types"] = model_precision
measurements["forcing_types"] = forcing_precision
measurements["control_types"] = [string(eltype(a)) for a in (x, s, θ, case.handles.multipliers)]
measurements["grid_type"] = string(eltype(case.model.grid))
measurements["loss_records_type"] = string(eltype(objective.records.L))
measurements["rk_checkpointing"] = "Binomial(2)"
measurements["device_capacity_bytes"] = parse(Int, ENV["ATL_DEVICE_BYTES"])
measurements["xla_dump_enabled"] = occursin("--xla_dump_to", get(ENV, "XLA_FLAGS", ""))
save_measurements()
println("PRECISION ", model_precision, " ", forcing_precision, " ", measurements["control_types"])
@assert eltype(cloud) == Float32 && all(isfinite, cloud)
@assert all(x -> occursin("Float32",x), values(model_precision))
@assert all(x -> occursin("Float32",x), values(forcing_precision))
@assert all(x -> occursin("Float32",x), measurements["control_types"])
stage("compile_cost")
measurements["cost_compile_s"] = @elapsed compiled_cost = @compile compile_options = ATL_COMPILE_OPTIONS cost(x, s, θ, simulation, initial, frozen)
save_measurements()

# Persist the matched forward measurement even when the reverse program cannot fit.
measurements["cost_plan"] = report_plan(compiled_cost, "cost")
save_measurements()
