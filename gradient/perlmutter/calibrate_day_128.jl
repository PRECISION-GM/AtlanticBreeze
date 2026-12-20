# Test the short-window gradient over the entire March 4 case from the sounding.
input, output = abspath.(ARGS)
include("common.jl")

"""
    forecast(x, s, θ, simulation, initial, frozen)

Run the case from `initial` with forcing increments `x` (T, q, w, ug, vg on every level and
time knot), SST knot increments `s` and warm-rain P3 log-multipliers `θ`, and
return the trajectory loss. `frozen` holds the reference values and the observation targets.
"""
function forecast(x, s, θ, simulation, initial, frozen)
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
    return model.clock.time, model.clock.iteration, device_loss(state.records, frozen.targets, frozen.radar_targets)
end

include("score.jl")
include("trials.jl")

nx = 128
dx = 100.0
print_compile_options()
stage("build")
case = build_case_on_device(input; nx, dx, window = 43260.0)
Δt = Float32(case.config["dt"])
@assert Δt == 1 && case.t0 == 0 && case.config["duration"] == case.window
@assert DateTime(case.config["epoch"]) == DateTime(2016, 3, 4, 11, 30)
@assert length(case.z) == 155 && length(P3_ENABLED) == 17
@assert length(case.handles.sst) == 14
objective = freeze_objective(case; Δt)
targets = dense_targets(objective.targets)
radar = (; values = map(Array, objective.radar_targets.values), masks = map(Array, objective.radar_targets.masks))
@assert all(any, radar.masks)
check_loss(targets, radar, objective.targets)
println("MASK_COUNTS ", objective.targets.info.counts, " radar=", map(count, radar.masks))

# Score 721 one-minute records through 23:31. The last radar dwell needs another 20 seconds.
stop_time = case.window + last(RADAR_OFFSETS)
simulation = Simulation(case.model; Δt, stop_time, verbose = false,
    automatic_differentiation = AutomaticDifferentiation(checkpointing = Reactant.Binomial(2)))
simulation.callbacks[:case] = Callback(CaseState(case.handles, objective.constants, objective.records), IterationInterval(1))
initial = map(f -> copy(parent(f)), prognostic_fields(case.model))
frozen = (; references = case.references, targets = map(Reactant.to_rarray, targets),
             radar_targets = objective.radar_targets, shape = (155, 14), interior_z = 6:160,
             Δt, t0 = case.t0, p3_enabled = P3_ENABLED)
times = Array(case.handles.times)

@assert length(objective.records.L) == 721 && stop_time == 43280
@assert all(f -> eltype(parent(f)) == Float32, prognostic_fields(case.model))
x, s, θ = map(Reactant.to_rarray, (zeros(Float32,10850), zeros(Float32,14), zeros(Float32,17)))
timings = Dict{String, Any}("nx" => nx, "dx" => dx, "steps" => Int(stop_time), "checkpointing" => "Binomial(2)")
save_times() = save_toml(joinpath(output, "timings.toml"), timings)
stage("compile_forecast")
timings["compile_s"] = @elapsed compiled_cost = @compile compile_options = ATL_COMPILE_OPTIONS forecast(x, s, θ, simulation, initial, frozen)
save_times()

# One baseline and one direction per arm, followed by repeats of improvements.
# Try the other sign only if the original sign failed and the measured runtime allows.
g = deserialize(ENV["ATL_DIRECTION"])
timings["direction_source"] = basename(ENV["ATL_DIRECTION"])
timings["evaluation"] = "43280 s from sounding, seven observation terms"
timings["gradient_is_full_trajectory"] = false
timings["source_profile_knots"] = findall(j -> !iszero(view(reshape(g.gradients[1],155,14,5),:,j,:)), 1:14)
timings["source_sst_knots"] = findall(!iszero, g.gradients[2])
save_times()
println("SOURCE_GRADIENT ", timings)
stage("full_trajectory_baseline_and_trials")
results = calibrate_from_gradient(compiled_cost, simulation, initial, frozen, objective, case, g, output; full_day = true)
timings["forward_peak_bytes"] = Reactant.XLA.allocatorstats().peak_bytes_in_use
timings["baseline"] = results["baseline"]
timings["complete"] = true
save_times()
stage("calibration_complete")
