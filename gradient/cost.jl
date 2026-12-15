# Shared case setup and cost definitions for gradient.jl and test_small.jl.
# Loading this file defines the objective; it does not run the simulation.

const OBSOP = joinpath(@__DIR__, "observations")
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
const OBS_FILE = get(ENV, "ATLANTIC_OBS_FILE", "/shared/greg_aeolus_earth/AtlanticBreeze-observed-20261203/20160304_obs.cdf")
const RADAR_TARGETS = get(ENV, "ATLANTIC_RADAR_TARGETS", "/shared/greg_aeolus_earth/compile-src/obsop-12h/v2/targets_radar.jls")
const RADAR_V3 = joinpath(@__DIR__, "radar")
const RADAR_TABLE = get(ENV, "ATLANTIC_RADAR_TABLE", "/shared/greg_aeolus_earth/compile-src/codex-radar-validation-20261211/v3/table.jls")
const WINDOW_STATE_128 = get(ENV, "ATLANTIC_WINDOW_STATE", "/shared/greg_aeolus_earth/AtlanticBreeze-restored-ic-20261212/window_state_n128_4fe67da.jls")
const WINDOW_STATE_128_SHA256 = "0ea44d22145dcff382f974b5e12c6be41c2e2ad29cd51af87182470e2dabfeb5"

using Enzyme, Reactant, Printf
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
