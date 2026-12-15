# Cost and gradient of the ENA trajectory objective with respect to the forcing profiles, the
# SST knots and the P3 parameters, following Oceananigans' single_column_parameter_estimation.jl.
# Reactant compiles the whole run; Reactant checkpoints the time-step loop.
#
#   julia +1.12.7 -O0 --project=<env> gradient.jl [input dir] [nx = 128] [checkpoint budget = 12]

const OBSOP = joinpath(@__DIR__, "observations")
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
const OBS_FILE = get(ENV, "ATLANTIC_OBS_FILE", "/shared/greg_aeolus_earth/AtlanticBreeze-observed-20261203/20160304_obs.cdf")
const RADAR_TARGETS = get(ENV, "ATLANTIC_RADAR_TARGETS", "/shared/greg_aeolus_earth/compile-src/obsop-12h/v2/targets_radar.jls")
const RADAR_V3 = joinpath(@__DIR__, "radar")
const RADAR_TABLE = get(ENV, "ATLANTIC_RADAR_TABLE", "/shared/greg_aeolus_earth/compile-src/codex-radar-validation-20261211/v3/table.jls")
const WINDOW_STATE_128 = get(ENV, "ATLANTIC_WINDOW_STATE", "/shared/greg_aeolus_earth/AtlanticBreeze-restored-ic-20261212/window_state_n128_4fe67da.jls")
const WINDOW_STATE_128_SHA256 = "0ea44d22145dcff382f974b5e12c6be41c2e2ad29cd51af87182470e2dabfeb5"
const P3FULL2_MASK_JOINT = "11111111111111111111100001111110"      # P3FULL2_PIN.env (cand-1212-arms3c)

using Enzyme, Reactant, Printf
using Oceananigans.Simulations: AutomaticDifferentiation
using Oceananigans.Fields: interior
using Oceananigans: prognostic_fields
include("case.jl")
include("objective.jl")
include("p3_tables.jl")
include("compile_options.jl")

# P3 coordinates: every coordinate the registry enables in its joint mode (joint fall-speed scale,
# not the four amplitudes; the activation-threshold gate held). The fall-law exponents and transition
# diameters change the rain tables, which `cost` regenerates on the device (p3_tables.jl).
const P3_ENABLED = findall(p3t_enabled_mask(:joint))
join(Int.(p3t_enabled_mask(:joint))) == P3FULL2_MASK_JOINT || error("P3 joint mask differs from P3FULL2_PIN.env")

"""
    cost(x, s, θ, simulation, initial, frozen)

Run the case from `initial` with forcing increments `x` (T, q, w, ug, vg on every level and
time knot), SST knot increments `s` and P3 log-multipliers `θ` on the enabled coordinates, and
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
    view(h.multipliers, frozen.p3_enabled) .= exp.(θ)
    law = h.multipliers[frozen.fall_law]
    # p3f2_law reads single traced elements; they lower to device dynamic slices, but Reactant's scalar-indexing
    # assertion fires at trace time (verified standalone: runtime-repro/table-ad-v2, job 30065).
    view(h.multipliers, P3T_N + 1:P3T_LEAF_N) .= CUDA.@allowscalar rain_table_increments(law, frozen.rain_quadrature)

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

function main(input, nx, budget; state_file = WINDOW_STATE_128, state_sha256 = WINDOW_STATE_128_SHA256)
    println("JL_OPT_LEVEL=", Base.JLOptions().opt_level)
    case = build_case_on_device(input; nx, state_file, state_sha256)
    Δt = case.config["dt"]
    objective = freeze_objective(case; Δt)

    simulation = Simulation(case.model; Δt, stop_time = case.t0 + case.window + last(RADAR_OFFSETS), verbose = false,
                            automatic_differentiation = AutomaticDifferentiation(checkpointing = Reactant.Binomial(budget)))
    simulation.callbacks[:case] = Callback(CaseState(case.handles, objective.constants, objective.records), IterationInterval(1))

    initial = map(f -> copy(parent(f)), prognostic_fields(case.model))
    Nz = length(case.z)
    Nt = size(parent(case.handles.series.T), 4)
    frozen = (; references = case.references, targets = objective.targets, radar_targets = objective.radar_targets,
                shape = (Nz, Nt), interior_z = 6:Nz + 5, Δt, t0 = case.t0, p3_enabled = P3_ENABLED,
                fall_law = collect(P3F2_LAW_IDX), rain_quadrature = rain_table_quadrature())

    x = Reactant.to_rarray(zeros(length(CONTROL_FIELDS) * Nz * Nt))
    s = Reactant.to_rarray(zeros(length(case.handles.sst)))
    θ = Reactant.to_rarray(zeros(length(P3_ENABLED)))

    print_compile_options()
    compiled_cost = @compile compile_options = ATL_COMPILE_OPTIONS cost(x, s, θ, simulation, initial, frozen)
    compiled_cost_and_gradient = @compile compile_options = ATL_COMPILE_OPTIONS cost_and_gradient(x, s, θ, simulation, initial, frozen)

    J = compiled_cost(x, s, θ, simulation, initial, frozen)
    J₂, gx, gs, gθ = compiled_cost_and_gradient(x, s, θ, simulation, initial, frozen)
    @printf "J = %.10g (gradient call: %.10g)\n" Float64(J) Float64(J₂)
    @printf "|gx| = %.4g, |gs| = %.4g, |gθ| = %.4g\n" sqrt(sum(abs2, Array(gx))) sqrt(sum(abs2, Array(gs))) sqrt(sum(abs2, Array(gθ)))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(get(ARGS, 1, expanduser("~/AtlanticBreeze-data/interval-v2")),
         parse(Int, get(ARGS, 2, "128")),
         parse(Int, get(ARGS, 3, "12")))
end
