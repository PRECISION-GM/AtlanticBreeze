# Cost and gradient of the ENA trajectory objective with respect to the forcing profiles, the
# SST knots and warm-rain P3 parameters, following Oceananigans' single_column_parameter_estimation.jl.
# Reactant compiles the whole run; Reactant checkpoints the time-step loop.
#
#   julia +1.12.7 -O0 --project=<env> gradient.jl [input dir] [nx = 128] [checkpoint budget = 12]

include("cost.jl")

input = get(ARGS, 1, expanduser("~/AtlanticBreeze-data/interval-v2"))
nx = parse(Int, get(ARGS, 2, "128"))
budget = parse(Int, get(ARGS, 3, "12"))
state_file = WINDOW_STATE_128
state_sha256 = WINDOW_STATE_128_SHA256

println("JL_OPT_LEVEL=", Base.JLOptions().opt_level)
println("P3_CONTROLS warm_rain ", join((P3T_NAMES[i] for i in P3_ENABLED), ", "))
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
            shape = (Nz, Nt), interior_z = 6:Nz + 5, Δt, t0 = case.t0, p3_enabled = P3_ENABLED)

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
