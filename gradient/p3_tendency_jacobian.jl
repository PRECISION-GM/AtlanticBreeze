# Per-cell Jacobian of P3's fused microphysics tendencies at the restored window state.
#
# Written to find where non-finite P3 gradients start. This diagnostic differentiates one evaluation of P3's
# tendencies, outside the LES time loop: the state update (without the radiation solve) and P3's tendency kernel,
# with no advection, forcing, or time stepping. P3 acts cell by cell, so one reverse pass per tendency field gives
# each cell's derivatives of that tendency with respect to every prognostic field. The report lists the largest
# per-step gains Δt |∂G/∂x| and the cloud and rain state of the cells where they occur.
#
# Non-finite derivatives are then traced to their source: every cell with a non-finite tendency derivative is listed
# with its state, and the same reverse pass is run on each of P3's instantaneous process rates (P3ProcessRates, the
# rates before the tendency kernel's implicit relaxation and Patankar limiting). A rate whose derivative is
# non-finite in the same cells is where the NaN starts; if every rate stays finite there, it starts in the limiting
# or relaxation that turns the rates into tendencies.
#
# julia +1.13.5 -O0 --project=<env> p3_tendency_jacobian.jl <input> [nx=16]

const OBSOP = joinpath(@__DIR__, "observations")
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
const WINDOW_STATE = ENV["ATLANTIC_WINDOW_STATE"]
const WINDOW_STATE_SHA256 = ENV["ATLANTIC_WINDOW_STATE_SHA256"]

using Enzyme, Reactant, Printf, Dates, TOML
using Oceananigans.Fields: interior
using Oceananigans.AbstractOperations: KernelFunctionOperation
import Adapt
using Oceananigans: prognostic_fields
include("case.jl")
include("compile_options.jl")
ATL_P3 || error("the tendency Jacobian is for P3 (ATLANTIC_MICROPHYSICS=p3)")

const AM = Breeze.AtmosphereModels
const P3P = Breeze.Microphysics.PredictedParticleProperties

VERSION == v"1.13.5" || error("Use Julia 1.13.5 for this driver")
Base.JLOptions().opt_level == 0 || error("Use -O0 for Reactant")
input = ARGS[1]
nx = parse(Int, get(ARGS, 2, "16"))
dx = parse(Float64, get(ENV, "ATLANTIC_DX", "800"))
result_file = get(ENV, "ATLANTIC_TIMING_FILE", "p3_tendency_jacobian.toml")

case = build_case_on_device(input; nx, dx, state_file = WINDOW_STATE, state_sha256 = WINDOW_STATE_SHA256, window = 60.0)
model = case.model
Δt = case.config["dt"]
tendency_names = keys(P3P.p3_tendency_fields(model.timestepper.Gⁿ, model.microphysics))
input_names = keys(prognostic_fields(model))
println("P3 tendencies: ", join(tendency_names, ", "))
println("prognostic inputs: ", join(input_names, ", "))

"""
    weighted_tendency_sum(state, weights, model)

Set the prognostic fields to `state`, update the diagnostic state without solving radiation, evaluate P3's
tendencies alone, and return Σₒ weights[o] Σ G_o over the interior.
"""
function weighted_tendency_sum(state, weights, model)
    for (field, value) in zip(prognostic_fields(model), state)
        parent(field) .= value
    end
    AM.update_state_between_radiation_solves!(model; compute_tendencies = false)
    tendencies = P3P.p3_tendency_fields(model.timestepper.Gⁿ, model.microphysics)
    for G in tendencies
        fill!(parent(G), 0)
    end
    AM.compute_microphysical_tendencies!(model)
    total = zero(eltype(weights))
    for (o, G) in enumerate(tendencies)
        total += CUDA.@allowscalar(weights[o]) * sum(interior(G))
    end
    return total
end

function tendency_gradient(state, dstate, weights, model, dmodel)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), weighted_tendency_sum, Enzyme.Active,
                    Enzyme.Duplicated(state, dstate), Enzyme.Const(weights), Enzyme.Duplicated(model, dmodel))
    return dstate
end

# Σᵣ weights[r] · rate r of P3ProcessRates at each cell, from the same inputs as Breeze's P3ProcessRateKernelFunction.
struct WeightedP3Rates{K, W}
    rates :: K
    weights :: W
end

Adapt.adapt_structure(to, w::WeightedP3Rates) = WeightedP3Rates(Adapt.adapt(to, w.rates), Adapt.adapt(to, w.weights))

const RATE_NAMES = fieldnames(P3P.P3ProcessRates)

@inline function (w::WeightedP3Rates)(i, j, k, grid)
    kernel = w.rates
    p3 = kernel.microphysics
    constants = kernel.thermodynamic_constants
    inputs = P3P.p3_grid_process_inputs(i, j, k, grid, p3, kernel.microphysical_fields, kernel.formulation,
                                        kernel.dynamics, constants, kernel.density, kernel.velocities)
    statistics = P3P.subgrid_supersaturation_statistics(i, j, k, grid, p3.condensation, kernel.condensation_fields)
    rates = P3P.compute_p3_process_rates(p3, inputs.ρ, inputs.ℳ, inputs.𝒰, constants, inputs.properties,
                                         inputs.surface_temperature, inputs.temperature_tendency,
                                         inputs.pressure_tendency, statistics)
    return weighted_sum(rates, w.weights)
end

# Unrolled at compile time: an ntuple over the 49 rates lowers to a loop whose reverse pass Enzyme cannot cache
# ("WhileOp does not have known iteration count for cache removal").
@generated function weighted_sum(rates, weights)
    # Chained two-argument additions: a 49-argument `+` takes the varargs path, which allocates in a GPU kernel.
    terms = [:(@inbounds(weights[$r]) * getfield(rates, $r)) for r in 1:fieldcount(rates)]
    return foldl((a, b) -> :($a + $b), terms)
end

function weighted_rate_sum(state, weights, model, scratch)
    for (field, value) in zip(prognostic_fields(model), state)
        parent(field) .= value
    end
    AM.update_state_between_radiation_solves!(model; compute_tendencies = false)
    rates = P3P.P3ProcessRate(model, model.microphysics, (:condensation,)).kernel_function
    set!(scratch, KernelFunctionOperation{Center, Center, Center}(WeightedP3Rates(rates, weights), model.grid))
    return sum(interior(scratch))
end

function rate_gradient(state, dstate, weights, model, dmodel, scratch, dscratch)
    Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), weighted_rate_sum, Enzyme.Active,
                    Enzyme.Duplicated(state, dstate), Enzyme.Const(weights), Enzyme.Duplicated(model, dmodel),
                    Enzyme.Duplicated(scratch, dscratch))
    return dstate
end

function rate_at(state, weights, model, scratch)
    weighted_rate_sum(state, weights, model, scratch)
    return copy(parent(scratch))
end

# The tendencies and temperature at the state, for scales and for describing the cells.
function tendencies_at(state, model)
    weighted_tendency_sum(state, Reactant.to_rarray(zeros(length(tendency_names))), model)
    G = P3P.p3_tendency_fields(model.timestepper.Gⁿ, model.microphysics)
    return map(g -> copy(parent(g)), G), copy(parent(model.temperature))
end

state = map(f -> copy(parent(f)), prognostic_fields(model))
weights = Reactant.to_rarray(zeros(length(tendency_names)))
measurements = Dict{String, Any}("nx" => nx, "dx_m" => dx, "dt_s" => Δt, "state_file" => WINDOW_STATE,
                                 "tendencies" => collect(String.(tendency_names)),
                                 "inputs" => collect(String.(input_names)))
print_compile_options()

measurements["forward_compile_s"] = @elapsed compiled_tendencies = @compile compile_options = ATL_COMPILE_OPTIONS tendencies_at(state, model)
measurements["gradient_compile_s"] = @elapsed compiled_gradient = @compile compile_options = ATL_COMPILE_OPTIONS tendency_gradient(state, Enzyme.make_zero(state), weights, model, Enzyme.make_zero(model))
@printf "COMPILE forward=%.1f s gradient=%.1f s\n" measurements["forward_compile_s"] measurements["gradient_compile_s"]

halo = 5
cells(a) = a[halo+1:end-halo, halo+1:end-halo, halo+1:end-halo]
G, T = compiled_tendencies(state, model)
G = map(g -> cells(Array(g)), G)
T = cells(Array(T))
X = map(x -> cells(Array(x)), state)
ρ = reshape(Array(interior(case.model.dynamics.reference_state.density, 1, 1, :)), 1, 1, :)
scale(a) = max(maximum(abs, a), floatmin(Float64))
input_scale = map(scale, X)
measurements["tendency_nonfinite"] = Dict(String(n) => count(!isfinite, G[n]) for n in tendency_names)

# State of a cell, as specific contents (kg/kg) and numbers (1/kg) where the field exists.
function describe(I)
    entries = ["T=" * @sprintf("%.2f", T[I])]
    for name in (:ρqᵛ, :ρqᶜˡ, :ρnᶜˡ, :ρqʳ, :ρnʳ, :ρqⁱ, :ρnⁱ, :ρqᶠ, :ρbᶠ, :ρqʷⁱ, :ρnᵃ)
        name in input_names && push!(entries, @sprintf("%s=%.3g", String(name)[3:end], X[name][I] / ρ[1, 1, I[3]]))
    end
    return join(entries, " ")
end

rows = []
nonfinite_cells = Dict{Tuple{Symbol, Symbol}, Vector{CartesianIndex{3}}}()
for (o, output) in enumerate(tendency_names)
    w = zeros(length(tendency_names))
    w[o] = 1
    weights_o = Reactant.to_rarray(w)
    dstate = compiled_gradient(state, Enzyme.make_zero(state), weights_o, model, Enzyme.make_zero(model))
    for input in input_names
        J = cells(Array(getproperty(dstate, input)))
        nonfinite = count(!isfinite, J)
        nonfinite > 0 && (nonfinite_cells[(output, input)] = findall(!isfinite, J))
        finiteJ = ifelse.(isfinite.(J), abs.(J), 0.0)
        # Unitless per-step gain: Δt |∂G_o/∂x_i| scaled by the domain's largest |x_i| over the largest |x_o|
        # (the output's own prognostic field), so mass and number fields compare.
        output_scale = output in input_names ? input_scale[output] : scale(G[output]) * Δt
        gain = Δt .* finiteJ .* input_scale[input] ./ output_scale
        value, I = findmax(gain)
        push!(rows, (; output, input, gain = value, raw = finiteJ[I], nonfinite,
                       above1 = count(>(1), gain), above_1e3 = count(>(1e3), gain), cell = Tuple(I), state = describe(I)))
    end
    println("done ", output)
    flush(stdout)
end

sort!(rows; by = r -> -r.gain)
println("\nLargest per-step gains Δt |∂G_o/∂x_i| · scale_i / scale_o (cells with gain > 1, > 1e3; non-finite entries)")
for r in rows[1:min(40, end)]
    @printf "%-6s <- %-6s gain %.3g  raw %.3g  >1: %d  >1e3: %d  nonfinite: %d  cell %s  %s\n" r.output r.input r.gain r.raw r.above1 r.above_1e3 r.nonfinite r.cell r.state
end
# Every cell with a non-finite tendency derivative, with the pairs it appears in.
bad_cells = sort(unique(vcat(collect(values(nonfinite_cells))...)))
println("\nCells with non-finite tendency derivatives: ", length(bad_cells))
for I in bad_cells
    pairs = [string(o, "<-", i) for ((o, i), cs) in nonfinite_cells if I in cs]
    println("  cell ", Tuple(I), "  ", describe(I), "  pairs: ", join(sort(pairs), " "))
end
measurements["nonfinite_tendency_cells"] = [Dict("cell" => collect(Tuple(I)), "state" => describe(I),
    "pairs" => sort([string(o, "<-", i) for ((o, i), cs) in nonfinite_cells if I in cs])) for I in bad_cells]

# The same reverse pass on each instantaneous process rate.
scratch = CenterField(model.grid)
rate_weights = Reactant.to_rarray(zeros(length(RATE_NAMES)))
measurements["rate_forward_compile_s"] = @elapsed compiled_rate = @compile compile_options = ATL_COMPILE_OPTIONS rate_at(state, rate_weights, model, scratch)
measurements["rate_gradient_compile_s"] = @elapsed compiled_rate_gradient = @compile compile_options = ATL_COMPILE_OPTIONS rate_gradient(state, Enzyme.make_zero(state), rate_weights, model, Enzyme.make_zero(model), scratch, Enzyme.make_zero(scratch))
@printf "COMPILE rate forward=%.1f s rate gradient=%.1f s\n" measurements["rate_forward_compile_s"] measurements["rate_gradient_compile_s"]

println("\nProcess rates: value at each listed cell, and inputs whose derivative is non-finite (count over the domain)")
rate_rows = []
for (r, rate) in enumerate(RATE_NAMES)
    w = zeros(length(RATE_NAMES))
    w[r] = 1
    weights_r = Reactant.to_rarray(w)
    value = cells(Array(compiled_rate(state, weights_r, model, scratch)))
    dstate = compiled_rate_gradient(state, Enzyme.make_zero(state), weights_r, model, Enzyme.make_zero(model),
                                    scratch, Enzyme.make_zero(scratch))
    bad_inputs = String[]
    rate_bad_cells = CartesianIndex{3}[]
    largest = 0.0
    for input in input_names
        J = cells(Array(getproperty(dstate, input)))
        n = count(!isfinite, J)
        n > 0 && push!(bad_inputs, string(input, "(", n, ")"))
        append!(rate_bad_cells, findall(!isfinite, J))
        largest = max(largest, maximum(x -> isfinite(x) ? abs(x) : 0.0, J))
    end
    rate_bad_cells = sort(unique(rate_bad_cells))
    shared = count(in(bad_cells), rate_bad_cells)
    @printf "%-28s value nonfinite %d  max|∂| %.3g  non-finite ∂ in %d cells (%d shared with tendencies): %s\n" rate count(!isfinite, value) largest length(rate_bad_cells) shared join(bad_inputs, " ")
    for I in rate_bad_cells[1:min(5, end)]
        @printf "      cell %s  rate %.4g  %s\n" Tuple(I) value[I] describe(I)
    end
    push!(rate_rows, Dict("rate" => String(rate), "value_nonfinite" => count(!isfinite, value), "max_abs_derivative" => largest,
                          "nonfinite_derivative_cells" => length(rate_bad_cells), "shared_with_tendencies" => shared,
                          "nonfinite_inputs" => bad_inputs,
                          "cells" => [collect(Tuple(I)) for I in rate_bad_cells[1:min(20, end)]]))
    flush(stdout)
end
measurements["rates"] = rate_rows

measurements["rows"] = [Dict("output" => String(r.output), "input" => String(r.input), "gain" => r.gain, "raw" => r.raw,
                             "nonfinite" => r.nonfinite, "above1" => r.above1, "above_1e3" => r.above_1e3,
                             "cell" => collect(r.cell), "state" => r.state) for r in rows]
open(result_file, "w") do io
    TOML.print(io, measurements; sorted = true)
end
println("RESULT ", abspath(result_file))
