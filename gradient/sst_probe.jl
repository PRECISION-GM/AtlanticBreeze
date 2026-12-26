# ATLANTIC_PROBE_SST=<gradient.jls>: central cost differences along one fixed SST direction (the normalized SST
# gradient in that file), from the case's starting state and from copies with small random noise in ρθ. Members that
# agree at a step size show a systematic response; members that scatter show a property of single trajectories.
# Every evaluation also saves its cost blocks and per-minute records. Needs only the compiled cost.
using Random, Serialization

const SST_PROBE_NOISE = 1e-3          # kg K/m³, about 30 ulp of ρθ in single precision
const SST_PROBE_MEMBERS = 5
const SST_PROBE_STEPS = (0.03, 0.1, 0.3, 1.0)         # K, unperturbed starting state
const SST_PROBE_MEMBER_STEPS = (0.1, 1.0)             # K, perturbed starting states

function probe_sst(compiled_cost, x, s, θ, simulation, initial, frozen, gradient_file, output_file; halo = 5)
    g = deserialize(gradient_file).sst
    direction = g ./ sqrt(sum(abs2, g))
    s₀ = Array(s)
    records = simulation.callbacks[:case].func.records
    evaluations = []

    function evaluate(member, state, δ)
        J = Float64(compiled_cost(x, Reactant.to_rarray(s₀ .+ δ .* direction), θ, simulation, state, frozen))
        series = map(name -> Array(getproperty(records, name)), (; L = :L, D = :D, PWV = :PWV, base = :base, top = :top,
                                                                   clear = :clear, V = :V, W = :W, Z = :Z))
        push!(evaluations, (; member, δ, J, series))
        serialize(output_file, (; direction, evaluations))
        return J
    end

    for member in 0:SST_PROBE_MEMBERS
        state = initial
        if member > 0
            value = Array(initial.ρθ)
            interior_value = view(value, map(n -> halo+1:n-halo, size(value))...)
            interior_value .+= eltype(value).(SST_PROBE_NOISE .* randn(Xoshiro(member), size(interior_value)...))
            state = merge(initial, (; ρθ = Reactant.to_rarray(value)))
        end
        J₀ = evaluate(member, state, 0.0)
        for ε in (member == 0 ? SST_PROBE_STEPS : SST_PROBE_MEMBER_STEPS)
            Jp = evaluate(member, state, ε)
            Jm = evaluate(member, state, -ε)
            @printf "PROBE_SST member=%d ε=%.3g J=%.8g ΔJ+=%+.5e ΔJ-=%+.5e slope=%.5f\n" member ε J₀ Jp - J₀ Jm - J₀ (Jp - Jm) / 2ε
            flush(stdout)
        end
    end
    return nothing
end
