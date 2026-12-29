# ATLANTIC_PROBE_INITIAL=<initial_state_gradient.jls>: one-sided cost changes when single parts of the starting state
# are perturbed, against the change predicted by the saved starting-state adjoint. Needs only the compiled cost.
#
# A probe is (field, cells, steps). Cells are interior indices; a Colon covers the whole horizontal level.
# Cloud water in clear air can only be increased, so its steps are positive only.
using Serialization

const INITIAL_PROBES = ((:ρqᶜˡ, (:, :, 112), (1e-9, 1e-8, 1e-7)),
                        (:ρqᶜˡ, (:, :, 100), (1e-8, 1e-7)),
                        (:ρqᵛ, (6, 16, 49), (1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5, 1e-4, -1e-4)),
                        (:ρθ, (6, 16, 49), (1e-4, -1e-4, 1e-3, -1e-3, 1e-2, -1e-2, 1e-1, -1e-1)),
                        (:ρqᵛ, (1, 1, 47), (1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5, 1e-4, -1e-4)),
                        (:ρθ, (1, 1, 47), (1e-4, -1e-4, 1e-3, -1e-3, 1e-2, -1e-2, 1e-1, -1e-1)))

function probe_initial_state(compiled_cost, x, s, θ, simulation, initial, frozen, adjoint_file; halo = 5)
    adjoint = deserialize(adjoint_file).adjoint
    J₀ = Float64(compiled_cost(x, s, θ, simulation, initial, frozen))
    @printf "PROBE_BASE J=%.10g repeat=%.10g\n" J₀ Float64(compiled_cost(x, s, θ, simulation, initial, frozen))
    for (name, cells, steps) in INITIAL_PROBES
        value = Array(initial[name])
        interior_value = view(value, map(n -> halo+1:n-halo, size(value))...)
        original = copy(interior_value[cells...])
        predicted_slope = sum(adjoint[String(name)][cells...])
        for δ in steps
            interior_value[cells...] = original .+ eltype(value)(δ)
            applied = sum(Float64.(interior_value[cells...]) .- Float64.(original)) / length(original)
            perturbed = merge(initial, NamedTuple{(name,)}((Reactant.to_rarray(copy(value)),)))
            ΔJ = Float64(compiled_cost(x, s, θ, simulation, perturbed, frozen)) - J₀
            @printf "PROBE %-6s %-14s step=%+.3e ΔJ=%+.5e slope=%+.5e adjoint=%+.5e\n" name string(cells) applied ΔJ ΔJ / applied predicted_slope
            flush(stdout)
        end
        interior_value[cells...] = original
    end
    return nothing
end
