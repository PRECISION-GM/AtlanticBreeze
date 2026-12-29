# Optional coordinate finite differences, after compilation and timing.
# Result transfers are outside stepping, at the I/O boundary.

function check_gradient(compiled_cost, x, s, θ, gx, gs, gθ, case, simulation, initial, frozen)
    # Central differences inside the window: forcing T and q at a boundary-layer level (~500 m) at the
    # forcing knot after t0 (the window lies between it and the previous knot), that SST knot, and P3
    # autoconversion. 0/0 is reported as uninformative, not as agreement.
    Nz, Nt = frozen.shape
    gx, gs, gθ = Array(gx), Array(gs), Array(gθ)
    times = Array(case.handles.times)
    knot = findfirst(>(case.t0), times)
    level = argmin(abs.(case.z .- 500))
    i_T = (knot - 1) * Nz + level
    i_q = Nz * Nt + i_T
    function fd(which, i, ε)
        xp, sp, θp = Array(x), Array(s), Array(θ)
        xm, sm, θm = copy(xp), copy(sp), copy(θp)
        target_p, target_m = which === :x ? (xp, xm) : which === :s ? (sp, sm) : (θp, θm)
        target_p[i] += ε
        target_m[i] -= ε
        Jp = compiled_cost(Reactant.to_rarray(xp), Reactant.to_rarray(sp), Reactant.to_rarray(θp), simulation, initial, frozen)
        Jm = compiled_cost(Reactant.to_rarray(xm), Reactant.to_rarray(sm), Reactant.to_rarray(θm), simulation, initial, frozen)
        return (Float64(Jp) - Float64(Jm)) / 2ε
    end
    checks = ((:x, i_T, gx, (1e-6, 1e-7)),                       # T forcing (K/s)
              (:x, i_q, gx, (1e-9, 1e-10)),                      # q forcing (kg/kg/s)
              (:s, knot, gs, (0.05, 0.0125)),                    # SST knot (K)
              (:θ, findfirst(==(p3t_index("autoconversion_coefficient")), P3_ENABLED), gθ, (0.01, 0.003)))
    for (which, i, g, εs) in checks
        for ε in εs
            d = fd(which, i, ε)
            note = g[i] == 0 && d == 0 ? " UNINFORMATIVE (0/0)" : ""
            @printf "FD %s[%d] ε=%.3g AD=%.6g FD=%.6g rel=%.3g%s\n" which i ε g[i] d abs(g[i] - d) / max(abs(d), eps()) note
            flush(stdout)
        end
    end
    return nothing
end

# ATLANTIC_CHECK_DIRECTIONS: central differences along the gradient itself, one control field at a time, and along the
# starting-state adjoint when it was computed. The step is chosen from the change it should make in the cost, so the
# signal stays above the single-precision noise in J (~1e-4) that hides one-entry perturbations. A correct gradient
# gives FD = AD = |g| in each direction; a spurious component in g makes FD smaller than AD.
function check_gradient_directions(compiled_cost, x, s, θ, gx, gs, gθ, simulation, initial, dinitial, frozen;
                                   cost_changes = (0.1, 0.03, 0.01))
    Nz, Nt = frozen.shape
    results = Dict{String, Any}()

    function compare(name, g, perturbed_cost)
        gradient_norm = sqrt(sum(abs2, g))
        (isfinite(gradient_norm) && gradient_norm > 0) || return nothing
        direction = g ./ gradient_norm
        for ΔJ in cost_changes
            ε = ΔJ / gradient_norm
            FD = (perturbed_cost(ε .* direction) - perturbed_cost(-ε .* direction)) / 2ε
            results[name * " dJ=" * string(ΔJ)] = [gradient_norm, FD]
            @printf "FD_DIRECTION %-8s ΔJ=%.3g ε=%.3g AD=%.6g FD=%.6g FD/AD=%.4f\n" name ΔJ ε gradient_norm FD FD / gradient_norm
            flush(stdout)
        end
        return nothing
    end

    x₀, s₀, θ₀ = Array(x), Array(s), Array(θ)
    controls_cost(xp, sp, θp) = Float64(compiled_cost(Reactant.to_rarray(xp), Reactant.to_rarray(sp), Reactant.to_rarray(θp),
                                                      simulation, initial, frozen))
    for (i, name) in enumerate(keys(CONTROL_FIELDS))
        entries = (i - 1) * Nz * Nt + 1:i * Nz * Nt
        compare(String(name), Array(gx)[entries], δ -> begin
            xp = copy(x₀)
            xp[entries] .+= δ
            controls_cost(xp, s₀, θ₀)
        end)
    end
    compare("sst", Array(gs), δ -> controls_cost(x₀, s₀ .+ δ, θ₀))
    compare("p3", Array(gθ), δ -> controls_cost(x₀, s₀, θ₀ .+ δ))

    # Condensate is skipped: most cells hold none, so a two-sided step would make it negative.
    dinitial === nothing && return results
    for name in (:ρu, :ρv, :ρw, :ρθ, :ρqᵛ)
        value = Array(initial[name])
        compare("initial " * String(name), Float64.(Array(dinitial[name])), δ -> begin
            perturbed = merge(initial, NamedTuple{(name,)}((Reactant.to_rarray(eltype(value).(value .+ δ)),)))
            Float64(compiled_cost(x, s, θ, simulation, perturbed, frozen))
        end)
    end
    return results
end
