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
    measurements["fd"] = Dict{String, Any}[]
    for (which, i, g, εs) in checks
        for ε in εs
            d = fd(which, i, ε)
            note = g[i] == 0 && d == 0 ? " UNINFORMATIVE (0/0)" : ""
            @printf "FD %s[%d] ε=%.3g AD=%.6g FD=%.6g rel=%.3g%s\n" which i ε g[i] d abs(g[i] - d) / max(abs(d), eps()) note
            push!(measurements["fd"], Dict("control" => string(which), "index" => i,
                 "epsilon" => ε, "AD" => g[i], "FD" => d))
            save_measurements()
        end
    end
    return nothing
end
