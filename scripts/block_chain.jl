# Differentiate a sequence of short atmospheric simulations with respect to forcing inputs.
# Each block uses the same compiled program. Checkpoints carry prognostic fields, radiation
# fluxes, and (for split-explicit dynamics) the previous Runge–Kutta tendencies between blocks.
# The reverse pass propagates their adjoints and accumulates the forcing gradient.
#
# This is an engineering validation with a linear objective built from LWP and a rain transect.
# It does not compute the 90-minute observation loss. The three checks are:
#   P1: native checkpoint/restart agreement;
#   P2: compiled/native agreement from the same checkpoint;
#   P3: chained automatic differentiation against directional finite differences.
# Required paths: ATLANTIC_INPUT, ATLANTIC_STATE, ATLANTIC_OUTPUT.
# ATLANTIC_BLOCK and ATLANTIC_BLOCKS set the steps per block and number of blocks.

include("block_chain_setup.jl")
x0 = zeros(number_of_controls)
J0, native_checkpoints, native_records = native_chain(x0)
note("native chain"; J0, carried = results["carried"])
# ATLANTIC_PROBE_RADINIT=true (native only): rerun the native chain with the traced (Reactant) radiation
# schedule — no radiation update at iteration 0, stage 1 — and compare per field with the normal native
# chain. Tests whether the compiled block-1 mismatch (18199/18304) is the skipped initialization solve.
if get(ENV, "ATLANTIC_PROBE_RADINIT", "false") == "true"
    # Only after the window IC is prepared (native_ic! keeps its initialization solve).
    const TRACED_SCHEDULE = Ref(false)
    @eval Breeze.AtmosphereModels radiation_update_due(schedule, clock, model) =
        $TRACED_SCHEDULE[] ? (clock.iteration > 0 && clock.stage == 2 && schedule(model)) :
        ((clock.iteration == 0 && clock.stage == 1) || (clock.iteration > 0 && clock.stage == 2 && schedule(model)))
    function traced_chain(x)
        native_ic!(native_model)
        TRACED_SCHEDULE[] = true
        ckpt = [snapshot(native_model)]
        recs = []
        for b = 1:nb
            G = NamedTuple{keys(Gn(native_model))}(Tuple(on_n(ckpt[end].G[n]) for n in keys(Gn(native_model))))
            L, R = block_primal(native_model, G, on_n(x), native_block_inputs(b), dt)
            push!(recs, (L, Array(R)))
            push!(ckpt, snapshot(native_model))
        end
        TRACED_SCHEDULE[] = false
        return 0.0, ckpt, recs
    end
    J_traced, traced_checkpoints, traced_records = Base.invokelatest(traced_chain, x0)
    for b = 1:nb
        c = compare_checkpoints(traced_checkpoints[b+1], native_checkpoints[b+1])
        results["PROBE_RADINIT_block$(b)"] = Dict("state_worst_rel" => c.worst_state, "tendency_worst_rel" => c.worst_tendency,
            "lwp_rel" => abs(traced_records[b][1] - native_records[b][1]) / abs(native_records[b][1]),
            "state_by_field" => c.state_differences, "tendency_by_field" => c.tendency_differences)
        println("PROBE_RADINIT block $b traced-schedule vs native: ", summary_line(c))
        for (k, v) in sort(collect(merge(c.state_differences, Dict("Gⁿ " * k => v for (k, v) in c.tendency_differences))); by = last, rev = true)[1:8]
            println("  ", rpad(k, 40), " ", v)
        end
    end
    save()
    println("PROBE_RADINIT_DONE")
    exit()
end
# ATLANTIC_PROBE_FRESH1=true (native only): load the block-1 checkpoint (carried state only) into a FRESH
# native model, enter block 1 as block_core! does, and list every storage array that differs from the
# native chain's model at the same point; then run block 1 and compare with the native block-1 checkpoint.
# Tests whether the compiled block-1 mismatch (18199: ρnᵃ, ρnᶜˡ) is state the checkpoint does not carry.
function array_leaves!(out, x, path, seen, depth)
    depth > 12 && return out
    if x isa Union{Array{<:Number},CUDA.CuArray{<:Number}}
        out[path] = x
        return out
    end
    (isbitstype(typeof(x)) || x isa Union{Module,Function,DataType,String,Symbol} ||
     x isa Oceananigans.Grids.AbstractGrid) && return out
    id = objectid(x)
    id in seen && return out
    push!(seen, id)
    if x isa Union{Tuple,NamedTuple}
        for (k, v) in pairs(x)
            array_leaves!(out, v, "$path[$k]", seen, depth + 1)
        end
    else
        for f in fieldnames(typeof(x))
            isdefined(x, f) && array_leaves!(out, getfield(x, f), "$path.$f", seen, depth + 1)
        end
    end
    return out
end
function differing_arrays(a, b)
    out = Dict{String,Float64}()
    for (k, x) in a
        haskey(b, k) && size(b[k]) == size(x) || continue
        y = b[k]
        d = maximum(abs.(Array(x) .- Array(y)); init = 0.0) / max(maximum(abs.(Array(y)); init = 0.0), eps())
        (d > 1e-14 || isnan(d)) && (out[k] = d)
    end
    return out
end
if get(ENV, "ATLANTIC_PROBE_FRESH1", "false") == "true"
    raw(m) = Dict(k => Array(v) for (k, v) in array_leaves!(Dict{String,Any}(), m, "model", Set{UInt}(), 0))
    inputs1 = native_block_inputs(1)
    G1 = is_split(native_model) ? NamedTuple{keys(Gn(native_model))}(Tuple(on_n(native_checkpoints[1].G[n]) for n in keys(Gn(native_model)))) : NamedTuple()
    native_ic!(native_model)
    before_native = raw(native_model)
    set_inputs!(native_model, on_n(x0), inputs1.ci); enter_block!(native_model, dt)
    entered_native = raw(native_model)
    fresh = make(GPU()).model
    load!(fresh, native_checkpoints[1], put_native!)
    before_fresh = raw(fresh)
    set_inputs!(fresh, on_n(x0), inputs1.ci); enter_block!(fresh, dt)
    entered_fresh = raw(fresh)
    for (label, a, b) in (("before_entry", before_fresh, before_native), ("after_entry", entered_fresh, entered_native))
        d = differing_arrays(a, b)
        results["PROBE_FRESH1_$(label)"] = d
        println("PROBE_FRESH1 $label: $(length(d)) arrays differ")
        for (k, v) in sort(collect(d); by = last, rev = true)[1:min(end, 60)]
            println("  ", rpad(k, 90), " ", v)
        end
    end
    fresh2 = make(GPU()).model
    load!(fresh2, native_checkpoints[1], put_native!)
    block_primal(fresh2, G1, on_n(x0), native_block_inputs(1), dt)
    c = compare_checkpoints(snapshot(fresh2), native_checkpoints[2])
    results["PROBE_FRESH1_block1"] = Dict("state_by_field" => c.state_differences, "tendency_by_field" => c.tendency_differences)
    println("PROBE_FRESH1 block 1 fresh-loaded vs native: ", summary_line(c))
    save()
    println("PROBE_FRESH1_DONE")
    exit()
end
# ATLANTIC_PROBE_ITER0=true (split, native only): repeat the native chain with the iteration-0 repeat of
# `prepare_acoustic_first_time_step!` inside `time_step!` suppressed (the Reactant method is a no-op), and
# compare per field with the normal native chain. Overwrites the generic method for this process only.
if get(ENV, "ATLANTIC_PROBE_ITER0", "false") == "true" && is_split(native_model)
    @eval Breeze.TimeSteppers function OceananigansTimeSteppers.maybe_prepare_first_time_step!(model::CompressibleAcousticModel, Δt, callbacks)
        isfinite(model.clock.last_stage_Δt) || prepare_acoustic_first_time_step!(model, Δt, callbacks)
        return nothing
    end
    J_single, single_checkpoints, single_records = Base.invokelatest(native_chain, x0)
    for b = 1:nb
        c = compare_checkpoints(single_checkpoints[b+1], native_checkpoints[b+1])
        results["PROBE_ITER0_block$(b)"] = Dict("state_worst_rel" => c.worst_state, "tendency_worst_rel" => c.worst_tendency,
            "lwp_rel" => abs(single_records[b][1] - native_records[b][1]) / abs(native_records[b][1]),
            "state_by_field" => c.state_differences, "tendency_by_field" => c.tendency_differences)
        println("PROBE_ITER0 block $b single-prepare vs native: ", summary_line(c))
    end
    results["PROBE_ITER0_J"] = [J_single, J0]
    save()
    println("PROBE_ITER0_DONE")
    exit()
end
if "P1" in phases
    # Same native model reloaded from its own checkpoints: tests checkpoint/load completeness, not a
    # fresh-model restart (that evidence is block_restart_check.jl with ATLANTIC_FRESH=true).
    J1, restarted_checkpoints, _ = native_chain(x0; restart = true)
    results["P1_J_continuous"] = J0
    results["P1_J_restarted"] = J1
    for b = 1:nb
        comparison = compare_checkpoints(restarted_checkpoints[b+1], native_checkpoints[b+1])
        results["P1_block$(b)"] = Dict(
            "state_worst_rel" => comparison.worst_state,
            "tendency_worst_rel" => comparison.worst_tendency,
            "finite" => comparison.all_finite,
        )
        println("PHASE P1 block $b native restarted vs continuous: ", summary_line(comparison))
    end
    save()
    println("PHASE P1 native continuous vs restarted: J $J0 vs $J1")
end
fd = Dict{String,Any}()
if "P3" in phases
    for f in fields_in, ε in parse.(Float64, split(get(ENV, "ATLANTIC_FD_EPS", "1,0.3"), ","))
        v = direction(f)
        Jp, _, _ = native_chain(x0 .+ ε .* v)
        Jm, _, _ = native_chain(x0 .- ε .* v)
        fd["$f:$ε"] = (Jp - Jm) / 2ε
        note("native FD"; f, ε, slope = fd["$f:$ε"])
    end
    results["P3_fd"] = fd
    save()
end
get(ENV, "ATLANTIC_SKIP_REACTANT", "false") == "true" &&
    (println("BLOCK_CHAIN_NATIVE_DONE"); exit())

include("block_chain_reactant.jl")
load!(reactant_model, native_checkpoints[1], put_r!)
if "P2" in phases
    pc = @elapsed cprimal = with_large_stack(
        () -> Reactant.@compile compile_options=opts block_primal(
            reactant_model,
            reactant_tendencies,
            reactant_controls,
            reactant_block_inputs(1),
            dt,
        )
    )
    results["primal_compile_s"] = pc
    save()
    note("compiled block primal"; pc)
    # ATLANTIC_P2_ORDER (e.g. "1,1,2"): blocks in execution order; a repeated block is stored as
    # P2_block<b>_run<k>. Repeating block 1 after a first execution tests whether the compiled cold-start
    # mismatch depends on scratch (non-carried) arrays left by construction rather than on the checkpoint.
    p2_order = parse.(Int, split(get(ENV, "ATLANTIC_P2_ORDER", join(1:nb, ",")), ","))
    p2_seen = Dict{Int,Int}()
    for b in p2_order
        p2_seen[b] = get(p2_seen, b, 0) + 1
        p2_key = p2_seen[b] == 1 ? "P2_block$(b)" : "P2_block$(b)_run$(p2_seen[b])"
        load!(reactant_model, native_checkpoints[b], put_r!)
        is_split(reactant_model) && foreach(
            n -> put_r!(reactant_tendencies[n], native_checkpoints[b].G[n]),
            keys(reactant_tendencies),
        )
        tb = @elapsed (L, R) = cprimal(
            reactant_model,
            reactant_tendencies,
            reactant_controls,
            reactant_block_inputs(b),
            dt,
        )
        rel = abs(Float64(L) - native_records[b][1]) / max(abs(native_records[b][1]), eps())
        relR =
            maximum(abs.(Array(R) .- native_records[b][2])) /
            max(maximum(abs.(native_records[b][2])), eps())
        comparison = compare_checkpoints(snapshot(reactant_model), native_checkpoints[b+1])
        results[p2_key] = Dict(
            "lwp_rel" => rel,
            "rain_rel" => relR,
            "state_worst_rel" => comparison.worst_state,
            "tendency_worst_rel" => comparison.worst_tendency,
            "finite" => comparison.all_finite && isfinite(Float64(L)) && all(isfinite, Array(R)),
            "state_by_field" => comparison.state_differences,
            "tendency_by_field" => comparison.tendency_differences,
            "exec_s" => tb,
        )
        save()
        println("PHASE P2 $p2_key compiled vs native (reloaded checkpoint): lwp_rel=$rel rain_rel=$relR ",
                summary_line(comparison), " exec_s=$tb")
    end

    # Continuously chained compiled trajectory: load the window checkpoint once, then let the compiled
    # block carry its own state (and, for split dynamics, its own Gⁿ) from block to block, with no native
    # reloads, and compare every block end with the native chain.
    load!(reactant_model, native_checkpoints[1], put_r!)
    is_split(reactant_model) &&
        foreach(n -> put_r!(reactant_tendencies[n], native_checkpoints[1].G[n]), keys(reactant_tendencies))
    for b = 1:nb
        if b > 1 && is_split(reactant_model)
            compiled_state = snapshot(reactant_model)
            foreach(n -> put_r!(reactant_tendencies[n], compiled_state.G[n]), keys(reactant_tendencies))
        end
        (L, R) = cprimal(reactant_model, reactant_tendencies, reactant_controls, reactant_block_inputs(b), dt)
        comparison = compare_checkpoints(snapshot(reactant_model), native_checkpoints[b+1])
        lwp_relative = abs(Float64(L) - native_records[b][1]) / max(abs(native_records[b][1]), eps())
        rain = Array(R)
        rain_relative = maximum(abs.(rain .- native_records[b][2])) / max(maximum(abs.(native_records[b][2])), eps())
        results["P2_continuous_block$(b)"] = Dict(
            "lwp_rel" => lwp_relative,
            "rain_rel" => rain_relative,
            "state_worst_rel" => comparison.worst_state,
            "tendency_worst_rel" => comparison.worst_tendency,
            "finite" => comparison.all_finite && isfinite(Float64(L)) && all(isfinite, rain),
        )
        save()
        println("PHASE P2c block $b compiled continuous chain vs native: lwp_rel=$lwp_relative rain_rel=$rain_relative ",
                summary_line(comparison))
    end
end

# Gate before the reverse compilation. The VJP is compiled only if every compiled block (reloaded and
# continuously chained) is finite — carried state, Gⁿ, the LWP record and every rain-transect element —
# and agrees with the native chain to within
#   ATLANTIC_PARITY_TOL (default 1e-8) for carried state and Gⁿ (field-wise maximum norm, compare_checkpoints), and
#   ATLANTIC_RECORD_TOL (default 1e-8) for the records that seed the objective: |ΔLWP| / |LWP| and
#   max |Δrain| / max |rain| over the transect (Codex 07:20: state agreement alone does not qualify objective parity).
# ATLANTIC_FORCE_VJP=true compiles anyway and labels the reverse results as compile-only diagnostics.
parity_tolerance = parse(Float64, get(ENV, "ATLANTIC_PARITY_TOL", "1e-8"))
record_tolerance = parse(Float64, get(ENV, "ATLANTIC_RECORD_TOL", "1e-8"))
parity_entries = [v for (k, v) in results if startswith(k, "P2_block") || startswith(k, "P2_continuous_block")]
parity_passed =
    !isempty(parity_entries) && all(
        e["finite"] && e["state_worst_rel"] <= parity_tolerance && e["tendency_worst_rel"] <= parity_tolerance &&
        e["lwp_rel"] <= record_tolerance && e["rain_rel"] <= record_tolerance
        for e in parity_entries
    )
force_vjp = get(ENV, "ATLANTIC_FORCE_VJP", "false") == "true"
results["parity_tolerance"] = parity_tolerance
results["record_tolerance"] = record_tolerance
results["parity_gate_passed"] = parity_passed
results["reverse_scope"] = parity_passed ? "validated-primal" : (force_vjp ? "compile-only diagnostics (parity gate failed)" : "skipped (parity gate failed)")
save()
println("PHASE GATE parity_passed=$parity_passed tolerance=$parity_tolerance reverse_scope=$(results["reverse_scope"])")
if "P3" in phases && !parity_passed && !force_vjp
    println("BLOCK_CHAIN_DONE (reverse skipped: parity gate failed)")
    exit()
end
if "P3" in phases
    model_adjoint = Enzyme.make_zero(reactant_model)
    tendency_adjoint =
        is_split(reactant_model) ? map(g -> on_r(zeros(size(parent(g)))), reactant_tendencies) :
        NamedTuple()
    vc = @elapsed cvjp = with_large_stack(
        () -> Reactant.@compile compile_options=opts vjp!(
            reactant_model,
            model_adjoint,
            reactant_tendencies,
            tendency_adjoint,
            reactant_controls,
            control_adjoint,
            reactant_block_inputs(1, 1.0, aD[1]),
            λ0,
            dt,
        )
    )
    results["vjp_compile_s"] = vc
    save()
    note("compiled block VJP"; vc)
    forcing_gradient = zeros(number_of_controls)
    global λ = λ0   # explicit global: a top-level loop assignment is a new local in non-interactive runs (19859)
    for b = nb:-1:1
        global λ
        load!(reactant_model, native_checkpoints[b], put_r!)
        is_split(reactant_model) && foreach(
            n -> put_r!(reactant_tendencies[n], native_checkpoints[b].G[n]),
            keys(reactant_tendencies),
        )
        tv = @elapsed cvjp(
            reactant_model,
            model_adjoint,
            reactant_tendencies,
            tendency_adjoint,
            reactant_controls,
            control_adjoint,
            reactant_block_inputs(b, aL[b], aD[b]),
            λ,
            dt,
        )
        forcing_gradient .+= Array(control_adjoint)
        λ = (;
            state = NamedTuple{keys(carried(reactant_model))}(
                Tuple(on_r(Array(interior(f))) for f in values(carried(model_adjoint))),
            ),
            G = is_split(reactant_model) ?
                NamedTuple{keys(tendency_adjoint)}(
                Tuple(on_r(Array(parent(g))) for g in values(tendency_adjoint)),
            ) : NamedTuple(),
        )
        results["P3_vjp_exec_block$(b)_s"] = tv
    end
    cmp = Dict{String,Any}()
    for (k, s) in fd
        f = split(k, ":")[1]
        ad = sum(forcing_gradient .* direction(f))
        cmp[k] = Dict("fd" => s, "ad" => ad, "rel" => abs(ad - s) / max(abs(s), abs(ad), eps()))
        println("PHASE P3 $k fd=$s ad=$ad rel=$(cmp[k]["rel"])")
    end
    results["P3_fd_vs_ad"] = cmp
    results["gradient_finite_nonzero"] =
        all(isfinite, forcing_gradient) && any(!iszero, forcing_gradient)
    save()
    serialize(
        joinpath(output, "block_chain_gradient.jls"),
        (;
            g = forcing_gradient,
            fields = fields_in,
            z = zc,
            knots = ftimes[active],
            units = INPUT_UNITS,
        ),
    )
end
println("BLOCK_CHAIN_DONE")
