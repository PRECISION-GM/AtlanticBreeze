# Staged (host-checkpointed) block VJP for the anelastic SSP-RK3 model at B = 1.
#
# 23747 (128², B = 1) needed 445.53 GiB of device memory for the monolithic one-step VJP, with an XLA
# rematerialization floor of 320 GiB. The 23942 n8 buffer report (1.27 GiB, ≈ ×256 at 128²) showed the tape
# spread over thousands of field-sized values. Here the step is split at the calls of Breeze's
# SSPRungeKutta3 `time_step!` (src/TimeSteppers/ssp_runge_kutta_3.jl, same order and arguments) into
# separately compiled pieces (23991, 7 pieces: largest 481 MiB at n8 vs 1.27 GiB monolithic; the pieces
# containing update_state! dominated, so it is split further here):
#   E0  set_inputs!, step-1 boundary values, initialize!, last_Δt (enter_block!, anelastic)
#   U   update_state!(compute_tendencies = true) as Ua (moisture fix, densities, halos, auxiliaries,
#       boundary conditions), Ur (radiation; 24179: Ua at stage 2, with the radiation update, was the largest
#       piece, 276 MiB vs 170 MiB at stages 1/3), Uf (forcings, advection state), Tm (momentum tendencies), Tt
#       (thermodynamic and moisture tendencies), Ts1/Ts2 (scalar tendencies, two halves), Tr (microphysical
#       and dynamics tendencies, tracer specific→density)
#   Et  step-1 boundary values of the stepping loop (B = 1), maybe_prepare_first_time_step!
#   S1a store_initial_state!, flux-bc and closure tendencies, substep α¹, pressure correction, tick c¹Δt; U
#   S2a / S3a likewise (S3a: corrected tick to tⁿ⁺¹, step_closure_prognostics!); U after each
#   S3t microphysics_model_update!, step_lagrangian_particles!, and the block objective (block_seeded's sum)
# Forward: the piece-entry state (every device array and number reachable from the model) is snapshotted
# on the host. Reverse: each piece's VJP runs from its restored entry state with the model shadow holding
# the cotangent of the piece's output memory (Enzyme in-place semantics), leaving the cotangent of its
# input memory; control cotangents accumulate in dx. The last piece's VJP zeroes the shadow and dx first,
# as vjp! does. Device peak is then the largest piece's tape, not the whole step's.
#
# Differences from the monolithic block (checked by the STG phase, not assumed): the B = 1 stepping loop is
# not a traced loop, and tⁿ⁺¹ = (step-start clock time) + Δt is passed in as a recorded host value
# (inp.tn) instead of being carried inside one trace. The clock stage is a plain Int baked in at trace
# time, so it is set to each piece's traced value before every trace and execution.

using Oceananigans.TimeSteppers: tick_stage!, compute_flux_bc_tendencies!, step_lagrangian_particles!,
    maybe_prepare_first_time_step!
using Oceananigans.TurbulenceClosures: step_closure_prognostics!
using Oceananigans.Utils: time_difference_seconds
const BTS = Breeze.TimeSteppers
const BAM = Breeze.AtmosphereModels

(B == 1 && !is_split(reactant_model)) || error("staged VJP is implemented for anelastic SSP RK3 at B = 1 only")

# update_state! (Breeze src/AtmosphereModels/update_atmosphere_model_state.jl, callbacks empty) and its
# compute_tendencies!, split into pieces. Defined inside Breeze.AtmosphereModels so that every name resolves
# exactly as in Breeze's own methods; the bodies are Breeze's, in the same order.
Core.eval(BAM, quote
    function stg_us_aux!(model)
        fix_negative_moisture!(model)
        compute_total_density!(model)
        tracer_density_to_specific!(model)
        Oceananigans.Models.update_model_field_time_series!(model, model.clock)
        fill_halo_regions!(prognostic_fields(model), boundary_condition_args(model)..., async=true)
        compute_auxiliary_variables!(model)
        update_boundary_conditions!(prognostic_fields(model), model)
        return nothing
    end
    stg_us_rad!(model) = (update_radiation!(model.radiation, model); nothing)
    function stg_us_forc!(model)
        compute_forcings!(model)
        update_advection!(model.advection, model)
        return nothing
    end
    stg_tend_mom!(model) = (compute_momentum_tendencies!(model, fields(model)); nothing)
    function stg_tend_args(model)
        model_fields = fields(model)
        tendency_args(advecting_velocities) = (model.dynamics, model.formulation, model.thermodynamic_constants,
            specific_prognostic_moisture(model), advecting_velocities, model.microphysics, model.microphysical_fields,
            model.closure, model.closure_fields, model.clock, model_fields)
        advecting_velocities = transport_velocities(model)
        return tendency_args, advecting_velocities, tendency_args(advecting_velocities)
    end
    function stg_tend_thermo_moist!(model)
        grid = model.grid; arch = grid.architecture
        tendency_args, advecting_velocities, common_args = stg_tend_args(model)
        compute_thermodynamic_tendency!(model, tendency_args(thermodynamic_transport_velocities(model)),
                                        advecting_velocities.w)
        moist_name = moisture_prognostic_name(model.microphysics)
        ρq_args = (specific_prognostic_moisture(model), Val(2), Val(moist_name), model.forcing[moist_name],
            model.advection[moist_name], common_args...)
        Gρqᵛᵉ = getproperty(model.timestepper.Gⁿ, moist_name)
        launch!(arch, grid, :xyz, compute_scalar_tendency!, Gρqᵛᵉ, grid, ρq_args)
        return nothing
    end
    stg_scalars(model) = merge(NamedTuple(name => model.microphysical_fields[specific_field_name(name)]
        for name in prognostic_field_names(model.microphysics)), model.tracers)
    function stg_tend_scalars!(model, ::Val{lo}, ::Val{hi}) where {lo, hi}
        grid = model.grid; arch = grid.architecture
        _, _, common_args = stg_tend_args(model)
        scalars = stg_scalars(model)
        for (i, name) in enumerate(keys(scalars))
            lo <= i <= hi || continue
            ρc = scalars[name]
            scalar_args = (ρc, Val(i + 2), Val(name), model.forcing[name], model.advection[name], common_args...)
            Gρc = getproperty(model.timestepper.Gⁿ, name)
            launch!(arch, grid, :xyz, compute_scalar_tendency!, Gρc, grid, scalar_args)
        end
        return nothing
    end
    function stg_tend_rest!(model)
        compute_microphysical_tendencies!(model)
        compute_dynamics_tendency!(model)
        tracer_specific_to_density!(model)
        return nothing
    end
end)
const STG_NSCALARS = length(BAM.stg_scalars(reactant_model))
const STG_HALF = cld(STG_NSCALARS, 2)
results["STG_nscalars"] = STG_NSCALARS

function stg_E0(m, G, x, inp, λ, Δt)
    set_inputs!(m, x, inp.ci)
    first = ifelse.(inp.stepidx .== 1, 1.0, 0.0)
    parent(surface_temperature(m)) .= sum(inp.sst .* first)
    cos_zenith_array(m) .= sum(inp.cosz .* first)
    initialize!(m)                      # enter_block! (anelastic), then its update_state! as the U pieces
    m.clock.last_Δt = Δt
    return 0.0
end
function stg_Et(m, G, x, inp, λ, Δt)
    sel = ifelse.(inp.stepidx .== 1, 1.0, 0.0)
    parent(surface_temperature(m)) .= sum(inp.sst .* sel)
    cos_zenith_array(m) .= sum(inp.cosz .* sel)
    maybe_prepare_first_time_step!(m, Δt, [])
    return 0.0
end
stg_Ua(m, G, x, inp, λ, Δt) = (BAM.stg_us_aux!(m); 0.0)
stg_Ur(m, G, x, inp, λ, Δt) = (BAM.stg_us_rad!(m); 0.0)
stg_Uf(m, G, x, inp, λ, Δt) = (BAM.stg_us_forc!(m); 0.0)
stg_Tm(m, G, x, inp, λ, Δt) = (BAM.stg_tend_mom!(m); 0.0)
stg_Tt(m, G, x, inp, λ, Δt) = (BAM.stg_tend_thermo_moist!(m); 0.0)
stg_Ts1(m, G, x, inp, λ, Δt) = (BAM.stg_tend_scalars!(m, Val(1), Val(STG_HALF)); 0.0)
stg_Ts2(m, G, x, inp, λ, Δt) = (BAM.stg_tend_scalars!(m, Val(STG_HALF + 1), Val(STG_NSCALARS)); 0.0)
stg_Tr(m, G, x, inp, λ, Δt) = (BAM.stg_tend_rest!(m); 0.0)
function stg_stage_a!(m, Δt, α, s, inp)
    s == 1 && BTS.store_initial_state!(m)
    compute_flux_bc_tendencies!(m)
    BAM.compute_closure_tendencies!(m)
    BTS.ssp_rk3_substep!(m, Δt, α)
    BAM.compute_pressure_correction!(m, α * Δt)
    BAM.make_pressure_correction!(m, α * Δt)
    return nothing
end
function stg_S1a(m, G, x, inp, λ, Δt)
    ts = m.timestepper
    stg_stage_a!(m, Δt, ts.α¹, 1, inp)
    tick_stage!(m.clock, ts.α¹ * Δt)
    return 0.0
end
function stg_S2a(m, G, x, inp, λ, Δt)
    ts = m.timestepper
    c¹ = ts.α¹
    c² = ts.α² * (c¹ + 1)
    stg_stage_a!(m, Δt, ts.α², 2, inp)
    tick_stage!(m.clock, (c² - c¹) * Δt)
    return 0.0
end
function stg_S3a(m, G, x, inp, λ, Δt)
    ts = m.timestepper
    stg_stage_a!(m, Δt, ts.α³, 3, inp)
    tⁿ⁺¹ = sum(inp.tn) + Δt
    corrected_Δt = time_difference_seconds(tⁿ⁺¹, m.clock.time)
    tick_stage!(m.clock, corrected_Δt, Δt)
    step_closure_prognostics!(m.closure_fields, m.closure, m, Δt)
    return 0.0
end
function stg_S3t(m, G, x, inp, λ, Δt)
    BAM.microphysics_model_update!(m.microphysics, m)
    step_lagrangian_particles!(m, Δt)
    s = sum(inp.gL) * lwp_of(m, inp.lwp_weights)
    s += sum(rain_of(m) .* inp.gD)
    for (n, f) in pairs(carried(m))
        s += sum(interior(f) .* λ.state[n])
    end
    return s
end
# (piece name, function, clock stage at piece entry: Breeze ticks 1→2→3, the final tick resets to 1).
# update_state! = Ua, Tm, Tt, Ts1, Ts2, Tr. A (function, stage) pair is compiled once and reused.
stg_U(stage) = ((:Ua, stg_Ua, stage), (:Ur, stg_Ur, stage), (:Uf, stg_Uf, stage), (:Tm, stg_Tm, stage), (:Tt, stg_Tt, stage), (:Ts1, stg_Ts1, stage),
    (:Ts2, stg_Ts2, stage), (:Tr, stg_Tr, stage))
const STG_PIECES = ((:E0, stg_E0, 1), stg_U(1)..., (:Et, stg_Et, 1),
    (:S1a, stg_S1a, 1), stg_U(2)..., (:S2a, stg_S2a, 2), stg_U(3)..., (:S3a, stg_S3a, 3), stg_U(1)...,
    (:S3t, stg_S3t, 1))
const STG_LAST = :S3t
stg_key(name, stage) = Symbol(name, :_, stage)

for (name, f, _) in unique(p -> p[1], STG_PIECES)
    w = Symbol(:vjp_stg_, name, :!)
    zero_first = name === STG_LAST
    @eval function $w(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
        if $zero_first
            Enzyme.remake_zero!(model_adjoint)
            dx .= 0
        end
        Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.Reverse), $f, Enzyme.Active,
            Enzyme.Duplicated(m, model_adjoint), Enzyme.Duplicated(G, tendency_adjoint),
            Enzyme.Duplicated(x, dx), Enzyme.Const(inp), Enzyme.Const(λ), Enzyme.Const(Δt))
        return nothing
    end
end

# ---- full model-state snapshots: every concrete device array and number reachable from the model ----
function stg_leaves(m)
    arrays = Any[]; numbers = Tuple{Any, Symbol}[]; seen = IdDict{Any, Nothing}()
    function walk(o)
        (o isa Module || o isa Function || o isa Type || o isa Symbol || o isa String || isbits(o)) && return
        haskey(seen, o) && return
        seen[o] = nothing
        if o isa Reactant.ConcreteRArray
            push!(arrays, o); return
        end
        if o isa Array   # host arrays: constants unless they hold objects (wrapped device arrays fall through)
            eltype(o) <: Number || foreach(walk, o)
            return
        end
        o isa Tuple && return foreach(walk, o)
        o isa NamedTuple && return foreach(walk, values(o))
        T = typeof(o)
        for n in fieldnames(T)
            isdefined(o, n) || continue
            v = getfield(o, n)
            if v isa Reactant.ConcreteRNumber
                ismutable(o) || error("immutable holder $(T).$(n) of a device number")
                push!(numbers, (o, n))
            else
                walk(v)
            end
        end
    end
    walk(m)
    return arrays, numbers
end
const STG_ARRAYS, STG_NUMBERS = stg_leaves(reactant_model)
results["STG_leaf_arrays"] = length(STG_ARRAYS); results["STG_leaf_numbers"] = length(STG_NUMBERS)
results["STG_snapshot_bytes"] = sum(a -> sizeof(eltype(a)) * length(a), STG_ARRAYS)
stg_snap() = (Any[Array(a) for a in STG_ARRAYS], Any[Reactant.to_number(getfield(o, n)) for (o, n) in STG_NUMBERS])
function stg_restore!(s)
    for (a, h) in zip(STG_ARRAYS, s[1])
        put_r!(a, h)
    end
    for ((o, n), v) in zip(STG_NUMBERS, s[2])
        setfield!(o, n, typeof(getfield(o, n))(v))
    end
end

# ---- compile each piece VJP (trace with the piece's clock stage set) ----
stg_inputs(b, gL = 0.0, gD = zeros(nx, nz)) = merge(reactant_block_inputs(b, gL, gD), (; tn = on_r([0.0])))
stg_compiled = Dict{Symbol, Any}()
stg_compile_s = Dict{String, Any}()
let s0 = stg_snap()
    for (name, f, stage) in unique(p -> stg_key(p[1], p[3]), STG_PIECES)
        w = getfield(Main, Symbol(:vjp_stg_, name, :!))
        stg_restore!(s0)
        reactant_model.clock.stage = stage
        t = @elapsed stg_compiled[stg_key(name, stage)] = with_large_stack(
            () -> Reactant.@compile compile_options = opts w(
                reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                control_adjoint, stg_inputs(1, 1.0, aD[1]), λ0, dt))
        stg_compile_s[String(stg_key(name, stage))] = t
        note("compiled staged piece VJP"; name, stage, t)
        results["STG_compile_s"] = stg_compile_s
        save_ma30()
    end
    stg_restore!(s0)
end

if "STGMEM" in phases
    println("MA30_CHAIN_DONE (STGMEM: staged piece VJPs compiled; memory in the XLA dump)")
    exit()
end

# Same call signature as the compiled monolithic thunk, so reverse_sweeps can use it unchanged.
# The piece VJPs also serve as the forward pass (their primal output is the next piece's entry state);
# the shadow and dx are zeroed by the last piece before the reverse chain.
const STG_T = Dict(:legacy => Dict(:snap => 0.0, :restore => 0.0, :fwd => 0.0, :rev => 0.0, :calls => 0.0),
    :fast => Dict(:snap => 0.0, :restore => 0.0, :fwd => 0.0, :rev => 0.0, :calls => 0.0, :fwd_reused => 0.0))
function staged_vjp(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt; T = STG_T[:legacy])
    T[:calls] += 1
    inp = merge(inp, (; tn = on_r([0.0])))
    snaps = Vector{Any}(undef, length(STG_PIECES))
    tn = 0.0
    for (k, (name, _, stage)) in enumerate(STG_PIECES)
        T[:snap] += @elapsed snaps[k] = stg_snap()
        name === :S1a && (tn = Float64(Reactant.to_number(m.clock.time)); inp = merge(inp, (; tn = on_r([tn]))))
        k == length(STG_PIECES) && break
        m.clock.stage = stage
        T[:fwd] += @elapsed stg_compiled[stg_key(name, stage)](m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
    end
    stg_reverse!(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt, snaps, T)
    return nothing
end
function stg_reverse!(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt, snaps, T)
    local final
    for k = length(STG_PIECES):-1:1
        name, _, stage = STG_PIECES[k]
        T[:restore] += @elapsed stg_restore!(snaps[k])
        m.clock.stage = stage
        T[:rev] += @elapsed stg_compiled[stg_key(name, stage)](m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
        if k == length(STG_PIECES)
            T[:snap] += @elapsed final = stg_snap()   # block output state (S3t's primal result)
        end
    end
    T[:restore] += @elapsed stg_restore!(final)   # leave the model at the block output, as the monolithic thunk does
    m.clock.stage = 1
    return nothing
end

# ---- optimized staged VJP (ATLANTIC_STG_FAST=true; checked against staged_vjp by the STGOPT phase) ----
# 1. Forward through primal-only piece executables (no reverse work in the forward pass).
# 2. The forward (piece-entry snapshots) is computed once per loaded entry state and reused by every component
#    VJP of that block: reverse_sweeps loads the same entry snapshot (load_compiled!) before each component, and
#    the forward pieces do not read the seeds (gL, gD, λ enter only S3t, which runs in the reverse pass).
stg_primal = Dict{Symbol, Any}()
let s0 = stg_snap()
    for (name, f, stage) in unique(p -> stg_key(p[1], p[3]), STG_PIECES[1:end-1])
        stg_restore!(s0)
        reactant_model.clock.stage = stage
        t = @elapsed stg_primal[stg_key(name, stage)] = with_large_stack(
            () -> Reactant.@compile compile_options = opts f(reactant_model, reactant_tendencies, reactant_controls,
                stg_inputs(1, 1.0, aD[1]), λ0, dt))
        stg_compile_s["primal_" * String(stg_key(name, stage))] = t
    end
    stg_restore!(s0)
    results["STG_compile_s"] = stg_compile_s
    save_ma30()
end
const STG_FWD_CACHE = Ref{Any}(nothing)   # (entry, snaps, tn)
function staged_vjp_fast(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt; T = STG_T[:fast])
    T[:calls] += 1
    entry = LAST_LOADED[]
    c = STG_FWD_CACHE[]
    if c !== nothing && entry !== nothing && c.entry === entry
        T[:fwd_reused] += 1
        snaps, tn = c.snaps, c.tn
    else
        snaps = Vector{Any}(undef, length(STG_PIECES))
        tn = 0.0
        tinp = merge(inp, (; tn = on_r([0.0])))
        for (k, (name, _, stage)) in enumerate(STG_PIECES)
            T[:snap] += @elapsed snaps[k] = stg_snap()
            name === :S1a && (tn = Float64(Reactant.to_number(m.clock.time)); tinp = merge(tinp, (; tn = on_r([tn]))))
            k == length(STG_PIECES) && break
            m.clock.stage = stage
            T[:fwd] += @elapsed stg_primal[stg_key(name, stage)](m, G, x, tinp, λ, Δt)
        end
        STG_FWD_CACHE[] = (; entry, snaps, tn)
    end
    stg_reverse!(m, model_adjoint, G, tendency_adjoint, x, dx, merge(inp, (; tn = on_r([tn]))), λ, Δt, snaps, T)
    return nothing
end
