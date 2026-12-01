# Staged (host-checkpointed) block VJP for the anelastic SSP-RK3 model at B = 1.
#
# 23747 (128², B = 1) needed 445.53 GiB of device memory for the monolithic one-step VJP, with an XLA
# rematerialization floor of 320 GiB. The 23942 n8 buffer report (1.27 GiB, ≈ ×256 at 128²) showed the tape
# spread over thousands of field-sized values. Here the step is split at the calls of Breeze's
# SSPRungeKutta3 `time_step!` (src/TimeSteppers/ssp_runge_kutta_3.jl, same order and arguments) into
# separately compiled pieces:
#   E   block entry: set_inputs!, step-1 boundary values, enter_block!, the step-1 boundary values of the
#       stepping loop (B = 1), maybe_prepare_first_time_step!
#   S1a store_initial_state!, flux-bc and closure tendencies, substep α¹, pressure correction, tick c¹Δt
#   S1b update_state!(compute_tendencies = true)
#   S2a / S2b  the same with α², tick (c² − c¹)Δt
#   S3a substep α³, pressure correction, corrected tick to tⁿ⁺¹, step_closure_prognostics!
#   S3b update_state!, microphysics_model_update!, step_lagrangian_particles!, and the block objective
#       (exactly block_seeded's seeded sum)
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

function stg_E(m, G, x, inp, λ, Δt)
    set_inputs!(m, x, inp.ci)
    first = ifelse.(inp.stepidx .== 1, 1.0, 0.0)
    parent(surface_temperature(m)) .= sum(inp.sst .* first)
    cos_zenith_array(m) .= sum(inp.cosz .* first)
    enter_block!(m, Δt)
    sel = ifelse.(inp.stepidx .== 1, 1.0, 0.0)
    parent(surface_temperature(m)) .= sum(inp.sst .* sel)
    cos_zenith_array(m) .= sum(inp.cosz .* sel)
    maybe_prepare_first_time_step!(m, Δt, [])
    return 0.0
end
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
stg_S1b(m, G, x, inp, λ, Δt) = (update_state!(m, []; compute_tendencies = true); 0.0)
const stg_S2b = stg_S1b
function stg_S3b(m, G, x, inp, λ, Δt)
    update_state!(m, []; compute_tendencies = true)
    BAM.microphysics_model_update!(m.microphysics, m)
    step_lagrangian_particles!(m, Δt)
    s = sum(inp.gL) * lwp_of(m, inp.lwp_weights)
    s += sum(rain_of(m) .* inp.gD)
    for (n, f) in pairs(carried(m))
        s += sum(interior(f) .* λ.state[n])
    end
    return s
end
# (name, function, clock stage at piece entry: Breeze ticks stage 1→2→3 and the final tick resets it to 1)
const STG_PIECES = ((:E, stg_E, 1), (:S1a, stg_S1a, 1), (:S1b, stg_S1b, 2), (:S2a, stg_S2a, 2),
    (:S2b, stg_S2b, 3), (:S3a, stg_S3a, 3), (:S3b, stg_S3b, 1))

for (name, f, _) in STG_PIECES
    w = Symbol(:vjp_stg_, name, :!)
    zero_first = name === :S3b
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
    for (name, f, stage) in STG_PIECES
        w = getfield(Main, Symbol(:vjp_stg_, name, :!))
        stg_restore!(s0)
        reactant_model.clock.stage = stage
        t = @elapsed stg_compiled[name] = with_large_stack(
            () -> Reactant.@compile compile_options = opts w(
                reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                control_adjoint, stg_inputs(1, 1.0, aD[1]), λ0, dt))
        stg_compile_s[String(name)] = t
        note("compiled staged piece VJP"; name, t)
        results["STG_compile_s"] = stg_compile_s
        save_ma30()
    end
    stg_restore!(s0)
end

# Same call signature as the compiled monolithic thunk, so reverse_sweeps can use it unchanged.
# The piece VJPs also serve as the forward pass (their primal output is the next piece's entry state);
# the shadow and dx are zeroed by the last piece before the reverse chain.
function staged_vjp(m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
    inp = merge(inp, (; tn = on_r([0.0])))
    snaps = Vector{Any}(undef, length(STG_PIECES))
    tn = 0.0
    for (k, (name, _, stage)) in enumerate(STG_PIECES)
        snaps[k] = stg_snap()
        name === :S1a && (tn = Float64(Reactant.to_number(m.clock.time)); inp = merge(inp, (; tn = on_r([tn]))))
        k == length(STG_PIECES) && break
        m.clock.stage = stage
        stg_compiled[name](m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
    end
    for k = length(STG_PIECES):-1:1
        name, _, stage = STG_PIECES[k]
        stg_restore!(snaps[k])
        m.clock.stage = stage
        stg_compiled[name](m, model_adjoint, G, tendency_adjoint, x, dx, inp, λ, Δt)
        if k == length(STG_PIECES)
            global stg_final = stg_snap()   # block output state (S3b's primal result)
        end
    end
    stg_restore!(stg_final)   # leave the model at the block output, as the monolithic thunk does
    m.clock.stage = 1
    return nothing
end
