# full12h-v2.1 pure loss. Standalone (no I/O, no includes): usable inside Enzyme/Reactant/complex-step code.
#
#   loss_v2(model_series, targets; config) -> (J, components)
#
# model_series: NamedTuple of per-record (one value per model minute, length targets.n_model) vectors
#   L (total liquid path, g/m2), D (drizzle = total - cloud, g/m2), PWV (cm, incl. above-top constant),
#   base, top (m, geometry_domain output), clear (probability that no column is cloudy).
# targets: frozen by freeze_targets (freeze_v21.jl): window operators (rowptr/cols/wts over model-record indices), observed
#   window means, whitening factors. Everything observation-side is frozen; the loss contains no mask derived from the model.
#
# AD-friendliness: loops run over frozen index arrays only; no value-dependent branching on model values (the optional `validate`
# check throws, so the differentiated harness sets validate = false and calls validate_model_series natively); no sqrt of a
# residual-dependent quantity; no allocation inside the loss.
#
# v2.1 geometry cap: per whitened mode, cap^2 tanh(u/cap)^2 (u = whitened residual component). v2 used (cap tanh(sqrt(q)/cap))^2
# on the 2-D norm, which needs sqrt(q) and has a 0*Inf reverse-AD hazard at q = 0. Both equal u^2 for |u| << cap; the new form is
# analytic everywhere and needs no cutoff or series.

struct WindowOp
    rowptr::Vector{Int}
    cols::Vector{Int}      # model-record indices (1-based)
    wts::Vector{Float64}   # sum to 1 per window
end

struct WaterT;    op::WindowOp; oL::Vector{Float64}; oD::Vector{Float64}; l11::Vector{Float64}; l21::Vector{Float64}; l22::Vector{Float64}; sL::Vector{Float64}; sD::Vector{Float64}; end
struct GeometryT; op::WindowOp; ob::Vector{Float64}; ot::Vector{Float64}; l11::Float64; l21::Float64; l22::Float64; sb::Float64; st::Float64; sh::Float64; end
struct PresenceT; op::WindowOp; sigma::Float64; end
struct PwvT;      op::WindowOp; o::Vector{Float64}; sigma::Vector{Float64}; end
struct TargetsV2
    water::WaterT; geometry::GeometryT; presence::PresenceT; pwv::PwvT
    n_model::Int
    info::NamedTuple          # provenance / counts (not used by the loss)
end

Base.@kwdef struct LossConfigV2
    weights::NTuple{4,Float64} = (1.0, 1.0, 1.0, 1.0)    # water, geometry, presence, PWV
    cap::Float64 = 10.0
    validate::Bool = true
end

@inline function wmean(op::WindowOp, y, j)
    s = zero(eltype(y))
    @inbounds for k = op.rowptr[j]:(op.rowptr[j+1]-1)
        s += op.wts[k] * y[op.cols[k]]
    end
    return s
end

@inline capped(u, cap) = (cap * tanh(u / cap))^2

"""
    validate_model_series(ms, t)

Throws unless every series has length t.n_model and is finite at EVERY model record used by any window (endpoints included).
Support comes from the frozen observation windows and the declared time range, never from the model values.
"""
function validate_model_series(ms, t::TargetsV2)
    for (name, op) in ((:L, t.water.op), (:D, t.water.op), (:base, t.geometry.op), (:top, t.geometry.op), (:clear, t.presence.op), (:PWV, t.pwv.op))
        y = getfield(ms, name)
        length(y) == t.n_model || error("model series $name has length $(length(y)), expected $(t.n_model)")
        for c in op.cols
            isfinite(y[c]) || error("nonfinite model prediction in $name at record $c (supported observed minute)")
        end
    end
    return nothing
end

function loss_v2(ms, t::TargetsV2; config::LossConfigV2 = LossConfigV2())
    config.validate && validate_model_series(ms, t)
    cap = config.cap; T = eltype(ms.L); z = zero(T)
    # ---- water (L, D) ----
    w = t.water; nW = length(w.oL); Jw = z; JL = z; JD = z
    for j = 1:nW
        r1 = wmean(w.op, ms.L, j) - w.oL[j]; r2 = wmean(w.op, ms.D, j) - w.oD[j]
        u1 = r1 / w.l11[j]; u2 = (r2 - w.l21[j] * u1) / w.l22[j]
        Jw += u1^2 + u2^2; JL += (r1 / w.sL[j])^2; JD += (r2 / w.sD[j])^2
    end
    # ---- geometry (base, top; thickness derived) ----
    g = t.geometry; nG = length(g.ob); Jg = z; Jg0 = z; Jb = z; Jt = z; Jh = z
    for j = 1:nG
        r1 = wmean(g.op, ms.base, j) - g.ob[j]; r2 = wmean(g.op, ms.top, j) - g.ot[j]
        u1 = r1 / g.l11; u2 = (r2 - g.l21 * u1) / g.l22
        Jg += capped(u1, cap) + capped(u2, cap); Jg0 += u1^2 + u2^2
        Jb += (r1 / g.sb)^2; Jt += (r2 / g.st)^2; Jh += ((r2 - r1) / g.sh)^2
    end
    # ---- presence (observed cloud on every supported minute: clear probability 0) ----
    p = t.presence; nP = length(p.op.rowptr) - 1; Jp = z
    for j = 1:nP
        Jp += (wmean(p.op, ms.clear, j) / p.sigma)^2
    end
    # ---- PWV ----
    v = t.pwv; nV = length(v.o); Jv = z
    for j = 1:nV
        Jv += ((wmean(v.op, ms.PWV, j) - v.o[j]) / v.sigma[j])^2
    end
    # per-dof block means; an empty block contributes 0 and its count is reported (freeze_targets rejects empty blocks with weight > 0)
    blk(s, n, dof) = n == 0 ? z : s / (dof * n)
    J_water = blk(Jw, nW, 2); J_geometry = blk(Jg, nG, 2); J_presence = blk(Jp, nP, 1); J_pwv = blk(Jv, nV, 1)
    wt = config.weights
    J = wt[1] * J_water + wt[2] * J_geometry + wt[3] * J_presence + wt[4] * J_pwv
    comps = (; J_water, J_geometry, J_presence, J_pwv, n_water = nW, n_geometry = nG, n_presence = nP, n_pwv = nV,
        J_L_marginal = blk(JL, nW, 1), J_D_marginal = blk(JD, nW, 1), J_geometry_uncapped = blk(Jg0, nG, 2),
        J_base_marginal = blk(Jb, nG, 1), J_top_marginal = blk(Jt, nG, 1), J_thickness_marginal = blk(Jh, nG, 1))
    return J, comps
end

# ------------------------------------------------------------------------------------------------------------
# Geometry operator (same algebra as v2; hard when w == 0). Smooth indicator has an offset so s(0) = 0 exactly.
# ------------------------------------------------------------------------------------------------------------
sigmoid(x) = inv(one(x) + exp(-x))

function geometry_column(s, zf)
    T = promote_type(eltype(s), eltype(zf)); nz = length(s)
    acc = one(T); bsum = zero(T)
    for k = 1:nz
        bsum += s[k] * acc * zf[k]; acc *= (1 - s[k])
    end
    pc = 1 - acc; acc2 = one(T); tsum = zero(T)
    for k = nz:-1:1
        tsum += s[k] * acc2 * zf[k+1]; acc2 *= (1 - s[k])
    end
    return pc, bsum, tsum, acc
end

"(base, top, thickness, clear) of one nx x nz transect of cloud-liquid mass fraction. See v2/obs_operators_v2.jl for the derivation."
function geometry_domain(q, zf; thr = 1e-5, w = 0.0, delta = 1e-3, z_pen = zf[end])
    nx, nz = size(q); T = promote_type(eltype(q), eltype(zf), typeof(thr), typeof(w))
    sp = zero(T); sb = zero(T); st = zero(T); clear = one(T)
    s = Vector{T}(undef, nz)
    c0 = w == 0 ? zero(T) : sigmoid(-thr / w)
    for i = 1:nx
        for k = 1:nz
            s[k] = w == 0 ? T(real(q[i, k]) > thr) : (sigmoid((q[i, k] - thr) / w) - c0) / (1 - c0)
        end
        pc, b, tt, acc = geometry_column(s, zf)
        sp += pc; sb += b; st += tt; clear *= acc
    end
    base = (sb + delta * z_pen) / (sp + delta); top = (st + delta * z_pen) / (sp + delta)
    return base, top, top - base, clear
end
