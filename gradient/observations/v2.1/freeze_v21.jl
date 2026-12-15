# Freeze observation-side quantities for loss_v2 (standalone: plain arrays in, TargetsV2 out; no NCDatasets).
using Statistics
include(joinpath(@__DIR__, "loss_v2.jl"))
const OBJECTIVE_VERSION_V21 = "full12h-v2.1"
const TIME_TOL_H = 1e-6      # observation timestamps carry ~4e-8 s float jitter; tolerance 3.6 ms

Base.@kwdef struct SpecV21
    version::String = OBJECTIVE_VERSION_V21
    protocol::Symbol = :strict                 # :strict (primary: >= 95 % trace coverage, no gap > 2 min) | :pilot60 (labelled pilot)
    spinup_end_h::Float64 = 12.5
    width_h::Float64 = 0.5
    rho_CD::Float64 = 0.5                      # ASSUMED (supplied errors imply ~0.55 in drizzling minutes)
    rho_bt::Float64 = 0.0                      # ASSUMED
    floor_scale::Float64 = 1.0
    floors::NamedTuple = (C = 10.0, D = 1.0, base = 60.0, top = 60.0, PWV = 0.10, presence = 0.10)   # PROVISIONAL
    rep_frac::NamedTuple = (C = 0.10, D = 0.30)                                                        # PROVISIONAL
    weights::NTuple{4,Float64} = (1.0, 1.0, 1.0, 1.0)
end

"Weights (indices into x, weights summing to 1) of the strict paper-v1 window mean, or nothing if the window is unsupported. Same rule as moving_v1 on the masked trace."
function strict_weights(x, use, c, width)
    a = c - width / 2; b = c + width / 2
    (a < x[1] || b > x[end]) && return nothing
    idx = Int[]; w = Float64[]; covered = 0.0
    for i = 1:(length(x)-1)
        (use[i] && use[i+1] && x[i+1] - x[i] <= 2 / 60 + 1e-8) || continue
        lo = max(a, x[i]); hi = min(b, x[i+1]); hi > lo || continue
        dx = x[i+1] - x[i]; fl = (lo - x[i]) / dx; fh = (hi - x[i]) / dx; len = hi - lo
        push!(idx, i); push!(w, (1 - fl + 1 - fh) / 2 * len)
        push!(idx, i + 1); push!(w, (fl + fh) / 2 * len)
        covered += len
    end
    covered >= 0.95width || return nothing
    # merge duplicates (sample i+1 of one segment is sample i of the next)
    uniq = sort(unique(idx)); wm = [sum(w[idx .== k]) for k in uniq] ./ covered
    return uniq, wm
end

"Pilot boxcar: finite in-range samples of [c - width/2, c + width/2), at least min_frac present."
function pilot_weights(x, use, c, width; min_frac = 0.6)
    i1 = searchsortedfirst(x, c - width / 2 - 1e-9); i2 = searchsortedlast(x, c + width / 2 - 1e-9)
    idx = [i for i = i1:i2 if use[i]]
    length(idx) >= min_frac * width * 60 || return nothing
    return idx, fill(1 / length(idx), length(idx))
end

function build_op(x, use, centres_idx, spec, i0)
    rows = Int[1]; cols = Int[]; wts = Float64[]; valid = Int[]
    for j in centres_idx
        r = spec.protocol == :strict ? strict_weights(x, use, x[j], spec.width_h) : pilot_weights(x, use, x[j], spec.width_h)
        r === nothing && continue
        append!(cols, r[1] .- (i0 - 1)); append!(wts, r[2]); push!(rows, length(cols) + 1); push!(valid, j)
    end
    return WindowOp(rows, cols, wts), valid, wts
end


function wmean_obs(op, i0, y, j)
    s = 0.0
    for k = op.rowptr[j]:(op.rowptr[j+1]-1); s += op.wts[k] * y[op.cols[k] + i0 - 1]; end
    return s
end
wrms_obs(op, i0, e, j) = sqrt(sum(op.wts[k] * e[op.cols[k] + i0 - 1]^2 for k = op.rowptr[j]:(op.rowptr[j+1]-1)))

"""
    freeze_targets(obs, model_start_h, n_model, spec; weights) -> (TargetsV2, info)

obs: NamedTuple with hour, lwp, lwp_err, cloud_lwp, cloud_lwp_err, drizzle_lwp, drizzle_lwp_err, cloud_base, cloud_top, pwv, pwv_err
(minute series, NaN = missing). The model record is declared by `model_start_h` (UTC hour of record 1) and `n_model` one-minute
records: that time range, not the model values, bounds the support. Windows must lie inside it and after spin-up.
Errors on an empty block whose weight is > 0.
"""
function freeze_targets(obs, model_start_h, n_model, spec::SpecV21)
    x = obs.hour; n = length(x)
    i0 = round(Int, (model_start_h - x[1]) * 60) + 1
    abs(x[i0] - model_start_h) < 1e-4 || error("model start $model_start_h is not on the observation minute grid")
    i0 + n_model - 1 <= n || error("declared model record extends past the observations")
    inrange = falses(n); inrange[i0:(i0+n_model-1)] .= true
    last_h = x[i0+n_model-1]; w = spec.width_h
    centres = [j for j = 1:n if x[j] >= max(spec.spinup_end_h + w / 2, model_start_h + w / 2) - TIME_TOL_H && x[j] <= last_h - w / 2 + TIME_TOL_H]
    fs = spec.floor_scale; fl = spec.floors; fr = spec.rep_frac
    fin(v...) = reduce(.&, map(a -> isfinite.(a), v))
    # ---- water ----
    uw = fin(obs.lwp, obs.cloud_lwp, obs.drizzle_lwp) .& inrange
    opw, vw, _ = build_op(x, uw, centres, spec, i0)
    nW = length(vw); oL = zeros(nW); oD = zeros(nW); l11 = zeros(nW); l21 = zeros(nW); l22 = zeros(nW); sL = zeros(nW); sDm = zeros(nW)
    for j = 1:nW
        oL[j] = wmean_obs(opw, i0, obs.lwp, j); oD[j] = wmean_obs(opw, i0, obs.drizzle_lwp, j); oC = wmean_obs(opw, i0, obs.cloud_lwp, j); oDj = oD[j]
        sC = sqrt(wrms_obs(opw, i0, obs.cloud_lwp_err, j)^2 + (fs * fl.C)^2 + (fr.C * oC)^2)
        sD = sqrt(wrms_obs(opw, i0, obs.drizzle_lwp_err, j)^2 + (fs * fl.D)^2 + (fr.D * oDj)^2)
        c = spec.rho_CD * sC * sD; sLL = sC^2 + sD^2 + 2c; sLD = c + sD^2; sDD = sD^2      # S_LD = T S_CD T', T = [1 1; 0 1]
        l11[j] = sqrt(sLL); l21[j] = sLD / l11[j]; l22[j] = sqrt(sDD - l21[j]^2); sL[j] = l11[j]; sDm[j] = sqrt(sDD)
    end
    # ---- geometry ----
    ug = fin(obs.cloud_base, obs.cloud_top) .& inrange
    opg, vg, _ = build_op(x, ug, centres, spec, i0)
    sb = fs * fl.base; st = fs * fl.top; cbt = spec.rho_bt * sb * st
    gl11 = sb; gl21 = cbt / sb; gl22 = sqrt(st^2 - gl21^2); sh = sqrt(sb^2 + st^2 - 2cbt)
    ob = [wmean_obs(opg, i0, obs.cloud_base, j) for j in 1:length(vg)]; ot = [wmean_obs(opg, i0, obs.cloud_top, j) for j in 1:length(vg)]
    # ---- presence ----
    up = isfinite.(obs.cloud_base) .& inrange
    opp, vp, _ = build_op(x, up, centres, spec, i0)
    # ---- PWV ----
    uv = isfinite.(obs.pwv) .& inrange
    opv, vv, _ = build_op(x, uv, centres, spec, i0)
    ov = [wmean_obs(opv, i0, obs.pwv, j) for j in 1:length(vv)]
    sv = [sqrt(wrms_obs(opv, i0, obs.pwv_err, j)^2 + (fs * fl.PWV)^2) for j in 1:length(vv)]
    counts = (water = nW, geometry = length(vg), presence = length(vp), pwv = length(vv))
    for (k, name) in enumerate((:water, :geometry, :presence, :pwv))
        getfield(counts, name) == 0 && spec.weights[k] > 0 && error("empty support for block $name (weight $(spec.weights[k]) > 0): no valid window under protocol $(spec.protocol)")
    end
    info = (; version = spec.version, protocol = spec.protocol, counts, n_candidate_centres = length(centres), model_start_h, n_model, i0,
        centre_hours = (water = x[vw], geometry = x[vg], presence = x[vp], pwv = x[vv]))
    return TargetsV2(WaterT(opw, oL, oD, l11, l21, l22, sL, sDm), GeometryT(opg, ob, ot, gl11, gl21, gl22, sb, st, sh),
        PresenceT(opp, fs * fl.presence), PwvT(opv, ov, sv), n_model, info), info
end
