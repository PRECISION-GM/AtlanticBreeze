# Observation operators for the 12 h (11:30-23:30 UTC, 4 March 2016) ENA case.
#
# Small, dependency-light functions. Nothing here is differentiated or run on a GPU: the inputs are plain arrays
# (one-minute model records) and the outputs are observation-equivalent time series. Every operator documents
# whether it is a *measured* match (same quantity as the observation) or an *inferred* one.
#
# Units: LWP/DWP in g m^-2, heights in m, PWV in cm, time in UTC hours (obs) or seconds since the 11:30 UTC
# model epoch (model). Mass fractions in kg/kg, reference density in kg m^-3.
#
# Version: obsop-12h-v1. The 90-minute "paper-v1" operators (ma30_chain.jl) are NOT modified; paper_v1_* helpers
# in objective_12h.jl re-implement them for continuity checks only.

using Statistics, DelimitedFiles
using NCDatasets

const OPS_VERSION = "obsop-12h-v1"
const SIM_EPOCH_UTC_HOUR = 11.5          # model t = 0 is 2016-03-04T11:30:00Z (interval.toml epoch)
const CLOUD_QC_THRESHOLD = 1e-5          # kg/kg; cloud = cell with cloud-liquid mass fraction above this (as paper-v1)
const OBS_DATE_UNIX = 1457049600.0       # 2016-03-04T00:00:00Z
# Smallest retrieved drizzle LWC in the observation file (kg m^-3); a model drizzle cell below this would be
# undetectable by the retrieval. Measured from LWC in 20160304_obs.cdf (min 1.377e-7).
const OBS_DRIZZLE_LWC_MIN = 1.3768e-7

utc_hour(t_s) = SIM_EPOCH_UTC_HOUR .+ t_s ./ 3600

# ------------------------------------------------------------------------------------------------------------
# Observations
# ------------------------------------------------------------------------------------------------------------

"""
    read_observations(path) -> NamedTuple

Reads 20160304_obs.cdf without CF decoding. Missing values are NaN (the file stores NaN, not fill values).
Signed retrieval values are kept as they are. Profiles are returned time x height. Drizzle LWC is kg m^-3.
"""
function read_observations(path)
    ds = NCDataset(path)
    raw(k) = Float64.(replace(Array(ds[k].var[:]), missing => NaN))
    function prof(k)
        a = Float64.(replace(Array(ds[k].var[:, :]), missing => NaN))
        return dimnames(ds[k])[1] == "time" ? a : permutedims(a)
    end
    t = raw("time")
    obs = (; hour = (t .- OBS_DATE_UNIX) ./ 3600, z = raw("levels"),
        lwp = raw("retlwp"), lwp_err = raw("lwperr"), cloud_lwp = raw("retcllwp"), cloud_lwp_err = raw("retcllwperr"),
        drizzle_lwp = raw("retdlwp"), drizzle_lwp_err = raw("retdlwperr"),
        pwv = raw("retpwv"), pwv_err = raw("retpwverr"), cloud_base = raw("cbase"), cloud_top = raw("ctop"),
        drizzle_lwc = prof("LWC"))
    close(ds)
    return obs
end

"""
    obs_drizzle_paths(obs; no_drizzle_below = 0.05) -> (; total, below, above)

DERIVED (not measured) drizzle paths in g m^-2 from the retrieved drizzle LWC profile (radar/lidar profile
retrieval, the same product family as the paper's Fig. 2d DWP): 1000 * sum(LWC dz) over levels below / at-or-above
the ceilometer cloud base. LWC is finite only where the retrieval detects drizzle. Where the profile is entirely
missing but the SPARCL drizzle path is finite and < `no_drizzle_below`, the retrieval says "no drizzle" and the
path is set to 0; otherwise (profile missing, SPARCL path large or missing) it is NaN, never silently zero.
Note: the SPARCL `retdlwp` is several times larger than the LWC-profile integral during drizzle (see README).
"""
function obs_drizzle_paths(obs; no_drizzle_below = 0.05)
    nt = length(obs.hour); dz = obs.z[2] - obs.z[1]
    total = fill(NaN, nt); below = fill(NaN, nt); above = fill(NaN, nt)
    for i = 1:nt
        lwc = @view obs.drizzle_lwc[i, :]
        if any(isfinite, lwc)
            total[i] = 1000dz * sum(x for x in lwc if isfinite(x))
            if isfinite(obs.cloud_base[i])
                below[i] = 1000dz * sum((x for (k, x) in enumerate(lwc) if isfinite(x) && obs.z[k] < obs.cloud_base[i]); init = 0.0)
                above[i] = total[i] - below[i]
            end
        elseif isfinite(obs.drizzle_lwp[i]) && obs.drizzle_lwp[i] < no_drizzle_below
            total[i] = below[i] = above[i] = 0.0
        end
    end
    return (; total, below, above)
end

# ------------------------------------------------------------------------------------------------------------
# Model records
# ------------------------------------------------------------------------------------------------------------

"""
    read_reference_density(path) -> (z, rho)

Breeze sounding reference density on the cell centres of the interval-v2 grid (copied from
~/AtlanticBreeze-coordination/dwp-reference.csv, generated with the pinned Breeze reference-state routine).
"""
function read_reference_density(path)
    a = readdlm(path, ',', Float64; skipstart = 1)
    return a[:, 1], a[:, 2]
end

"""
    read_model_diagnostics(path, rho, zf) -> NamedTuple

Reads a diagnostics.nc written by `diagnostics_writer` (model.jl) and reduces it to what the operators need.
`total_lwp` is the domain mean of the saved cloud+rain+wet-ice liquid map (g m^-2). Profile fields are
domain means; `zf` are the level faces (faces.csv of the interval; older diagnostics files have no `zf`). `qc_xz`, `qr_xz` are the centre-transect slices (nx x nz x nt).
"""
function read_model_diagnostics(path, rho, zf)
    ds = NCDataset(path)
    t = Float64.(ds["time"].var[:])
    length(rho) == length(zf) - 1 || error("reference density has $(length(rho)) levels, model has $(length(zf)-1)")
    lwp = ds["lwp"].var[:, :, :]
    total_lwp = [Float64(mean(@view lwp[:, :, n])) for n in axes(lwp, 3)]
    rec = (; t_s = t, zf, rho, dz = diff(zf), total_lwp,
        qc = Float64.(ds["qc"].var[:, :]), ql = Float64.(ds["ql"].var[:, :]), qv = Float64.(ds["qv"].var[:, :]),
        # older diagnostics files (5fafa2a runs) have no transect water fields: the transect terms become NaN
        qc_xz = haskey(ds, "qc_xz") ? ds["qc_xz"].var[:, :, :] : nothing,
        qr_xz = haskey(ds, "qr_xz") ? ds["qr_xz"].var[:, :, :] : nothing,
        cloud_base_column = haskey(ds, "cloud_base_column") ? Float64.(ds["cloud_base_column"].var[:]) : fill(NaN, length(t)))
    close(ds)
    return rec
end

# ------------------------------------------------------------------------------------------------------------
# Column operators (state -> path)
# ------------------------------------------------------------------------------------------------------------

"""    column_path(q, rho, dz) -> g m^-2   (q: mass fraction profile, length nz)  """
column_path(q, rho, dz) = 1000 * sum(rho[k] * q[k] * dz[k] for k in eachindex(q))

"""
    total_lwp(rec)

MEASURED-equivalent of `retlwp` (cloud + drizzle liquid). Domain mean of the model's total liquid:
cloud + rain + liquid coating on ice (P3 rho*(qcl + qr + qwi)), as the existing forward diagnostics and paper-v1.
"""
total_lwp(rec) = rec.total_lwp

"""
    cloud_lwp(rec)

Cloud-category liquid path (P3 cloud droplets, `qcl`), domain mean. Equivalent of `retcllwp`.
"""
cloud_lwp(rec) = [column_path(@view(rec.qc[:, n]), rec.rho, rec.dz) for n in axes(rec.qc, 2)]

"""
    drizzle_lwp(rec)

INFERRED match to `retdlwp` (drizzle above + below cloud base): everything that is not cloud droplets, i.e.
total liquid minus cloud liquid = P3 rain (+ liquid coating on ice, which is exactly zero in the existing runs:
max |ql - qc - qr| = 2e-10 kg/kg). Domain mean, all levels, no detectability threshold. The identity
total = cloud + drizzle holds exactly in both model and observations (|retlwp - retcllwp - retdlwp| <= 1e-6).
"""
drizzle_lwp(rec) = total_lwp(rec) .- cloud_lwp(rec)

"""
    pwv_cm(rec; above_top_cm = 0.0)

Precipitable water vapour (cm) of the model column: 0.1 * sum(rho qv dz) (kg m^-2 = mm). The model domain ends at
8 km, but `retpwv` is the full column (MWR). `above_top_cm` adds a constant estimate of the water vapour above the
model top (see `pwv_above_top_cm`); it is derived from the initial sounding and cannot follow the forced
evolution. Domain mean qv.
"""
pwv_cm(rec; above_top_cm = 0.0) =
    [0.1 * sum(rec.rho[k] * rec.qv[k, n] * rec.dz[k] for k in axes(rec.qv, 1)) + above_top_cm for n in axes(rec.qv, 2)]

"""
    pwv_above_top_cm(raw_sounding_csv, ztop)

DERIVED constant: 0.1 * integral of rho qv dz from `ztop` to the top of the raw initial sounding
(columns z, p, theta_d, qv; ideal gas with virtual-temperature correction, trapezoid rule, linear start at ztop).
"""
function pwv_above_top_cm(path, ztop)
    a = readdlm(path, ',', Float64; skipstart = 1)
    z = a[:, 1]; p = a[:, 2]; th = a[:, 3]; qv = a[:, 4]
    T = th .* (p ./ 1e5) .^ 0.2857
    rho = p ./ (287.05 .* T .* (1 .+ 0.608 .* qv))
    f = rho .* qv
    k = findfirst(>=(ztop), z)
    f0 = f[k-1] + (f[k] - f[k-1]) * (ztop - z[k-1]) / (z[k] - z[k-1])
    zz = vcat(ztop, z[k:end]); ff = vcat(f0, f[k:end])
    return 0.1 * sum((ff[i] + ff[i+1]) / 2 * (zz[i+1] - zz[i]) for i = 1:length(zz)-1)
end

"""
    pwv_below_top_sounding_cm(raw_sounding_csv, ztop)

Same estimate for 0..ztop, used only to check the ideal-gas density against the model's reference density
(the model initial PWV and this should agree to ~1 %).
"""
function pwv_below_top_sounding_cm(path, ztop)
    a = readdlm(path, ',', Float64; skipstart = 1)
    z = a[:, 1]; p = a[:, 2]; th = a[:, 3]; qv = a[:, 4]
    T = th .* (p ./ 1e5) .^ 0.2857
    f = p ./ (287.05 .* T .* (1 .+ 0.608 .* qv)) .* qv
    k = findlast(<=(ztop), z)
    zz = vcat(0.0, z[1:k], ztop); ff = vcat(f[1], f[1:k], f[k])
    return 0.1 * sum((ff[i] + ff[i+1]) / 2 * (zz[i+1] - zz[i]) for i = 1:length(zz)-1)
end

# ------------------------------------------------------------------------------------------------------------
# Transect operators (cloud base/top, below-cloud drizzle)
# ------------------------------------------------------------------------------------------------------------

"""
    transect_operators(rec; threshold = CLOUD_QC_THRESHOLD, drizzle_lwc_floor = 0.0)

Per-record diagnostics on the centre x-z transect (`qc_xz`, `qr_xz`), conditional on cloudy columns
(a column is cloudy if any cell has qc > `threshold`):

- `cloud_base`, `cloud_top` (m): mean over cloudy columns of the lower face of the lowest cloudy cell and the upper
  face of the highest cloudy cell. NaN with no cloudy column. `cloud_base_center` is the central column only.
- `dwp_below` (g m^-2): paper-v1 definition. 1000 * sum over cells strictly below the column's cloud base of
  rho qr dz, averaged over cloudy columns (clear columns are missing, not zero).
- `drizzle_xz`, `cloud_xz` (g m^-2): transect mean (all columns) of the full-column rain / cloud path.
- `cloudy_columns`: fraction of cloudy columns.

`drizzle_lwc_floor` (kg m^-3, default off) drops rain in cells with rho qr below it, a crude radar-detectability
filter; `OBS_DRIZZLE_LWC_MIN` is the smallest retrieved value. Only transect quantities support it.
"""
function transect_operators(rec; threshold = CLOUD_QC_THRESHOLD, drizzle_lwc_floor = 0.0)
    if rec.qc_xz === nothing || rec.qr_xz === nothing
        nan = fill(NaN, length(rec.t_s))
        return (; cloud_base = nan, cloud_top = nan, cloud_base_center = nan, dwp_below = nan, dwp_below_center = nan,
            drizzle_xz = nan, cloud_xz = nan, cloudy_columns = nan)
    end
    nx, nz, nt = size(rec.qc_xz); rho = rec.rho; dz = rec.dz; zf = rec.zf
    base = fill(NaN, nt); top = fill(NaN, nt); base_c = fill(NaN, nt); dwp = fill(NaN, nt)
    rain_path = zeros(nt); cloud_path = zeros(nt); frac = zeros(nt); dwp_c = fill(NaN, nt)
    ic = nx ÷ 2
    for n = 1:nt
        nb = 0; sb = 0.0; st = 0.0; sd = 0.0
        for i = 1:nx
            kb = 0; kt = 0
            for k = 1:nz
                if rec.qc_xz[i, k, n] > threshold
                    kb == 0 && (kb = k)
                    kt = k
                end
            end
            rp = 0.0; cp = 0.0; below = 0.0
            for k = 1:nz
                r = rho[k] * Float64(rec.qr_xz[i, k, n])
                r < drizzle_lwc_floor && (r = 0.0)
                rp += 1000 * r * dz[k]
                cp += 1000 * rho[k] * Float64(rec.qc_xz[i, k, n]) * dz[k]
                kb > 0 && k < kb && (below += 1000 * r * dz[k])
            end
            rain_path[n] += rp / nx; cloud_path[n] += cp / nx
            if kb > 0
                nb += 1; sb += zf[kb]; st += zf[kt+1]; sd += below
                i == ic && (base_c[n] = zf[kb]; dwp_c[n] = below)
            end
        end
        frac[n] = nb / nx
        if nb > 0
            base[n] = sb / nb; top[n] = st / nb; dwp[n] = sd / nb
        end
    end
    return (; cloud_base = base, cloud_top = top, cloud_base_center = base_c, dwp_below = dwp, dwp_below_center = dwp_c,
        drizzle_xz = rain_path, cloud_xz = cloud_path, cloudy_columns = frac)
end

"""
    model_equivalents(rec; above_top_cm, drizzle_lwc_floor) -> NamedTuple of one-record-per-model-time series

Single entry point used by the objective. `hour` is the UTC hour of every record.
"""
function model_equivalents(rec; above_top_cm = 0.0, drizzle_lwc_floor = 0.0)
    tr = transect_operators(rec; drizzle_lwc_floor)
    return (; hour = utc_hour(rec.t_s), L = total_lwp(rec), C = cloud_lwp(rec), D = drizzle_lwp(rec),
        DWPb = tr.dwp_below, cbase = tr.cloud_base, ctop = tr.cloud_top, PWV = pwv_cm(rec; above_top_cm),
        extra = (; tr.cloud_base_center, tr.dwp_below_center, tr.drizzle_xz, tr.cloud_xz, tr.cloudy_columns))
end

# ------------------------------------------------------------------------------------------------------------
# Time matching
# ------------------------------------------------------------------------------------------------------------

"""
    to_minutes(x, y; dt = 1/60)

Linear resampling of an irregular/coarse record series (hours) to a uniform one-minute grid starting at x[1];
NaN-propagating. A no-op for series already on a one-minute grid. Needed for runs whose diagnostics were saved
every 300 s.
"""
function to_minutes(x, y; dt = 1 / 60)
    all(isapprox.(diff(x), dt; atol = 1e-6)) && return x, y
    xn = collect(x[1]:dt:x[end] + 1e-9); yn = fill(NaN, length(xn)); j = 1
    for (i, xi) in enumerate(xn)
        while j < length(x) - 1 && x[j+1] < xi - 1e-9; j += 1; end
        w = (xi - x[j]) / (x[j+1] - x[j])
        yn[i] = y[j] + w * (y[j+1] - y[j])
    end
    return xn, yn
end

"""
    window_mean(x, y, centres; width = 0.5, min_frac = 0.6, dt = 1/60, rms = false)

Centred boxcar average over [c - width/2, c + width/2) (hours) of the *finite* one-minute samples. A window is
valid only if at least `min_frac` of its width/dt expected samples are finite; otherwise NaN. Missing minutes are
dropped, not filled and not zeroed. With `rms = true` returns the root-mean-square instead (used for the supplied
retrieval errors: they are NOT reduced by 1/sqrt(N) because their time correlation is unknown).

This is the same 30-minute centred average as paper-v1, but with a sample-count coverage rule instead of paper-v1's
"95 % of a piecewise-linear trace with no gap > 2 min": the numeric minute data have 141 missing minutes (about 10
per even hour, MWR gaps), which a 95 % rule would discard wholesale. paper-v1's exact operator is available as
`moving_v1` in objective_12h.jl.
"""
function window_mean(x, y, centres; width = 0.5, min_frac = 0.6, dt = 1 / 60, rms = false)
    out = fill(NaN, length(centres)); expected = width / dt
    for (j, c) in enumerate(centres)
        i1 = searchsortedfirst(x, c - width / 2 - 1e-9); i2 = searchsortedlast(x, c + width / 2 - 1e-9)
        s = 0.0; n = 0
        for i = i1:i2
            isfinite(y[i]) || continue
            s += rms ? y[i]^2 : y[i]; n += 1
        end
        n >= min_frac * expected && (out[j] = rms ? sqrt(s / n) : s / n)
    end
    return out
end
