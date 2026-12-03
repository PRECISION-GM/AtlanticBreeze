# Gradient of the 13:30–15:00 UTC MA30 LWP+DWP objective with respect to the native interior forcing arrays
# (forcing.csv dT/dt, dq/dt, w_ls, ug, vg at every model level and active forcing knot), from the chained
# compiled block VJP validated by block_chain.jl (20041), with one compiled executable reused for every block.
#
# Objective (as window_gradient.jl and observation_sensitivity.jl):
#   J = J_LWP + J_DWP,  J_LWP = mean(((MA30 LWP − paper) / 100 g m⁻²)²),  J_DWP = mean(((MA30 DWP − paper) / 1 g m⁻²)²)
# over fixed masks: h ≥ 12.5 UTC, MA30 support ≥ 95 % with no bridged gaps > 2 min, finite targets and finite
# baseline DWP. DWP is the rain path below the cloud base on the centre transect, with the cloud base of each
# column and record frozen at the native baseline (conditional, frozen-mask derivative).
# J is quadratic in the one-minute records and every record is linear in one block output (domain LWP, rain
# transect), so the reverse pass is seeded per block with ∂J_LWP/∂record and ∂J_DWP/∂record at the baseline.
# The two components are separate reverse sweeps through the same executable, and dJ = dJ_LWP + dJ_DWP.
#
# Scope: fixed native-spinup window IC (spinup dependence excluded); for split-explicit dynamics the native
# window-start Gⁿ (ATLANTIC_G1=frozen: the input sensitivity through the first stage-1 tendency is excluded);
# SST prescribed. This is not the full derivative of the observation loss with respect to the forcing.
#
# Phases (ATLANTIC_PHASES, comma list):
#   N   native baseline: records, frozen cloud base, masks, seeds, J components (always run), and with
#       ATLANTIC_RESTART_CHECK=true a native one-minute restart check at the first, middle and last minute;
#   FD  native directional central differences of J_LWP, J_DWP and J (ATLANTIC_FD_FIELDS, ATLANTIC_FD_EPS);
#   P2  compiled/native parity: continuous lockstep over ATLANTIC_P2_STEPS blocks and reloaded single blocks
#       at the start of the minutes in ATLANTIC_P2_MINUTES; gate: reloaded blocks at ATLANTIC_PARITY_TOL /
#       ATLANTIC_RECORD_TOL (1e-8), continuous drift at ATLANTIC_CONTINUOUS_TOL (1e-7);
#   P3  reverse sweeps (stub dry run of the whole reverse code path on the last minute before the VJP compile),
#       reseed check (combined seed = LWP + DWP seeds) and repeat check on the last minute, then AD vs FD.
# ATLANTIC_BLOCK × ATLANTIC_BLOCKS steps of 1 s make the window; ATLANTIC_BLOCK must divide 60.
# Every compiled pattern named in cse_excluded_passes.txt is removed through Reactant.CompileOptions
# (excluded_passes); the standalone MLIR cse pass is kept (19859/20041).
#
# Outputs (ATLANTIC_OUTPUT): ma30_chain.toml (metadata, checks, timings, FD and AD directional values),
# ma30_baseline.jls (records, masks, frozen base, seeds), input_gradient.nc and input_gradient.jls (P3).
include("block_chain_setup.jl")
using NCDatasets
using Statistics: mean
using Dates: now, UTC

phases = String.(split(get(ENV, "ATLANTIC_PHASES", "N"), ","))
# The matched split-explicit configuration is fixed SUBSTEPS (7); without ATLANTIC_SUBSTEPS model.jl falls back to
# ProportionalSubsteps (acoustic CFL), which is a different native function and is not traceable (20688).
SUBSTEPS_SETTING = get(ENV, "ATLANTIC_SUBSTEPS", "none")
ENV["ATLANTIC_DYNAMICS"] == "split_explicit" && SUBSTEPS_SETTING == "none" &&
    error("split_explicit requires ATLANTIC_SUBSTEPS (matched fixed configuration is 7); refusing proportional substeps")
results["substeps"] = SUBSTEPS_SETTING
per_record = round(Int, 60 / (B * dt))
(per_record * B * dt == 60 && nb % per_record == 0) ||
    error("ATLANTIC_BLOCK × dt must divide 60 s and ATLANTIC_BLOCKS must cover whole minutes")
minutes = nb ÷ per_record
nrec = minutes + 1
record_block(n) = (n - 1) * per_record          # block ending at record n (record 1 is the window start)
targets = get(ENV, "ATLANTIC_TARGETS", joinpath(homedir(), "AtlanticBreeze-data", "paper-gradient-targets"))
utc(t) = 11.5 + t / 3600                        # as observation_sensitivity.jl and window_gradient.jl
jt = nx ÷ 2                                     # centre transect, as rain_of
results["objective"] = "ma30"
results["minutes"] = minutes
results["per_record"] = per_record
results["phases"] = phases
sha256_of(path) = first(split(read(`sha256sum $path`, String)))
results["forcing_sha256"] = sha256_of(joinpath(input, "forcing.csv"))
results["window_state_sha256"] = sha256_of(ENV["ATLANTIC_STATE"])
results["window_state_forcing_sha"] = string(saved.forcing_sha)
saved.forcing_sha == results["forcing_sha256"] ||
    error("window state was spun up with forcing $(saved.forcing_sha), current forcing.csv is $(results["forcing_sha256"])")
save_ma30() = open(io -> TOML.print(io, results), joinpath(output, "ma30_chain.toml"), "w")

# ---- fixed observation operators (copied from window_gradient.jl) ----
paper_lwp = readcsv(joinpath(targets, "paper_fig2_physical_digitized.csv"))
paper_lwp = paper_lwp[(paper_lwp[:, 1] .> 0.1) .& (paper_lwp[:, 1] .< 23.7), :]
paper_dwp = readcsv(joinpath(targets, "paper_dwp_pixel_trace.csv"))
function moving(x, y, centres, width)
    result = fill(NaN, length(centres))
    for (j, c) in enumerate(centres)
        a = c - width / 2
        b = c + width / 2
        integ = 0.0
        covered = 0.0
        (a < x[1] || b > x[end]) && continue
        for i = 1:(length(x)-1)
            isfinite(y[i]) && isfinite(y[i+1]) && x[i+1] - x[i] <= 2 / 60 + 1e-8 || continue
            lo = max(a, x[i])
            hi = min(b, x[i+1])
            hi > lo || continue
            yl = y[i] + (y[i+1] - y[i]) * (lo - x[i]) / (x[i+1] - x[i])
            yh = y[i] + (y[i+1] - y[i]) * (hi - x[i]) / (x[i+1] - x[i])
            integ += (yl + yh) / 2 * (hi - lo)
            covered += hi - lo
        end
        covered >= 0.95width && (result[j] = integ / covered)
    end
    return result
end
h = utc.(t0 .+ 60 .* (0:minutes))
M = reduce(hcat, [moving(h, Float64.(1:nrec .== n), h, 0.5) for n = 1:nrec])
obs_L = moving(paper_lwp[:, 1], paper_lwp[:, 2], h, 0.5)
obs_D = moving(paper_dwp[:, 1], paper_dwp[:, 2], h, 0.5)
supported = vec(all(isfinite, M; dims = 2))

# ---- native records ----
device_lwp_weights = on_n(lwp_weights)
copy_tendencies(m) =
    is_split(m) ? NamedTuple{keys(Gn(m))}(Tuple(copy(parent(g)) for g in values(Gn(m)))) : NamedTuple()
checkpoint_tendencies(s, m) =
    is_split(m) ? NamedTuple{keys(Gn(m))}(Tuple(on_n(s.G[n]) for n in keys(Gn(m)))) : NamedTuple()
function cloud_base(m)
    qc = Array(interior(m.microphysical_fields.ρqᶜˡ))[:, jt, :] ./ reshape(native.density, 1, :)
    return [something(findfirst(>(1e-5), qc[i, :]), 0) for i = 1:nx]
end

# Native chain from the window IC with the same block entry as the compiled block. Returns the one-minute
# records, optionally the cloud base at every record and the carried checkpoint at every record.
function native_records(x; bases = false, checkpoints = false)
    m = native_model
    native_ic!(m)
    lwp = [Float64(lwp_of(m, device_lwp_weights))]
    rain = [Array(rain_of(m))]
    base = bases ? [cloud_base(m)] : Vector{Int}[]
    saved_checkpoints = checkpoints ? [snapshot(m)] : typeof(snapshot(m))[]
    xd = on_n(x)
    for b = 1:nb
        L, R = block_primal(m, copy_tendencies(m), xd, native_block_inputs(b), dt)
        if b % per_record == 0
            push!(lwp, Float64(L))
            push!(rain, Array(R))
            bases && push!(base, cloud_base(m))
            checkpoints && push!(saved_checkpoints, snapshot(m))
        end
    end
    return (; lwp, rain, base, checkpoints = saved_checkpoints)
end

# ---- baseline: frozen cloud base, masks, DWP weights, objective ----
# Record checkpoints (host memory ≈ nrec carried states) are kept for P3 and for the minute-restart check.
restart_check = get(ENV, "ATLANTIC_RESTART_CHECK", "false") == "true"
# Diagnostic: run the reloaded single-block parity checks in a P2-only job (no reverse pass).
p2_reloaded_only = get(ENV, "ATLANTIC_P2_RELOADED", "false") == "true"
baseline_s = @elapsed baseline =
    native_records(zeros(number_of_controls); bases = true, checkpoints = "P3" in phases || "STG" in phases || "STGMEM" in phases || "STGOPT" in phases || "SFX" in phases || "SFXN" in phases || "SFXD" in phases || "LOC" in phases || restart_check || p2_reloaded_only)
frozen = reduce(hcat, baseline.base)                       # nx × nrec
ncols = [count(>(0), frozen[:, n]) for n = 1:nrec]
dwp_weights = zeros(nx, nz, nrec)   # per record: 1000 dz_k for k below the frozen base, / number of cloudy columns
for n = 1:nrec, i = 1:nx
    b = frozen[i, n]
    (b > 0 && ncols[n] > 0) || continue
    dwp_weights[i, 1:(b-1), n] .= 1000 .* dz[1:(b-1)] ./ ncols[n]
end
dwp_records(rain) = [ncols[n] > 0 ? sum(rain[n] .* dwp_weights[:, :, n]) : NaN for n = 1:nrec]
apply_M(y) = [supported[n] ? sum(M[n, :] .* y) : NaN for n = 1:nrec]
L_mask = supported .& isfinite.(obs_L) .& (h .>= 12.5)
D_mask = L_mask .& isfinite.(obs_D) .& isfinite.(apply_M(dwp_records(baseline.rain)))
ML = M[L_mask, :]
MD = M[D_mask, :]
function objective(r)
    rL = (ML * r.lwp .- obs_L[L_mask]) ./ 100
    rD = MD * replace(dwp_records(r.rain), NaN => 0.0) .- obs_D[D_mask]
    return (; J_LWP = mean(rL .^ 2), J_DWP = mean(rD .^ 2))
end
J_baseline = objective(baseline)
# Seeds: ∂J_LWP/∂(record LWP) and ∂J_DWP/∂(record DWP) at the baseline (J is quadratic in the records).
seed_L = (2 / count(L_mask)) .* (ML' * ((ML * baseline.lwp .- obs_L[L_mask]) ./ 100)) ./ 100
seed_D = (2 / count(D_mask)) .* (MD' * (MD * replace(dwp_records(baseline.rain), NaN => 0.0) .- obs_D[D_mask]))
record_of_block(b) = b % per_record == 0 ? b ÷ per_record + 1 : 0
# SFXD isolated-record objectives (distinct from the full-window MA30 objective): J_LWPrec = lwp[R] (record
# LWP, units of baseline.lwp) and J_DWPrec = dwp_records(rain)[R] (record transect DWP), R = ATLANTIC_SFXD_RECORD.
SFXD_RECORD = parse(Int, get(ENV, "ATLANTIC_SFXD_RECORD", string(nrec)))
function block_seed(b, component)
    n = record_of_block(b)
    n == 0 && return (0.0, zeros(nx, nz))
    component === :LWPrec && return (n == SFXD_RECORD ? 1.0 : 0.0, zeros(nx, nz))
    component === :DWPrec && return (0.0, n == SFXD_RECORD ? copy(dwp_weights[:, :, n]) : zeros(nx, nz))
    gL = component in (:LWP, :J) ? seed_L[n] : 0.0
    gD = component in (:DWP, :J) ? seed_D[n] .* dwp_weights[:, :, n] : zeros(nx, nz)
    return (gL, gD)
end
# Numerical check of the record seeds: central differences of the MA30 objective in single LWP records and
# single transect rain values (frozen masks/base/weights), against seed_L and seed_D .* dwp_weights.
let worst = Dict("LWP" => 0.0, "DWP" => 0.0)
    recs = findall(L_mask)[unique(round.(Int, range(1, count(L_mask); length = 5)))]
    for n in recs
        h = 1e-6 * max(abs(baseline.lwp[n]), 1.0)
        lp = copy(baseline.lwp); lp[n] += h; lm = copy(baseline.lwp); lm[n] -= h
        fd = (objective((; baseline..., lwp = lp)).J_LWP - objective((; baseline..., lwp = lm)).J_LWP) / 2h
        worst["LWP"] = max(worst["LWP"], abs(fd - seed_L[n]) / max(abs(seed_L[n]), eps()))
    end
    for n in findall(D_mask)[unique(round.(Int, range(1, count(D_mask); length = 5)))]
        w = seed_D[n] .* dwp_weights[:, :, n]
        i, k = Tuple(argmax(abs.(w)))
        h = 1e-6 * max(abs(baseline.rain[n][i, k]), 1e-6)
        rp = deepcopy(baseline.rain); rp[n][i, k] += h; rm = deepcopy(baseline.rain); rm[n][i, k] -= h
        fd = (objective((; baseline..., rain = rp)).J_DWP - objective((; baseline..., rain = rm)).J_DWP) / 2h
        worst["DWP"] = max(worst["DWP"], abs(fd - w[i, k]) / max(abs(w[i, k]), eps()))
    end
    results["seed_check_worst_rel"] = worst
    println("PHASE N seed check (central FD of J in single records vs seeds): ", worst)
end
# The seed of record 1 (window start) does not reach the controls; it is reported, not propagated.
results["baseline_native_s"] = baseline_s
results["J_LWP"] = J_baseline.J_LWP
results["J_DWP"] = J_baseline.J_DWP
results["J"] = J_baseline.J_LWP + J_baseline.J_DWP
results["nL"] = count(L_mask)
results["nD"] = count(D_mask)
results["utc_scored"] = [minimum(h[L_mask]), maximum(h[L_mask])]
results["record_utc"] = h
results["window_utc"] = [h[1], h[end]]
results["seed_record1_LWP_DWP"] = [seed_L[1], seed_D[1]]
results["mask_definition"] = "h >= 12.5 UTC, MA30 (0.5 h) support >= 95% without bridged gaps > 2 min, finite paper targets, finite baseline MA30 DWP; frozen per-column cloud base (qc > 1e-5 kg/kg) on transect j = nx÷2"
results["window_state"] = ENV["ATLANTIC_STATE"]
results["input"] = input
results["scope"] = "frozen-mask conditional derivative of the 13:30-15:00 UTC MA30 LWP+DWP objective; fixed native-spinup window IC (spinup dependence excluded); window-start Gn frozen for split ($(G1_MODE)); SST prescribed"
save_ma30()
serialize(
    joinpath(output, "ma30_baseline.jls"),
    (; baseline.lwp, baseline.rain, frozen, L_mask, D_mask, obs_L, obs_D, M, h, seed_L, seed_D, dwp_weights, J_baseline),
)
note("native MA30 baseline"; baseline_s, J_baseline, nL = count(L_mask), nD = count(D_mask))
println("PHASE N J_LWP=$(J_baseline.J_LWP) J_DWP=$(J_baseline.J_DWP) J=$(results["J"]) nL=$(count(L_mask)) nD=$(count(D_mask))")

# Minute-restart check: from the checkpoint at record k, rerun one minute natively and compare with record k+1.
function minute_entries(k)
    m = native_model
    entries = [baseline.checkpoints[k]]
    load!(m, baseline.checkpoints[k], put_native!)
    G = checkpoint_tendencies(baseline.checkpoints[k], m)
    xd = on_n(zeros(number_of_controls))
    for j = 1:per_record
        block_primal(m, G, xd, native_block_inputs((k - 1) * per_record + j), dt)
        G = copy_tendencies(m)
        j < per_record && push!(entries, snapshot(m))
    end
    return entries, compare_checkpoints(snapshot(m), baseline.checkpoints[k+1])
end
if restart_check
    for k in unique([1, (minutes + 1) ÷ 2, minutes])
        _, c = minute_entries(k)
        results["N_minute_restart_$(k)"] = Dict("state_worst_rel" => c.worst_state, "tendency_worst_rel" => c.worst_tendency, "finite" => c.all_finite)
        println("PHASE N minute $k native restart vs continuous: ", summary_line(c))
    end
    save_ma30()
end

# Native records with the controls active only from record k0 on: restart from the saved checkpoint at
# record k0 (bitwise equal to the continuous chain, N_minute_restart) and splice into the baseline records.
function native_suffix_records(x, k0)
    m = native_model
    s = baseline.checkpoints[k0]
    load!(m, s, put_native!)
    G = checkpoint_tendencies(s, m)
    xd = on_n(x)
    lwp = baseline.lwp[1:k0]
    rain = baseline.rain[1:k0]
    for b = ((k0 - 1) * per_record + 1):nb
        L, R = block_primal(m, G, xd, native_block_inputs(b), dt)
        G = copy_tendencies(m)
        if b % per_record == 0
            push!(lwp, Float64(L))
            push!(rain, Array(R))
        end
    end
    return (; lwp, rain)
end
# ---- SFXD native prerequisites (before any compile; stop and retain on failure) ----
# Objectives on suffix records r: full-window MA30 (J_LWP, J_DWP: the original masks, frozen base, seeds) and
# the isolated record R (J_LWPrec, J_DWPrec), saved distinctly.
sfxd_objectives(r) = (o = objective(r); (; J_LWP = o.J_LWP, J_DWP = o.J_DWP, J_LWPrec = r.lwp[SFXD_RECORD],
    J_DWPrec = dwp_records(r.rain)[SFXD_RECORD]))
const SFXD_COMPONENTS = (:J_LWP, :J_DWP, :J_LWPrec, :J_DWPrec)
const SFXD_SEEDS = Dict(:J_LWP => :LWP, :J_DWP => :DWP, :J_LWPrec => :LWPrec, :J_DWPrec => :DWPrec)
nestdiff(a, b) = eltype(a) <: AbstractArray ? maximum(nestdiff.(a, b)) : maximum(abs.(a .- b))
if "SFXD" in phases
    Ks_d = parse.(Int, split(get(ENV, "ATLANTIC_SFX_MINUTES", "1,2,3,4,5"), ","))
    k0s_d = [minutes - K + 1 for K in Ks_d]
    (1 <= SFXD_RECORD <= nrec) || error("ATLANTIC_SFXD_RECORD out of range")
    pre = Dict{String,Any}("record" => SFXD_RECORD, "record_utc" => h[SFXD_RECORD],
        "record_in_L_mask" => L_mask[SFXD_RECORD], "record_in_D_mask" => D_mask[SFXD_RECORD],
        "record_cloudy_columns" => ncols[SFXD_RECORD], "Ks" => Ks_d, "k0s" => k0s_d,
        "seed_check_worst_rel" => results["seed_check_worst_rel"],
        "units" => Dict("J_LWP" => "mean square of (M·lwp - obs)/100 over L_mask (dimensionless as in objective)",
            "J_DWP" => "mean square of (M·DWP - obs) over D_mask", "J_LWPrec" => "baseline.lwp record units",
            "J_DWPrec" => "dwp_records units (1000 dz-weighted transect rain / cloudy columns)",
            "controls" => INPUT_UNITS, "direction_scale" => INPUT_SCALE),
        "masks_fingerprint" => string(hash(Float64.(vcat(L_mask, D_mask, vec(frozen)))); base = 16))
    ok = SFXD_RECORD > (minutes - maximum(Ks_d) + 1) && ncols[SFXD_RECORD] > 0
    for (K, k0) in zip(Ks_d, k0s_d)
        z = zeros(number_of_controls)
        r0 = native_suffix_records(z, k0); r0b = native_suffix_records(z, k0)
        zd = Dict{String,Any}("lwp_vs_baseline" => nestdiff(r0.lwp, baseline.lwp), "rain_vs_baseline" => nestdiff(r0.rain, baseline.rain),
            "repeat_lwp" => nestdiff(r0.lwp, r0b.lwp), "repeat_rain" => nestdiff(r0.rain, r0b.rain),
            "prefix_identical" => r0.lwp[1:k0] == baseline.lwp[1:k0])
        s = baseline.checkpoints[k0]
        zd["entry_state_fingerprint"] = string(hash([s.state[n] for n in sort(collect(keys(s.state)))]); base = 16)
        zd["entry_has_Gn"] = !isempty(s.G)
        pre["K$(K)"] = zd
        global ok &= all(zd[k] == 0 for k in ("lwp_vs_baseline", "rain_vs_baseline", "repeat_lwp", "repeat_rain")) && zd["prefix_identical"]
        println("PHASE SFXD prereq K=$K k0=$k0 ", zd)
    end
    # Actual radiation-update evidence along the native zero-control suffix (longest K): per block, max change
    # of each radiation flux field relative to the previous block end.
    let m = native_model, k0 = minimum(k0s_d), s = baseline.checkpoints[minimum(k0s_d)]
        load!(m, s, put_native!); G = checkpoint_tendencies(s, m); xd = on_n(zeros(number_of_controls))
        prev = snapshot(m); upd = Int[]
        fluxkeys = [n for n in keys(prev.state) if occursin("flux", String(n))]
        for b = ((k0 - 1) * per_record + 1):nb
            block_primal(m, G, xd, native_block_inputs(b), dt); G = copy_tendencies(m)
            cur = snapshot(m)
            any(maximum(abs.(cur.state[n] .- prev.state[n])) > 0 for n in fluxkeys) && push!(upd, b)
            prev = cur
        end
        pre["radiation_update_blocks"] = upd
        pre["radiation_flux_fields"] = String.(fluxkeys)
        println("PHASE SFXD radiation flux fields changed at blocks ", upd)
    end
    pre["passed"] = ok
    results["SFXD_prereq"] = pre
    save_ma30()
    ok || (println("MA30_CHAIN_DONE (SFXD prerequisites FAILED; retained, no compile)"); exit())
end
# ---- native directional finite differences ----
fd = Dict{String,Any}()
if "FD" in phases
    fd_fields = String.(split(get(ENV, "ATLANTIC_FD_FIELDS", join(fields_in, ",")), ","))
    for f in fd_fields, ε in parse.(Float64, split(get(ENV, "ATLANTIC_FD_EPS", "1,0.3,0.1,0.03"), ","))
        v = direction(f)
        seconds = @elapsed begin
            Jp = objective(native_records(ε .* v))
            Jm = objective(native_records(-ε .* v))
        end
        dL = (Jp.J_LWP - Jm.J_LWP) / 2ε
        dD = (Jp.J_DWP - Jm.J_DWP) / 2ε
        fd["$f:$ε"] = Dict("dJ_LWP" => dL, "dJ_DWP" => dD, "dJ" => dL + dD, "seconds" => seconds)
        results["FD"] = fd
        save_ma30()
        println("PHASE FD $f:$ε dJ_LWP=$dL dJ_DWP=$dD dJ=$(dL + dD) seconds=$seconds")
    end
end
# ---- one bounded backtracking forcing update (native only) ----
# Requires (1) ATLANTIC_GRADIENT: input_gradient.jls written by a P3 run, whose directory also holds that run's
# ma30_chain.toml and ma30_baseline.jls; (2) ATLANTIC_GRADIENT_VALIDATION: a TOML written after review with
# approved = true, gradient_sha256 and evidence (the FD/Taylor result that validated this exact file).
# Provenance must match this run exactly: corrected-radiation commit, dynamics, nx, B, nb, G1 mode, window
# state and forcing sha256, masks, frozen cloud base, DWP weights and baseline J components (rel 1e-12).
# Controls x are physical perturbations per (z, knot) (K s-1, kg kg-1 s-1, m s-1); the step is taken in
# scale units δ = x ./ INPUT_SCALE: steepest descent in δ, max|δ| = ATLANTIC_UPD_STEP (default 1: 1 K/day,
# 1 g/kg/day, 1 mm/s, 0.1 m/s), clipped to |δ| <= ATLANTIC_UPD_BOUND (default 2); α = 1, 1/2, 1/4, 1/8 with Armijo J(x) <= J0 + 1e-4 ∇J·Δx.
# Every candidate, accepted or rejected, is saved. Written as a function: no soft-scope assignments.
const CORRECTED_RADIATION_COMMITS = ("937858a", "fe89890", get(ENV, "ATLANTIC_COMMIT", "unknown"))
function gradient_provenance_errors(gfile, gpath)
    gdir = dirname(gpath)
    gtoml = TOML.parsefile(joinpath(gdir, "ma30_chain.toml"))
    gbase = deserialize(joinpath(gdir, "ma30_baseline.jls"))
    err = String[]
    check(ok, msg) = ok || push!(err, msg)
    check(gfile.fields == fields_in, "fields $(gfile.fields) != $(fields_in)")
    check(length(gfile.dJ) == number_of_controls, "gradient length mismatch")
    check(get(gtoml, "commit", "") in CORRECTED_RADIATION_COMMITS, "gradient commit $(get(gtoml, "commit", "")) is not a corrected-radiation commit")
    for (k, v) in (("dynamics", String(ENV["ATLANTIC_DYNAMICS"])), ("nx", nx), ("B", B), ("nb", nb), ("block1_Gn", G1_MODE), ("substeps", SUBSTEPS_SETTING))
        check(get(gtoml, k, nothing) == v, "$k: gradient $(get(gtoml, k, nothing)) != current $v")
    end
    for k in ("P3_reseed_gradient_rel", "gradient_finite_nonzero")
        check(haskey(gtoml, k), "gradient run lacks $k")
    end
    check(get(gtoml, "gradient_finite_nonzero", false) == true, "gradient not finite/nonzero")
    for c in (gfile.dJ_LWP, gfile.dJ_DWP)
        check(all(isfinite, c) && any(!iszero, c), "a component gradient is not finite/nonzero")
    end
    check(gbase.L_mask == L_mask && gbase.D_mask == D_mask, "masks differ")
    check(gbase.frozen == frozen && gbase.dwp_weights == dwp_weights, "frozen cloud base / DWP weights differ")
    for c in (:J_LWP, :J_DWP)
        a, b = getproperty(gbase.J_baseline, c), getproperty(J_baseline, c)
        check(abs(a - b) <= 1e-12 * abs(b), "baseline $c differs: $a vs $b")
    end
    prov = joinpath(gdir, "input_gradient.provenance.toml")
    if isfile(prov)
        p = TOML.parsefile(prov)
        check(p["window_state_sha256"] == sha256_of(ENV["ATLANTIC_STATE"]), "window state sha256 differs")
        check(p["forcing_sha256"] == sha256_of(joinpath(input, "forcing.csv")), "forcing sha256 differs")
    else
        # No fallback: without the sidecar the forcing used by the gradient run cannot be bound to an immutable
        # hash (fe89890 runs did not log it; baseline J/mask equality does not establish input identity).
        push!(err, "no input_gradient.provenance.toml: forcing/window-state provenance unverifiable, refusing")
    end
    return err
end
function bounded_update()
    gpath = ENV["ATLANTIC_GRADIENT"]
    val = TOML.parsefile(ENV["ATLANTIC_GRADIENT_VALIDATION"])
    get(val, "approved", false) === true || error("gradient validation not approved")
    haskey(val, "evidence") || error("gradient validation lacks evidence")
    val["gradient_sha256"] == sha256_of(gpath) || error("validation gradient_sha256 does not match $gpath")
    gfile = deserialize(gpath)
    err = gradient_provenance_errors(gfile, gpath)
    isempty(err) || error("gradient provenance mismatch:\n  " * join(err, "\n  "))
    step = parse(Float64, get(ENV, "ATLANTIC_UPD_STEP", "1"))
    bound = parse(Float64, get(ENV, "ATLANTIC_UPD_BOUND", "2"))
    # x is in physical units (direction(f) carries INPUT_SCALE); step in scale units: Δx = s .* δ with δ
    # dimensionless, steepest descent in δ is -s .* g.
    s_vec = vcat([fill(INPUT_SCALE[f], nz * nk) for f in fields_in]...)
    g = gfile.dJ
    gs = g .* s_vec
    d = -gs ./ maximum(abs, gs)
    J0 = results["J"]
    cands = Any[]
    upd = Dict{String,Any}("gradient" => gpath, "gradient_sha256" => val["gradient_sha256"],
        "validation" => ENV["ATLANTIC_GRADIENT_VALIDATION"], "evidence" => val["evidence"],
        "step" => step, "bound" => bound, "J0" => J0, "candidates" => cands, "accepted_alpha" => "none")
    results["UPD"] = upd
    for α in (1.0, 0.5, 0.25, 0.125)
        x = s_vec .* clamp.(α * step .* d, -bound, bound)
        r = objective(native_records(x))
        J = r.J_LWP + r.J_DWP
        predicted = sum(g .* x)
        armijo = J <= J0 + 1e-4 * predicted
        push!(cands, Dict("alpha" => α, "J_LWP" => r.J_LWP, "J_DWP" => r.J_DWP, "J" => J,
            "predicted_dJ" => predicted, "max_abs_dx_scale_units" => maximum(abs, x ./ s_vec), "armijo" => armijo))
        serialize(joinpath(output, "update_candidate_alpha$(α).jls"),
            (; x, α, step, bound, r, fields = fields_in, z = zc, scale = INPUT_SCALE, units = INPUT_UNITS))
        println("PHASE UPD alpha=$α J_LWP=$(r.J_LWP) J_DWP=$(r.J_DWP) J=$J J0=$J0 predicted_dJ=$predicted armijo=$armijo")
        armijo && (upd["accepted_alpha"] = α)
        save_ma30()
        armijo && break
    end
    return upd
end
"UPD" in phases && bounded_update()

# ---- CAL: empirical native-loss calibration (NOT validated-gradient optimization; no AD, no UPD guard bypass) ----
# Gregory/Codex Nov24 authorization. Reduced basis: the documented uniform T and q directions direction(f)
# (INPUT_SCALE per scale unit: 1 K/day, 1 g/kg/day; height taper clamp(1 - z/3000, 0, 1); uniform over all active
# time knots; perturbation added to the base forcing). Search direction from EXISTING same-function full128
# native FD (ATLANTIC_CAL_G "T:g,q:g", dJ per scale unit), used only as a heuristic. Box: |Δ| <= ATLANTIC_CAL_BOX
# scale units (0.1 K/day, 0.1 g/kg/day) at every knot. Candidates accepted only on an actual native decrease of
# the SAME combined MA30 LWP+DWP objective (baseline masks, frozen base, weights, IC, Gⁿ, radiation, substeps)
# larger than the measured repeat/arithmetic floor; the accepted candidate is repeated independently.
if "CAL" in phases
    cal = Dict{String,Any}("kind" => "empirical native-loss calibration (not validated AD)", "fields" => ["T", "q"],
        "scales" => Dict(f => INPUT_SCALE[f] for f in ("T", "q")), "units" => Dict(f => INPUT_UNITS[f] for f in ("T", "q")),
        "basis" => "direction(f): INPUT_SCALE[f]*clamp(1 - z/3000, 0, 1): vertically TAPERED (1 at surface to 0 at 3 km), constant across active time knots",
        "active_knot_times_s" => results["active_knot_times_s"], "nz" => nz, "nk" => nk,
        "fd_source" => get(ENV, "ATLANTIC_CAL_FD_SOURCE", "unspecified"),
        "masks_fingerprint" => string(hash(Float64.(vcat(L_mask, D_mask, vec(frozen)))); base = 16),
        "forcing_sha256" => results["forcing_sha256"], "window_state_sha256" => results["window_state_sha256"],
        "substeps" => SUBSTEPS_SETTING, "dynamics" => String(ENV["ATLANTIC_DYNAMICS"]))
    g = Dict(String(first(split(kv, ":"))) => parse(Float64, last(split(kv, ":"))) for kv in split(ENV["ATLANTIC_CAL_G"], ","))
    box = parse(Float64, get(ENV, "ATLANTIC_CAL_BOX", "0.1"))
    alphas = parse.(Float64, split(get(ENV, "ATLANTIC_CAL_ALPHAS", "1,0.5,0.25,0.125"), ","))
    cal["fd_gradient_per_scale_unit"] = g; cal["box_scale_units"] = box; cal["alphas"] = alphas
    Jsum(o) = o.J_LWP + o.J_DWP
    J0 = J_baseline
    # baseline repeat (consistency and floor)
    r_rep = native_records(zeros(number_of_controls))
    Jrep = objective(r_rep)
    floor_ = max(abs(Jsum(Jrep) - Jsum(J0)), 1e3 * eps() * Jsum(J0))
    cal["baseline"] = Dict("J_LWP" => J0.J_LWP, "J_DWP" => J0.J_DWP, "J" => Jsum(J0))
    cal["baseline_repeat"] = Dict("J_LWP" => Jrep.J_LWP, "J_DWP" => Jrep.J_DWP, "J" => Jsum(Jrep),
        "lwp_max_diff" => maximum(abs.(r_rep.lwp .- baseline.lwp)), "bitwise" => r_rep.lwp == baseline.lwp && r_rep.rain == baseline.rain)
    cal["floor"] = floor_
    println("PHASE CAL baseline J=$(Jsum(J0)) repeat J=$(Jsum(Jrep)) floor=$floor_ bitwise=$(cal["baseline_repeat"]["bitwise"])")
    finite_rec(r) = all(isfinite, r.lwp) && all(a -> all(isfinite, a), r.rain)
    # Reconstructable forcing: full T/q input series as held by the native model after a run (base + increment;
    # parent arrays incl. halos), plus the increment on (z, active knot time) coordinates.
    forcing_now() = Dict(f => Array(parent(getproperty(input_series_of(native_model), Symbol(f)).data)) for f in ("T", "q"))
    coords = (; z = zc, ftimes, active, active_times_s = ftimes[active], series_note = "parent arrays (with halos) of input_series_of(m).T/.q, time axis = ftimes")
    serialize(joinpath(output, "cal_baseline_forcing.jls"), (; forcing = forcing_now(), coords, units = INPUT_UNITS))
    # Prerequisite gate: baseline and repeat finite, bitwise-consistent records.
    prereq = finite_rec(baseline) && finite_rec(r_rep) && cal["baseline_repeat"]["bitwise"] && isfinite(Jsum(J0))
    cal["prerequisite_passed"] = prereq
    if !prereq
        cal["stop_reason"] = "baseline/repeat not finite or not bitwise consistent"
        results["CAL"] = cal; save_ma30()
        println("PHASE CAL STOP prerequisite failed: ", cal["stop_reason"]); println("MA30_CHAIN_DONE (CAL prerequisite failed)"); exit()
    end
    s_vec = vcat([fill(INPUT_SCALE[f], nz * nk) for f in fields_in]...)
    function check_bounds(x)
        δ = x ./ s_vec
        per = Dict(f => maximum(abs.(blk(δ, i))) for (i, f) in enumerate(fields_in))
        ok = all(isfinite, x) && all(per[f] <= box * (1 + 1e-12) for f in ("T", "q")) &&
            all(per[f] == 0 for f in fields_in if !(f in ("T", "q")))
        return ok, per
    end
    # control-application check: the T/q directions change only their own blocks
    let (okT, _) = check_bounds(box .* direction("T")), (okq, _) = check_bounds(box .* direction("q"))
        cal["control_application_check"] = okT && okq
        (okT && okq) || error("CAL control-application/bounds check failed")
    end
    m_ = max(abs(g["T"]), abs(g["q"]))
    coef_comb = Dict("T" => -box * g["T"] / m_, "q" => -box * g["q"] / m_)
    plans = [("combined", coef_comb)]
    push!(plans, ("coordinate_T", Dict("T" => -box * sign(g["T"]), "q" => 0.0)))
    push!(plans, ("coordinate_q", Dict("T" => 0.0, "q" => -box * sign(g["q"]))))
    trials = Any[]; accepted = nothing
    for (name, coef) in plans, α in alphas
        x = α * coef["T"] .* direction("T") .+ α * coef["q"] .* direction("q")
        ok, per = check_bounds(x)
        ok || error("CAL candidate outside box: $per")
        t = @elapsed r = native_records(x)
        fin = all(isfinite, r.lwp) && all(a -> all(isfinite, a), r.rain)
        o = fin ? objective(r) : (; J_LWP = NaN, J_DWP = NaN)
        dJ = Jsum(o) - Jsum(J0)
        acc = fin && isfinite(dJ) && dJ < -floor_
        tr = Dict{String,Any}("plan" => name, "alpha" => α, "coef_scale_units" => Dict(k => α * v for (k, v) in coef),
            "max_abs_scale_units" => per, "finite" => fin, "J_LWP" => o.J_LWP, "J_DWP" => o.J_DWP, "J" => Jsum(o),
            "dJ" => dJ, "dJ_LWP" => o.J_LWP - J0.J_LWP, "dJ_DWP" => o.J_DWP - J0.J_DWP,
            "predicted_dJ_linear" => α * (coef["T"] * g["T"] + coef["q"] * g["q"]), "accepted" => acc, "seconds" => t)
        push!(trials, tr)
        println("PHASE CAL trial $name alpha=$α coefT=$(α*coef["T"]) coefq=$(α*coef["q"]) J=$(Jsum(o)) dJ=$dJ dJ_LWP=$(tr["dJ_LWP"]) dJ_DWP=$(tr["dJ_DWP"]) pred=$(tr["predicted_dJ_linear"]) accepted=$acc")
        flush(stdout)
        incr = Dict(f => reshape(blk(x, i), nz, nk) for (i, f) in enumerate(fields_in) if f in ("T", "q"))
        serialize(joinpath(output, "cal_trial_$(length(trials)).jls"), (; name, α, coef, x, increment_z_by_knot = incr,
            forcing = forcing_now(), coords, lwp = r.lwp, rain = r.rain, o))
        cal["trials"] = trials; results["CAL"] = cal; save_ma30()
        if acc
            r2 = native_records(x); o2 = objective(r2)
            rep_ok = finite_rec(r2) && isfinite(Jsum(o2)) && abs(Jsum(o2) - Jsum(J0) - dJ) <= floor_ && Jsum(o2) - Jsum(J0) < -floor_
            tr["repeat"] = Dict("J" => Jsum(o2), "J_LWP" => o2.J_LWP, "J_DWP" => o2.J_DWP, "consistent" => rep_ok,
                "bitwise" => r2.lwp == r.lwp && r2.rain == r.rain)
            println("PHASE CAL accepted-candidate repeat J=$(Jsum(o2)) consistent=$rep_ok bitwise=$(tr["repeat"]["bitwise"])")
            if rep_ok
                global accepted = (; name, α, coef, x)
                serialize(joinpath(output, "cal_accepted.jls"), (; name, α, coef, x, increment_z_by_knot = incr, forcing = forcing_now(), coords, fields = fields_in, z = zc, scales = INPUT_SCALE,
                    units = INPUT_UNITS, J0, J = o, repeat = o2, floor = floor_))
                break
            end
        end
    end
    cal["trials"] = trials
    cal["accepted"] = accepted === nothing ? "none" : Dict("plan" => accepted.name, "alpha" => accepted.α)
    cal["scope_note"] = "in-window empirical calibration of the fixed-IC 90-min objective; no observational generalization claimed"
    results["CAL"] = cal; save_ma30()
    println("PHASE CAL result accepted=$(cal["accepted"])")
    println("MA30_CHAIN_DONE (CAL)")
    exit()
end
# ---- SFXN: native suffix audit of saved suffix gradients (no compile) ----
# (a) zero-control suffix records vs baseline (and a repeat) at each k0; (b) one-sided Taylor residuals
# r(ε) = |J(εv) − J0 − ε·AD| per component for the saved AD (O(ε²) if AD is the derivative, O(ε) otherwise)
# and central FD at the extended ε list, with the same conditional IC (record checkpoint k0), Gⁿ, masks, seeds.
if "SFXN" in phases
    sg = deserialize(ENV["ATLANTIC_SFX_GRADIENTS"])
    eps_t = parse.(Float64, split(get(ENV, "ATLANTIC_TAYLOR_EPS", "1,0.3,0.1,0.03,0.01,0.003,0.001"), ","))
    sfxn = Dict{String,Any}()
    for (K, k0) in zip(sg.Ks, sg.k0s)
        z = zeros(number_of_controls)
        r0 = native_suffix_records(z, k0)
        r0b = native_suffix_records(z, k0)
        maxdiff(a, b) = eltype(a) <: AbstractArray ? maximum(maxdiff.(a, b)) : maximum(abs.(a .- b))
        zc0 = Dict("lwp_vs_baseline" => maxdiff(r0.lwp, baseline.lwp), "rain_vs_baseline" => maxdiff(r0.rain, baseline.rain),
            "repeat_lwp" => maxdiff(r0.lwp, r0b.lwp), "repeat_rain" => maxdiff(r0.rain, r0b.rain))
        J0 = objective(r0)
        println("PHASE SFXN K=$K k0=$k0 zero-control: ", zc0, " J0 vs baseline dLWP=$(J0.J_LWP - J_baseline.J_LWP) dDWP=$(J0.J_DWP - J_baseline.J_DWP)")
        kept = sg.kept["kept_$(k0)"]
        entry = Dict{String,Any}("zero_control" => zc0)
        for f in fields_in
            v = direction(f)
            ad = (; LWP = sum(kept[:LWP] .* v), DWP = sum(kept[:DWP] .* v))
            rows = Dict{String,Any}()
            for ε in eps_t
                Jp = objective(native_suffix_records(ε .* v, k0))
                Jm = objective(native_suffix_records(-ε .* v, k0))
                rL = abs(Jp.J_LWP - J0.J_LWP - ε * ad.LWP); rD = abs(Jp.J_DWP - J0.J_DWP - ε * ad.DWP)
                cL = (Jp.J_LWP - Jm.J_LWP) / 2ε; cD = (Jp.J_DWP - Jm.J_DWP) / 2ε
                rows[string(ε)] = Dict("taylor_LWP" => rL, "taylor_DWP" => rD, "central_LWP" => cL, "central_DWP" => cD)
                println("PHASE SFXN K=$K $f eps=$ε taylor_LWP=$rL taylor_DWP=$rD central_LWP=$cL central_DWP=$cD ad_LWP=$(ad.LWP) ad_DWP=$(ad.DWP)")
                flush(stdout)
            end
            entry[f] = Dict("ad_LWP" => ad.LWP, "ad_DWP" => ad.DWP, "eps" => rows)
            sfxn["K$(K)"] = entry
            results["SFXN"] = sfxn
            save_ma30()
        end
    end
    println("MA30_CHAIN_DONE (native suffix audit)")
    exit()
end
("P2" in phases || "P3" in phases || "LOC" in phases || "SFXD" in phases) || (println("MA30_CHAIN_DONE (native)"); exit())

# ---- compiled side ----
x0 = zeros(number_of_controls)
include("block_chain_reactant.jl")
const CSE_EXCLUDED = String.(split(strip(read(joinpath(@__DIR__, "cse_excluded_passes.txt"), String))))
opts = Reactant.CompileOptions(
    raise = true,
    raise_first = true,
    sync = true,
    excluded_passes = vcat(["concat_insert_dim_elementwise"], CSE_EXCLUDED),
)
let passes = Reactant.Compiler.optimization_passes(opts)
    occursin("cse_", passes) && error("a cse_* pattern survived excluded_passes")
    occursin(",cse,", passes) || error("standalone cse pass missing")
    results["excluded_passes"] = opts.excluded_passes
end
results["reactant_build_s"] = build
LAST_LOADED = Ref{Any}(nothing)   # entry snapshot last loaded into the compiled model (staged forward reuse)
load_compiled!(s) = (
    LAST_LOADED[] = s;
    load!(reactant_model, s, put_r!);
    is_split(reactant_model) && foreach(n -> put_r!(reactant_tendencies[n], s.G[n]), keys(reactant_tendencies))
)
record_relative(a, b) = maximum(abs.(a .- b)) / max(maximum(abs.(b)), eps())

pc = @elapsed cprimal = with_large_stack(
    () -> Reactant.@compile compile_options = opts block_primal(
        reactant_model, reactant_tendencies, reactant_controls, reactant_block_inputs(1), dt,
    )
)
results["primal_compile_s"] = pc
save_ma30()
note("compiled block primal"; pc)

# ---- LOC: matched one-minute localization (diagnostic; gates and thresholds unchanged) ----
# From the exact native record checkpoint k (entry state, clock, Gⁿ) and the same per-step SST/cos(zenith)
# schedule, four one-minute paths: native B60 block, native 60 chained one-step blocks, compiled B60 block
# (cprimal above) and compiled 60 chained one-step blocks (cprimal1, compiled in this process: executables
# are not persisted across jobs). Per-step field reports compare compiled-1 vs native-1; end-of-minute
# reports compare all pairs. Needs ATLANTIC_BLOCK=60.
step_inputs(inputs, k, j) = merge(inputs(k), (; sst = to_device(inputs)(sst_block(k)[j:j]),
    cosz = to_device(inputs)(cosz_block(k)[j:j]), stepidx = to_device(inputs)([1.0])))
to_device(inputs) = inputs === reactant_block_inputs ? on_r : on_n
function localize_minute!(cprimal1, k)
    m = native_model
    xd = on_n(x0)
    s = baseline.checkpoints[k]
    entry = Dict("time" => s.time, "iteration" => s.iteration, "block" => k,
        "sst" => sst_block(k), "cosz" => cosz_block(k))
    results["LOC_minute$(k)_entry"] = entry
    println("PHASE LOC minute $k entry time=$(s.time) iteration=$(s.iteration) cosz[1]=$(cosz_block(k)[1]) cosz[60]=$(cosz_block(k)[end])")
    load!(m, s, put_native!)
    block_primal(m, checkpoint_tendencies(s, m), xd, native_block_inputs(k), dt)
    n60 = snapshot(m)
    load!(m, s, put_native!)
    G = checkpoint_tendencies(s, m)
    n1 = Any[]
    n1cz = Any[]   # native cos(zenith) workspace after each step (the field report otherwise sees the terminal native workspace)
    for j = 1:B
        block_primal(m, G, xd, step_inputs(native_block_inputs, k, j), dt)
        G = copy_tendencies(m)
        push!(n1, snapshot(m))
        push!(n1cz, Array(cos_zenith_array(m)))
    end
    load_compiled!(s)
    cprimal(reactant_model, reactant_tendencies, reactant_controls, reactant_block_inputs(k), dt)
    c60 = snapshot(reactant_model)
    load_compiled!(s)
    worst = Float64[]
    c1last = nothing
    for j = 1:B
        j > 1 && is_split(reactant_model) &&
            foreach(n -> put_r!(reactant_tendencies[n], Array(parent(Gn(reactant_model)[n]))), keys(reactant_tendencies))
        cprimal1(reactant_model, reactant_tendencies, reactant_controls, step_inputs(reactant_block_inputs, k, j), dt)
        c1 = snapshot(reactant_model)
        c = compare_checkpoints(c1, n1[j])
        push!(worst, c.worst_state)
        rep = field_report(c1, n1[j], reactant_model, m)
        let cr = Array(cos_zenith_array(reactant_model))
            rep["cos_zenith_workspace"] = Dict("abs" => maximum(abs.(cr .- n1cz[j])), "compiled" => cr[1], "native" => n1cz[j][1])
        end
        rep["clock"] = Dict("time_c" => c1.time, "time_n" => n1[j].time, "iter_c" => c1.iteration, "iter_n" => n1[j].iteration)
        rep["finite"] = c.all_finite
        results["LOC_minute$(k)_step$(j)_c1_vs_n1"] = rep
        print_field_report("LOC minute $k step $j c1 vs n1 (iter $(c1.iteration) vs $(n1[j].iteration))", rep)
        j == B && (c1last = c1)
    end
    results["LOC_minute$(k)_c1_vs_n1_worst_state"] = worst
    # Reloaded single steps from the exact native step states (identical compiled/native input), with every
    # carried field printed at the probe cells (ATLANTIC_LOC_PROBE "i,j,k;i,j,k").
    probes = [parse.(Int, split(c, ",")) for c in split(get(ENV, "ATLANTIC_LOC_PROBE", ""), ";") if !isempty(c)]
    for j in parse.(Int, split(get(ENV, "ATLANTIC_LOC_RELOAD", ""), ",", keepempty = false))
        sj = j == 1 ? s : n1[j-1]
        load!(m, sj, put_native!)
        block_primal(m, checkpoint_tendencies(sj, m), xd, step_inputs(native_block_inputs, k, j), dt)
        nn = snapshot(m)
        load_compiled!(sj)
        cprimal1(reactant_model, reactant_tendencies, reactant_controls, step_inputs(reactant_block_inputs, k, j), dt)
        cc = snapshot(reactant_model)
        c = compare_checkpoints(cc, nn)
        rep = field_report(cc, nn, reactant_model, m)
        cb = compare_checkpoints(nn, n1[j])
        clock_ok = cc.time == nn.time && cc.iteration == nn.iteration && nn.time == n1[j].time && nn.iteration == n1[j].iteration
        rep["clock"] = Dict("time_c" => cc.time, "time_n" => nn.time, "iter_c" => cc.iteration, "iter_n" => nn.iteration, "matched" => clock_ok)
        rep["finite"] = c.all_finite && all(all(isfinite, a) for a in values(nn.state))
        results["LOC_minute$(k)_reload_step$(j)"] = rep
        println("PHASE LOC minute $k reloaded step $j state_worst_rel=$(c.worst_state) Gⁿ_worst_rel=$(c.worst_tendency) finite=$(rep["finite"]) clock_matched=$clock_ok (t $(cc.time)/$(nn.time) it $(cc.iteration)/$(nn.iteration)) native-bitwise-vs-chain state=$(cb.worst_state) Gⁿ=$(cb.worst_tendency)")
        print_field_report("LOC minute $k reloaded step $j", rep)
        # probe cells: the requested ones plus the argmax cell of the worst state field and of the worst Gⁿ field
        auto = Any[]
        for (kind, dd) in (("state", c.state_differences), ("G", c.tendency_differences))
            isempty(dd) && continue
            wn = argmax(dd); key = "$(kind):$(wn)"
            haskey(rep, key) && push!(auto, rep[key]["argmax"])
        end
        for p in unique(vcat(probes, auto))
            pin = CartesianIndex(Tuple(p))
            for (kind, src, dst, ent) in (("state", nn.state, cc.state, sj.state), ("G", nn.G, cc.G, sj.G)), (name, A) in src
                checkbounds(Bool, A, pin) || continue
                println("PHASE LOC probe minute $k step $j cell $p $kind:$name entry=$(ent[name][pin]) native=$(A[pin]) compiled=$(dst[name][pin]) diff=$(dst[name][pin] - A[pin])")
            end
        end
    end
    for (lab, a, b) in (("n1x60_vs_n60", n1[end], n60), ("c60_vs_n60", c60, n60), ("c1x60_vs_n60", c1last, n60), ("c60_vs_c1x60", c60, c1last))
        c = compare_checkpoints(a, b)
        rep = field_report(a, b, reactant_model, m)
        results["LOC_minute$(k)_$(lab)"] = rep
        println("PHASE LOC minute $k $lab state_worst_rel=$(c.worst_state) Gⁿ_worst_rel=$(c.worst_tendency) iter $(a.iteration) vs $(b.iteration) time $(a.time) vs $(b.time)")
        print_field_report("LOC minute $k $lab", rep)
    end
    save_ma30()
end

# Per-field parity detail: relative (to the reference max), absolute, reference max and location of the
# largest difference, for every carried field and Gⁿ, plus the solar workspace.
function field_report(cand, ref, mr, mn)
    rep = Dict{String,Any}()
    for (kind, A, Bt) in (("state", cand.state, ref.state), ("G", cand.G, ref.G))
        for n in keys(Bt)
            d = abs.(A[n] .- Bt[n])
            amax, loc = findmax(d)
            refmax = maximum(abs, Bt[n])
            rep["$(kind):$(n)"] = Dict("rel" => amax / max(refmax, eps()), "abs" => amax, "ref_max" => refmax,
                "argmax" => collect(Tuple(loc)), "ref_at_argmax" => Bt[n][loc], "cand_at_argmax" => A[n][loc])
        end
    end
    cr, cn = Array(cos_zenith_array(mr)), Array(cos_zenith_array(mn))
    rep["cos_zenith_workspace"] = Dict("abs" => maximum(abs.(cr .- cn)), "compiled" => cr[1], "native" => cn[1])
    return rep
end
function print_field_report(label, rep)
    top = sort([k for k in keys(rep) if haskey(rep[k], "rel")]; by = k -> -rep[k]["rel"])[1:min(5, end)]
    for k in top
        r = rep[k]
        println("PHASE P2F $label $k rel=$(r["rel"]) abs=$(r["abs"]) ref_max=$(r["ref_max"]) argmax=$(r["argmax"]) ref=$(r["ref_at_argmax"]) cand=$(r["cand_at_argmax"])")
    end
    println("PHASE P2F $label cos_zenith_workspace ", rep["cos_zenith_workspace"])
end
# Localization knobs (diagnostic only; gate thresholds unchanged): per-field reports for the first
# ATLANTIC_P2_FIELD_BLOCKS continuous blocks, reloaded blocks at ATLANTIC_P2_OFFSETS within each minute.
P2_FIELD_BLOCKS = parse(Int, get(ENV, "ATLANTIC_P2_FIELD_BLOCKS", "3"))
P2_OFFSETS = parse.(Int, split(get(ENV, "ATLANTIC_P2_OFFSETS", "1,16"), ","))
results["P2_field_blocks"] = P2_FIELD_BLOCKS
results["P2_offsets"] = P2_OFFSETS
# Cross-GPU diagnostic (diagnostic only; no gate effect): host snapshots of the compiled and native states, LWP and
# rain records at the continuous blocks in ATLANTIC_P2_DUMP_BLOCKS and at every reloaded block when
# ATLANTIC_P2_DUMP_RELOADED=true, written to <output>/p2dump/ with the GPU name, so matched A100/H100 runs can be
# compared state by state (compiled-vs-compiled, native-vs-native, and each against the other).
P2_DUMP_BLOCKS = Set(parse.(Int, filter(!isempty, split(get(ENV, "ATLANTIC_P2_DUMP_BLOCKS", ""), ","))))
P2_DUMP_RELOADED = get(ENV, "ATLANTIC_P2_DUMP_RELOADED", "false") == "true"
GPU_NAME = try strip(read(`nvidia-smi --query-gpu=name --format=csv,noheader`, String)) catch; "unknown" end
results["P2_dump_blocks"] = sort(collect(P2_DUMP_BLOCKS)); results["P2_dump_reloaded"] = P2_DUMP_RELOADED; results["gpu"] = GPU_NAME
function p2dump(kind, b, sr, sn, L, Ln, R, Rn; entry = nothing)
    d = joinpath(output, "p2dump"); mkpath(d)
    serialize(joinpath(d, "$(kind)_block$(b).jls"), (; kind, block = b, gpu = GPU_NAME, compiled = sr, native = sn,
        L = Float64(L), Ln = Float64(Ln), R = Array(R), Rn = Array(Rn), entry))
end
# Continuous lockstep from the window IC: native and compiled chains advance block by block, each carrying its
# own state (and Gⁿ), compared at every block end.
function lockstep!(steps)
    m = native_model
    native_ic!(m)
    load_compiled!(snapshot(m))
    xd = on_n(x0)
    for b = 1:steps
        Ln, Rn = block_primal(m, copy_tendencies(m), xd, native_block_inputs(b), dt)
        b > 1 && is_split(reactant_model) &&
            foreach(n -> put_r!(reactant_tendencies[n], Array(parent(Gn(reactant_model)[n]))), keys(reactant_tendencies))
        tb = @elapsed (L, R) = cprimal(reactant_model, reactant_tendencies, reactant_controls, reactant_block_inputs(b), dt)
        sr, sn = snapshot(reactant_model), snapshot(m)
        c = compare_checkpoints(sr, sn)
        b in P2_DUMP_BLOCKS && p2dump("continuous", b, sr, sn, L, Ln, R, Rn)
        if b <= P2_FIELD_BLOCKS
            rep = field_report(sr, sn, reactant_model, m)
            results["P2_continuous_fields_block$(b)"] = rep
            print_field_report("continuous block $b", rep)
        end
        rel_L = abs(Float64(L) - Float64(Ln)) / max(abs(Float64(Ln)), eps())
        rel_R = record_relative(Array(R), Array(Rn))
        results["P2_continuous_block$(b)"] = Dict(
            "lwp_rel" => rel_L, "rain_rel" => rel_R, "state_worst_rel" => c.worst_state,
            "tendency_worst_rel" => c.worst_tendency, "exec_s" => tb,
            "finite" => c.all_finite && isfinite(Float64(L)) && all(isfinite, Array(R)),
        )
        (b <= max(3, P2_FIELD_BLOCKS) || b % 30 == 0 || b == steps) &&
            println("PHASE P2c block $b compiled continuous vs native: lwp_rel=$rel_L rain_rel=$rel_R ", summary_line(c), " exec_s=$tb")
    end
    save_ma30()
end
# Reloaded single blocks 1 and 16 of the given minutes, from native entry states (needs the record checkpoints).
function reloaded!(minute_list)
    m = native_model
    xd = on_n(x0)
    for k in minute_list, j in unique(min.(P2_OFFSETS, per_record))   # block 1 of a minute includes a radiation update, block 16 not
        entries, _ = minute_entries(k)
        b = (k - 1) * per_record + j
        s = entries[j]
        load!(m, s, put_native!)
        Ln, Rn = block_primal(m, checkpoint_tendencies(s, m), xd, native_block_inputs(b), dt)
        load_compiled!(s)
        (L, R) = cprimal(reactant_model, reactant_tendencies, reactant_controls, reactant_block_inputs(b), dt)
        sr, sn = snapshot(reactant_model), snapshot(m)
        c = compare_checkpoints(sr, sn)
        P2_DUMP_RELOADED && p2dump("reloaded", b, sr, sn, L, Ln, R, Rn; entry = s)
        rep = field_report(sr, sn, reactant_model, m)
        results["P2_fields_block$(b)"] = rep
        print_field_report("reloaded block $b", rep)
        rel_L = abs(Float64(L) - Float64(Ln)) / max(abs(Float64(Ln)), eps())
        rel_R = record_relative(Array(R), Array(Rn))
        results["P2_block$(b)"] = Dict(
            "lwp_rel" => rel_L, "rain_rel" => rel_R, "state_worst_rel" => c.worst_state,
            "tendency_worst_rel" => c.worst_tendency,
            "finite" => c.all_finite && isfinite(Float64(L)) && all(isfinite, Array(R)),
        )
        println("PHASE P2 block $b (minute $k, block $j, reloaded) compiled vs native: lwp_rel=$rel_L rain_rel=$rel_R ", summary_line(c))
    end
    save_ma30()
end
if "LOC" in phases
    B == 60 || error("LOC needs ATLANTIC_BLOCK=60")
    pc1 = @elapsed cprimal1 = with_large_stack(
        () -> Reactant.@compile compile_options = opts block_primal(
            reactant_model, reactant_tendencies, reactant_controls, step_inputs(reactant_block_inputs, 1, 1), dt,
        )
    )
    results["LOC_primal1_compile_s"] = pc1
    note("compiled one-step primal (LOC)"; pc1)
    for k in parse.(Int, split(get(ENV, "ATLANTIC_LOC_MINUTES", "2,30"), ","))
        localize_minute!(cprimal1, k)
    end
    println("MA30_CHAIN_DONE (LOC)")
    exit(0)
end
lockstep!(min(nb, parse(Int, get(ENV, "ATLANTIC_P2_STEPS", "120"))))
("P3" in phases || "STG" in phases || "STGMEM" in phases || "STGOPT" in phases || "SFX" in phases || "SFXD" in phases || p2_reloaded_only) && reloaded!(parse.(Int, split(get(ENV, "ATLANTIC_P2_MINUTES", join(unique([1, 2, minutes ÷ 3, (minutes + 1) ÷ 2, minutes - 1, minutes]), ",")), ",")))

# Gate. The reverse pass starts every block VJP from a native entry state, so the reloaded single-block
# comparisons carry the parity tolerance (1e-8). The continuous lockstep measures how compiled/native
# roundoff differences grow when the compiled chain carries its own state; it has its own tolerance
# (ATLANTIC_CONTINUOUS_TOL, default 1e-7). 20285 (nx8 split): reloaded ≤ 5e-12 state and 3e-10 Gⁿ, continuous
# Gⁿ grew steadily from 6e-11 (block 1) to 1.008e-8 (block 118), over the earlier 1e-8 limit.
parity_tolerance = parse(Float64, get(ENV, "ATLANTIC_PARITY_TOL", "1e-8"))
record_tolerance = parse(Float64, get(ENV, "ATLANTIC_RECORD_TOL", "1e-8"))
continuous_tolerance = parse(Float64, get(ENV, "ATLANTIC_CONTINUOUS_TOL", "1e-7"))
within(e, tol, rtol) = e["finite"] && e["state_worst_rel"] <= tol && e["tendency_worst_rel"] <= tol &&
    e["lwp_rel"] <= rtol && e["rain_rel"] <= rtol
reloaded_entries = [v for (k, v) in results if startswith(k, "P2_block")]
continuous_entries = [v for (k, v) in results if startswith(k, "P2_continuous_block")]
parity_passed = !isempty(reloaded_entries) && !isempty(continuous_entries) &&
    all(e -> within(e, parity_tolerance, record_tolerance), reloaded_entries) &&
    all(e -> within(e, continuous_tolerance, continuous_tolerance), continuous_entries)
results["parity_tolerance"] = parity_tolerance
results["record_tolerance"] = record_tolerance
results["continuous_tolerance"] = continuous_tolerance
results["parity_gate_passed"] = parity_passed
save_ma30()
println("PHASE GATE parity_passed=$parity_passed reloaded_tolerance=$parity_tolerance continuous_tolerance=$continuous_tolerance")
# Revised gate (ATLANTIC_P2_GATE=revised-continuous; Gregory, Nov29): the original verdict above is always computed,
# saved and printed unchanged. The revised gate keeps every reloaded single-block check at the original tolerances
# (the reverse pass starts each block VJP from a native entry state) and requires the continuous lockstep to be
# finite with LWP/rain at the original continuous tolerance, but bounds the continuous STATE/tendency drift by
# ATLANTIC_REVISED_CONTINUOUS_TOL (default 1e-6), covering the accepted one-cell ρnᶜˡ drift (~1.2e-7, H100).
# Outputs produced under it are labelled gate=revised-continuous and are never validated full-window gradients.
gate_mode = get(ENV, "ATLANTIC_P2_GATE", "original")
gate_mode in ("original", "revised-continuous") || error("unknown ATLANTIC_P2_GATE=$gate_mode")
revised_continuous_tolerance = parse(Float64, get(ENV, "ATLANTIC_REVISED_CONTINUOUS_TOL", "1e-6"))
revised_passed = !isempty(reloaded_entries) && !isempty(continuous_entries) &&
    all(e -> within(e, parity_tolerance, record_tolerance), reloaded_entries) &&
    all(e -> within(e, revised_continuous_tolerance, continuous_tolerance), continuous_entries)
results["gate_mode"] = gate_mode
results["revised_continuous_tolerance"] = revised_continuous_tolerance
results["revised_gate_passed"] = revised_passed
results["continuous_state_worst_rel_max"] = maximum(e -> e["state_worst_rel"], continuous_entries; init = NaN)
gate_open = gate_mode == "original" ? parity_passed : revised_passed
results["reverse_gate_open"] = gate_open
save_ma30()
println("PHASE GATE mode=$gate_mode original_passed=$parity_passed revised_passed=$revised_passed revised_continuous_tolerance=$revised_continuous_tolerance continuous_state_worst_max=$(results["continuous_state_worst_rel_max"]) reverse_open=$gate_open")
(("P3" in phases || "STG" in phases || "STGMEM" in phases || "STGOPT" in phases || "SFX" in phases || "SFXD" in phases) && gate_open) || (println("MA30_CHAIN_DONE (no reverse)"); exit())

# ---- SFXD matched native/compiled suffix primal evidence and FD on both maps (before the VJP compile) ----
function compiled_suffix_records(x, k0)
    load_compiled!(baseline.checkpoints[k0])
    xr = on_r(x)
    lwp = baseline.lwp[1:k0]; rain = baseline.rain[1:k0]
    for b = ((k0 - 1) * per_record + 1):nb
        b > (k0 - 1) * per_record + 1 && is_split(reactant_model) &&
            foreach(n -> put_r!(reactant_tendencies[n], Array(parent(Gn(reactant_model)[n]))), keys(reactant_tendencies))
        (L, R) = cprimal(reactant_model, reactant_tendencies, xr, reactant_block_inputs(b), dt)
        b % per_record == 0 && (push!(lwp, Float64(L)); push!(rain, Array(R)))
    end
    return (; lwp, rain)
end
sfxd_eps = parse.(Float64, split(get(ENV, "ATLANTIC_TAYLOR_EPS", "1,0.3,0.1,0.03,0.01,0.003,0.001"), ","))
sfxd_fd = Dict{String,Any}()
if "SFXD" in phases
    for (K, k0) in zip(Ks_d, k0s_d)
        z = zeros(number_of_controls)
        rn = native_suffix_records(z, k0); rc = compiled_suffix_records(z, k0); rc2 = compiled_suffix_records(z, k0)
        on0 = sfxd_objectives(rn); oc0 = sfxd_objectives(rc)
        pe = Dict{String,Any}("lwp_compiled_vs_native" => nestdiff(rc.lwp, rn.lwp), "rain_compiled_vs_native" => nestdiff(rc.rain, rn.rain),
            "compiled_repeat_lwp" => nestdiff(rc.lwp, rc2.lwp), "compiled_repeat_rain" => nestdiff(rc.rain, rc2.rain),
            "objectives_native" => Dict(String(c) => getfield(on0, c) for c in SFXD_COMPONENTS),
            "objectives_compiled" => Dict(String(c) => getfield(oc0, c) for c in SFXD_COMPONENTS))
        println("PHASE SFXD K=$K compiled-vs-native zero-control suffix primal: ", pe)
        entry = Dict{String,Any}("primal" => pe)
        for f in fields_in
            v = direction(f); rows = Dict{String,Any}()
            for ε in sfxd_eps
                np = sfxd_objectives(native_suffix_records(ε .* v, k0)); nm = sfxd_objectives(native_suffix_records(-ε .* v, k0))
                cp = sfxd_objectives(compiled_suffix_records(ε .* v, k0)); cm = sfxd_objectives(compiled_suffix_records(-ε .* v, k0))
                row = Dict{String,Any}()
                for c in SFXD_COMPONENTS
                    row[String(c)] = Dict("native_central" => (getfield(np, c) - getfield(nm, c)) / 2ε,
                        "compiled_central" => (getfield(cp, c) - getfield(cm, c)) / 2ε,
                        "native_plus_minus_J0" => getfield(np, c) - getfield(on0, c),
                        "compiled_plus_minus_J0" => getfield(cp, c) - getfield(oc0, c))
                end
                rows[string(ε)] = row
                println("PHASE SFXD FD K=$K $f eps=$ε ", join(("$(c): n=$(row[String(c)]["native_central"]) c=$(row[String(c)]["compiled_central"])" for c in SFXD_COMPONENTS), " "))
                flush(stdout)
            end
            entry[f] = rows
            sfxd_fd["K$(K)"] = entry
            results["SFXD_fd"] = sfxd_fd
            save_ma30()
        end
    end
end

# ---- reverse sweeps ----
model_adjoint = Enzyme.make_zero(reactant_model)
tendency_adjoint = is_split(reactant_model) ? map(g -> on_r(zeros(size(parent(g)))), reactant_tendencies) : NamedTuple()
adjoint_of_carried() = (;
    state = NamedTuple{keys(carried(reactant_model))}(
        Tuple(on_r(Array(interior(f))) for f in values(carried(model_adjoint))),
    ),
    G = is_split(reactant_model) ?
        NamedTuple{keys(tendency_adjoint)}(Tuple(on_r(Array(parent(g))) for g in values(tendency_adjoint))) :
        NamedTuple(),
)
host(λ) = (; state = map(Array, λ.state), G = map(Array, λ.G))
relative_tree(a, b) = maximum(
    maximum(abs.(x .- y)) / max(maximum(abs.(y)), eps()) for (x, y) in zip((values(a.state)..., values(a.G)...), (values(b.state)..., values(b.G)...))
)
sum_tree(a, b) = (; state = map(+, a.state, b.state), G = map(+, a.G, b.G))

# Reverse through `minute_list` (descending), one VJP per block and component, from the native entry states
# recomputed per minute. `vjp` is the compiled VJP or, for the dry run, a stub with the same signature.
# Returns the accumulated control gradients and the adjoint carried into the earliest block.
function reverse_sweeps(vjp, minute_list, components; λ_start = nothing, checks = false, keep = Int[], norms = Dict(), block_norms = nothing)
    grad = Dict(c => zeros(number_of_controls) for c in components)
    λ = Dict(c => (λ_start === nothing ? λ0 : λ_start[c]) for c in components)
    exec = Float64[]
    for k in minute_list
        entries, restart = minute_entries(k)
        results["P3_minute_restart_worst"] = max(get(results, "P3_minute_restart_worst", 0.0), restart.worst_state, restart.worst_tendency)
        for j = per_record:-1:1
            b = (k - 1) * per_record + j
            for c in components
                load_compiled!(entries[j])
                gL, gD = block_seed(b, c)
                t = @elapsed begin
                    vjp(reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                        control_adjoint, reactant_block_inputs(b, gL, gD), λ[c], dt)
                    g = Array(control_adjoint)          # synchronizes
                end
                push!(exec, t)
                if checks && c == first(components) && j == per_record
                    load_compiled!(entries[j])
                    vjp(reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                        control_adjoint, reactant_block_inputs(b, gL, gD), λ[c], dt)
                    results["P3_repeat_block_bitwise"] = Array(control_adjoint) == g
                    results["P3_repeat_block_max_abs"] = maximum(abs.(Array(control_adjoint) .- g))
                end
                grad[c] .+= g
                λ[c] = adjoint_of_carried()
                if block_norms !== nothing && vjp !== stub_vjp
                    hb = host(λ[c])
                    block_norms["b$(b)_$(c)"] = Dict("control_increment_norm" => sqrt(sum(abs2, g)),
                        "lambda_state" => Dict(String(n) => sqrt(sum(abs2, a)) for (n, a) in pairs(hb.state)),
                        "lambda_G" => Dict(String(n) => sqrt(sum(abs2, a)) for (n, a) in pairs(hb.G)),
                        "finite" => all(isfinite, g) && all(a -> all(isfinite, a), values(hb.state)))
                end
            end
        end
        if vjp !== stub_vjp && k in keep
            norms["kept_$(k)"] = Dict(c => copy(grad[c]) for c in components)
        end
        if vjp !== stub_vjp && get(ENV, "ATLANTIC_P3_NORMS", "false") == "true"
            for c in components
                h = host(λ[c])
                norms["minute_$(k)_$(c)"] = Dict("gradient_norm" => sqrt(sum(abs2, grad[c])),
                    "lambda_state" => Dict(String(n) => sqrt(sum(abs2, a)) for (n, a) in pairs(h.state)),
                    "lambda_G" => Dict(String(n) => sqrt(sum(abs2, a)) for (n, a) in pairs(h.G)))
            end
        end
        # Flushed per-minute progress; partial gradients and host adjoints every 10 minutes (not used by the
        # stub dry run, whose results are discarded).
        if vjp !== stub_vjp
            results["P3_progress"] = Dict("minute" => k, "components" => String.(collect(components)),
                "executions" => length(exec), "elapsed_exec_s" => sum(exec),
                "gradient_norm" => Dict(String(c) => sqrt(sum(abs2, grad[c])) for c in components),
                "finite" => all(c -> all(isfinite, grad[c]), components), "utc" => string(now(UTC)))
            save_ma30()
            println("PHASE P3 progress minute=$k executions=$(length(exec)) exec_s=$(round(sum(exec); digits = 1))")
            flush(stdout)
            k % 10 == 1 && serialize(joinpath(output, "P3_partial.jls"),
                (; minute = k, components, grad, λ = Dict(c => host(λ[c]) for c in components)))
        end
    end
    return grad, λ, exec
end

# Stub dry run of the reverse code path (last minute) before the VJP compile: catches harness errors cheaply.
stub_vjp(args...) = nothing
dry = @elapsed reverse_sweeps(stub_vjp, [minutes], (:LWP, :DWP); checks = true)
delete!(results, "P3_repeat_block_bitwise"); delete!(results, "P3_repeat_block_max_abs")
results["P3_dry_run_s"] = dry
save_ma30()
note("reverse dry run passed"; dry)

# ATLANTIC_VJP = monolithic (default) | staged (block_chain_staged.jl: host-checkpointed piece VJPs, B = 1 anelastic).
VJP_MODE = get(ENV, "ATLANTIC_VJP", "monolithic")
results["vjp_mode"] = VJP_MODE
if VJP_MODE == "monolithic"
    vc = @elapsed cvjp = with_large_stack(
        () -> Reactant.@compile compile_options = opts vjp!(
            reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls, control_adjoint,
            reactant_block_inputs(1, 1.0, aD[1]), λ0, dt,
        )
    )
    results["vjp_compile_s"] = vc
    save_ma30()
    note("compiled block VJP"; vc)
end
if VJP_MODE == "staged" || "STG" in phases
    include("block_chain_staged.jl")
    VJP_MODE == "staged" && (cvjp = get(ENV, "ATLANTIC_STG_FAST", "false") == "true" ? staged_vjp_fast : staged_vjp)
    results["staged_fast"] = cvjp === staged_vjp_fast
    results["device_memory_after_staged_compile"] = Dict(String(n) => getfield(Reactant.XLA.allocatorstats(), n)
        for n in fieldnames(typeof(Reactant.XLA.allocatorstats())) if getfield(Reactant.XLA.allocatorstats(), n) isa Number)
    save_ma30()
end

# ---- STG: staged versus monolithic block VJP (requires ATLANTIC_VJP=monolithic) ----
# One block: primal output (all carried fields) and one VJP (control cotangent, carried-state cotangent);
# then the chained reverse over the minutes in ATLANTIC_STG_MINUTES for LWP and DWP. Diagnostic: numbers
# are recorded, no gate is applied and nothing here validates a gradient.
# ---- STGOPT: optimized staged VJP (shared primal-only forward) against the legacy staged VJP on the same blocks ----
if "STGOPT" in phases
    VJP_MODE == "staged" || error("STGOPT needs ATLANTIC_VJP=staged")
    relerr_(a, b) = maximum(abs.(a .- b)) / max(maximum(abs, b), floatmin())
    opt = Dict{String, Any}()
    entries, _ = minute_entries(minutes)
    λc = Dict(c => λ0 for c in (:LWP, :DWP))
    for j = per_record:-1:(per_record - parse(Int, get(ENV, "ATLANTIC_STGOPT_BLOCKS", "3")) + 1)
        b = (minutes - 1) * per_record + j
        for c in (:LWP, :DWP)
            gL, gD = block_seed(b, c)
            r = Dict{Symbol, Any}()
            for (lab, f) in ((:legacy, staged_vjp), (:fast, staged_vjp_fast))
                load_compiled!(entries[j])
                t = @elapsed (f(reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                    control_adjoint, reactant_block_inputs(b, gL, gD), λc[c], dt); g = Array(control_adjoint))
                r[lab] = (; g, λ = host(adjoint_of_carried()), λd = adjoint_of_carried(), t,
                    state = Dict(n => Array(interior(fl)) for (n, fl) in pairs(carried(reactant_model))))
            end
            L, F = r[:legacy], r[:fast]
            opt["b$(b)_$(c)"] = Dict("control_bitwise" => F.g == L.g, "control_rel" => relerr_(F.g, L.g),
                "lambda_bitwise" => all(n -> F.λ.state[n] == L.λ.state[n], keys(L.λ.state)),
                "lambda_rel" => Dict(String(n) => relerr_(F.λ.state[n], L.λ.state[n]) for n in keys(L.λ.state)),
                "output_state_bitwise" => all(n -> F.state[n] == L.state[n], keys(L.state)),
                "output_state_rel" => maximum(relerr_(F.state[n], L.state[n]) for n in keys(L.state)),
                "exec_s" => [L.t, F.t])
            λc[c] = L.λd
            note("STGOPT"; b, c, d = opt["b$(b)_$(c)"])
        end
    end
    opt["timing_legacy"] = Dict(String(k) => v for (k, v) in STG_T[:legacy])
    opt["timing_fast"] = Dict(String(k) => v for (k, v) in STG_T[:fast])
    results["STGOPT"] = opt; save_ma30()
end

if "STG" in phases
    VJP_MODE == "monolithic" || error("STG compares against the monolithic VJP")
    relerr(a, b) = maximum(abs.(a .- b)) / max(maximum(abs, b), floatmin())
    stg = Dict{String, Any}()
    k1 = parse(Int, first(split(get(ENV, "ATLANTIC_STG_MINUTES", "1"), ",")))
    entries, _ = minute_entries(k1)
    b = (k1 - 1) * per_record + per_record
    gL, gD = block_seed(b, :DWP)
    λr = (; state = NamedTuple{keys(λ0.state)}(Tuple(on_r(randn(MersenneTwister(7), size(a)...) ./ length(a)) for a in values(λ0.state))), G = λ0.G)
    out = Dict{Symbol, Any}()
    for (label, f) in (("monolithic", cvjp), ("staged", staged_vjp), ("monolithic_repeat", cvjp), ("staged_repeat", staged_vjp))
        load_compiled!(entries[per_record])
        t = @elapsed (f(reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
            control_adjoint, reactant_block_inputs(b, gL, gD), λr, dt); g = Array(control_adjoint))
        out[Symbol(label)] = (; g, λ = host(adjoint_of_carried()),
            state = Dict(n => Array(interior(f)) for (n, f) in pairs(carried(reactant_model))), t)
        stg["exec_s_" * label] = t
    end
    M, S = out[:monolithic], out[:staged]
    absdiff(a, b) = maximum(abs.(a .- b))
    for (lab, X, R) in (("monolithic", out[:monolithic_repeat], M), ("staged", out[:staged_repeat], S))
        stg["repeat_$(lab)"] = Dict("control_max_abs" => absdiff(X.g, R.g), "control_rel" => relerr(X.g, R.g),
            "state_bitwise" => all(n -> X.state[n] == R.state[n], keys(R.state)),
            "lambda_max_abs" => Dict(String(n) => absdiff(X.λ.state[n], R.λ.state[n]) for n in keys(R.λ.state)))
    end
    # carried-state cotangent differences with absolute sizes, denominators, location and the entry state there
    entry_state = entries[per_record]
    function lambda_detail(Sλ, Mλ)
        d = Dict{String, Any}()
        for n in keys(Mλ)
            δ = abs.(Sλ[n] .- Mλ[n]); i = argmax(δ)
            d[String(n)] = Dict("max_abs" => δ[i], "mono_max_abs" => maximum(abs, Mλ[n]), "staged_max_abs" => maximum(abs, Sλ[n]),
                "argmax" => collect(Tuple(i)), "mono_at" => Mλ[n][i], "staged_at" => Sλ[n][i],
                "cells_differing" => count(δ .> 0), "cells_rel_gt_1e-6" => count(δ .> 1e-6 .* maximum(abs, Mλ[n])))
        end
        return d
    end
    stg["lambda_detail_single_block"] = lambda_detail(S.λ.state, M.λ.state)
    stg["block"] = b
    stg["monolithic_repeat_bitwise"] = out[:monolithic_repeat].g == M.g
    stg["staged_repeat_bitwise"] = out[:staged_repeat].g == S.g
    stg["primal_state_rel"] = Dict(String(n) => relerr(S.state[n], M.state[n]) for n in keys(M.state))
    stg["primal_state_bitwise"] = all(n -> S.state[n] == M.state[n], keys(M.state))
    stg["control_cotangent_rel"] = relerr(S.g, M.g)
    stg["control_cotangent_norms"] = [sqrt(sum(abs2, M.g)), sqrt(sum(abs2, S.g))]
    stg["state_cotangent_rel"] = Dict(String(n) => relerr(S.λ.state[n], M.λ.state[n]) for n in keys(M.λ.state))
    results["STG"] = stg; save_ma30(); note("STG single block"; stg)
    mins = parse.(Int, split(get(ENV, "ATLANTIC_STG_MINUTES", "1"), ","))
    gm, λm, em = reverse_sweeps(cvjp, mins, (:LWP, :DWP))
    gs, λs, es = reverse_sweeps(staged_vjp, mins, (:LWP, :DWP))
    for c in (:LWP, :DWP)
        stg["chain_$(c)_gradient_rel"] = relerr(gs[c], gm[c])
        stg["chain_$(c)_gradient_norms"] = [sqrt(sum(abs2, gm[c])), sqrt(sum(abs2, gs[c]))]
        hm, hs = host(λm[c]), host(λs[c])
        stg["chain_$(c)_lambda_rel"] = Dict(String(n) => relerr(hs.state[n], hm.state[n]) for n in keys(hm.state))
    end
    stg["chain_minutes"] = mins; stg["chain_exec_s"] = [sum(em), sum(es)]
    for c in (:LWP, :DWP)
        stg["lambda_detail_chain_$(c)"] = lambda_detail(host(λs[c]).state, host(λm[c]).state)
    end
    # Per-block one-step comparison along minute k1 (LWP): both VJPs from the same entry state and the same
    # incoming λ (monolithic chain), so each block's own staged/monolithic difference is isolated from accumulation.
    per_block = Dict{String, Any}()
    let λc = λ0
        for j = per_record:-1:1
            bb = (k1 - 1) * per_record + j
            gL, gD = block_seed(bb, :LWP)
            r = Dict{Symbol, Any}()
            for (lab, f) in ((:m, cvjp), (:s, staged_vjp))
                load_compiled!(entries[j])
                f(reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                    control_adjoint, reactant_block_inputs(bb, gL, gD), λc, dt)
                r[lab] = (; g = Array(control_adjoint), λ = host(adjoint_of_carried()), λd = adjoint_of_carried())
            end
            per_block["b$(bb)"] = Dict("control_rel" => relerr(r[:s].g, r[:m].g),
                "lambda_rel" => Dict(String(n) => relerr(r[:s].λ.state[n], r[:m].λ.state[n]) for n in keys(r[:m].λ.state)),
                "lambda_max_abs" => Dict(String(n) => absdiff(r[:s].λ.state[n], r[:m].λ.state[n]) for n in keys(r[:m].λ.state)))
            λc = r[:m].λd
        end
    end
    stg["per_block_LWP"] = per_block
    # Native finite-difference arbiter for the one-block carried-state cotangent (last block of minute k1, LWP
    # seed only, zero incoming λ): central differences of gL·LWP from the native block primal along random
    # directions v restricted to one field's interior, against <λ, v> from each VJP. Directions cover every cell.
    let j = per_record, bb = (k1 - 1) * per_record + per_record
        gL, gD = block_seed(bb, :LWP)
        r = Dict{Symbol, Any}()
        for (lab, f) in ((:m, cvjp), (:s, staged_vjp))
            load_compiled!(entries[j])
            f(reactant_model, model_adjoint, reactant_tendencies, tendency_adjoint, reactant_controls,
                control_adjoint, reactant_block_inputs(bb, gL, gD), λ0, dt)
            r[lab] = host(adjoint_of_carried()).state
        end
        # Perturbations are applied to the entry snapshot's interior (parent array, halos unchanged), so the
        # native and the compiled primal start from bitwise the same perturbed state and refresh halos/caches
        # through the same entry sequence. Directions (978f209's additive field-max directions crossed zero in
        # clear cells; 24106: cloud FD −1.55e-6 vs AD −4.7e-6/−5.0e-6, momentum agreed):
        #   mult: v = r ⊙ field, r ~ U(−1, 1): sign-preserving, zeros stay zero (admissible for |ε| < 1)
        #   cell: unit perturbation (scaled by the local value) at the cell of largest |λ_s − λ_m| and at the
        #         cell of largest |λ_m|
        nm = native_model; xd = on_n(x0); s0 = entries[j]
        function perturbed(n, v, ε)
            st = Dict(k => copy(a) for (k, a) in s0.state)
            P = st[n]; N = size(v); o = (size(P) .- N) .÷ 2
            I = map((oi, ni) -> (oi + 1):(oi + ni), o, N)
            P[I...] .+= ε .* v
            return (; s0..., state = st), minimum(P[I...]), count(P[I...] .< 0)
        end
        function Jboth(n, v, ε)
            sp, mn, neg = perturbed(n, v, ε)
            load!(nm, sp, put_native!)
            Ln, _ = block_primal(nm, checkpoint_tendencies(sp, nm), xd, native_block_inputs(bb, gL, gD), dt)
            load_compiled!(sp)
            Lc, _ = cprimal(reactant_model, reactant_tendencies, reactant_controls, reactant_block_inputs(bb, gL, gD), dt)
            return gL * Float64(Ln), gL * Float64(Lc), mn, neg
        end
        fd = Dict{String, Any}()
        rngv = MersenneTwister(11)
        for n in Symbol.(split(get(ENV, "ATLANTIC_STG_FD_FIELDS", "ρqᶜˡ,ρqʳ,ρnᶜˡ,ρnᵃ,ρqᵛ,ρθ,ρu"), ","))
            haskey(r[:m], n) || continue
            o = (size(s0.state[n]) .- size(r[:m][n])) .÷ 2
            fieldv = s0.state[n][map((oi, ni) -> (oi + 1):(oi + ni), o, size(r[:m][n]))...]
            dirs = Dict{String, Array{Float64}}()
            dirs["mult"] = (2 .* rand(rngv, size(fieldv)...) .- 1) .* fieldv
            for (lab, w) in (("cell_maxdiff", abs.(r[:s][n] .- r[:m][n])), ("cell_maxlambda", abs.(r[:m][n])))
                i = argmax(w); v = zeros(size(fieldv)); v[i] = abs(fieldv[i]) > 0 ? abs(fieldv[i]) : 1.0
                dirs[lab] = v
                fd["$(n)_$(lab)_cell"] = collect(Tuple(i))
            end
            for (lab, v) in dirs
                e = Dict{String, Any}("ad_monolithic" => sum(r[:m][n] .* v), "ad_staged" => sum(r[:s][n] .* v),
                    "field_min" => minimum(fieldv), "field_zero_cells" => count(fieldv .== 0))
                for ε in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
                    pn, pc, mnp, negp = Jboth(n, v, ε); mn_, nc, mnm, negm = Jboth(n, v, -ε)
                    e["fd_native_$(ε)"] = (pn - mn_) / (2ε)
                    e["fd_compiled_$(ε)"] = (pc - nc) / (2ε)
                    e["min_perturbed_$(ε)"] = min(mnp, mnm); e["negative_cells_$(ε)"] = negp + negm
                end
                fd["$(n)_$(lab)"] = e
                note("STG FD"; n, lab, e)
            end
        end
        stg["fd_one_block_LWP"] = fd
    end
    results["STG"] = stg; save_ma30(); note("STG chained"; stg)
    "P3" in phases || (println("MA30_CHAIN_DONE (STG)"); exit())
end

# ---- SFXD reverse (one bounded process, executable reused) and disagreement/onset criterion ----
# Criterion (diagnoses disagreement and its onset K; not uniquely an AD defect): for component c, field f,
#   spread = max-min of native central FD over ε ≤ 0.1; flag if |AD − FDn(0.01)| > max(5·spread, 1e-3·|FDn|).
#   Function mismatch is flagged separately when |FDc − FDn| exceeds the same bound (compiled map ≠ native map),
#   which points away from reverse bookkeeping.
if "SFXD" in phases
    bn = Dict{String,Any}(); nrm = Dict{String,Any}()
    comps = Tuple(SFXD_SEEDS[c] for c in SFXD_COMPONENTS)
    t = @elapsed g_d, _, exec_d = reverse_sweeps(cvjp, minutes:-1:minimum(k0s_d), comps; keep = k0s_d, norms = nrm, block_norms = bn)
    results["SFXD_reverse_s"] = t
    results["SFXD_vjp_executions"] = length(exec_d)
    results["SFXD_block_norms"] = bn
    results["SFXD_minute_norms"] = Dict(k => v for (k, v) in nrm if !startswith(k, "kept_"))
    cmp = Dict{String,Any}()
    small = filter(<=(0.1), sfxd_eps); ref_ε = string(sfxd_eps[argmin(abs.(sfxd_eps .- 0.01))])
    for (K, k0) in zip(Ks_d, k0s_d), f in fields_in, c in SFXD_COMPONENTS
        kept = nrm["kept_$(k0)"][SFXD_SEEDS[c]]
        ad = sum(kept .* direction(f))
        fdn = [sfxd_fd["K$(K)"][f][string(ε)][String(c)]["native_central"] for ε in small]
        fdc = [sfxd_fd["K$(K)"][f][string(ε)][String(c)]["compiled_central"] for ε in small]
        n_ref = sfxd_fd["K$(K)"][f][ref_ε][String(c)]["native_central"]
        c_ref = sfxd_fd["K$(K)"][f][ref_ε][String(c)]["compiled_central"]
        spread = maximum(fdn) - minimum(fdn)
        bound = max(5spread, 1e-3abs(n_ref))
        taylor = [abs(sfxd_fd["K$(K)"][f][string(ε)][String(c)]["native_plus_minus_J0"] - ε * ad) for ε in sfxd_eps]
        cmp["K$(K)_$(f)_$(c)"] = Dict("ad" => ad, "fd_native_ref" => n_ref, "fd_compiled_ref" => c_ref, "spread_native" => spread,
            "bound" => bound, "ad_vs_native_flag" => abs(ad - n_ref) > bound, "compiled_vs_native_flag" => abs(c_ref - n_ref) > bound,
            "ad_vs_compiled_flag" => abs(ad - c_ref) > max(5(maximum(fdc) - minimum(fdc)), 1e-3abs(c_ref)),
            "taylor_native" => taylor, "eps" => sfxd_eps)
        println("PHASE SFXD CMP K=$K $f $c ad=$ad fdn=$n_ref fdc=$c_ref spread=$spread flags ad/n=$(abs(ad - n_ref) > bound) c/n=$(abs(c_ref - n_ref) > bound)")
    end
    results["SFXD_compare"] = cmp
    onset = Dict{String,Any}()
    for c in SFXD_COMPONENTS
        i = findfirst(K -> any(f -> cmp["K$(K)_$(f)_$(c)"]["ad_vs_native_flag"], fields_in), Ks_d)
        onset[String(c)] = i === nothing ? "none" : Ks_d[i]
    end
    results["SFXD_onset_K"] = onset
    results["SFXD_scope"] = "suffix conditional derivatives, full-window MA30 and isolated record $(SFXD_RECORD), state at k0 fixed; diagnostic of disagreement/onset, not validation"
    save_ma30()
    serialize(joinpath(output, "sfxd_gradients.jls"), (; Ks = Ks_d, k0s = k0s_d, record = SFXD_RECORD,
        kept = Dict(k => v for (k, v) in nrm if startswith(k, "kept_")), fields = fields_in, z = zc, components = SFXD_COMPONENTS))
    println("PHASE SFXD onset ", onset)
    println("MA30_CHAIN_DONE (SFXD)")
    exit()
end

# ---- suffix diagnosis of the reverse chain ----
# For K in ATLANTIC_SFX_MINUTES (default 1,5,30): the derivative of the full-window MA30 objective (its
# original masks, frozen base and seeds) with respect to controls active only in the last K minutes, the
# state at record k0 = minutes - K + 1 fixed. AD: one reverse sweep from λ0 over minutes minutes..k0, the
# accumulated gradient kept at each k0. FD: native restart from the saved checkpoint k0 with ±εv active
# from there on. A suffix conditional derivative, not MA30 on a shorter window. Every K is kept.
if "SFX" in phases
    Ks = parse.(Int, split(get(ENV, "ATLANTIC_SFX_MINUTES", "1,5,30"), ","))
    k0s = [minutes - K + 1 for K in Ks]
    norms = Dict{String,Any}()
    t_sfx = @elapsed g_sfx, _, exec_sfx = reverse_sweeps(cvjp, minutes:-1:minimum(k0s), (:LWP, :DWP); keep = k0s, norms)
    results["SFX_reverse_s"] = t_sfx
    sfx = Dict{String,Any}()
    eps_list = parse.(Float64, split(get(ENV, "ATLANTIC_FD_EPS", "1,0.3,0.1,0.03"), ","))
    for (K, k0) in zip(Ks, k0s)
        kept = norms["kept_$(k0)"]
        gL, gD = kept[:LWP], kept[:DWP]
        entry = Dict{String,Any}("k0" => k0, "gradient_norm" => Dict("LWP" => sqrt(sum(abs2, gL)), "DWP" => sqrt(sum(abs2, gD))))
        for f in fields_in
            v = direction(f)
            ad = Dict("dJ_LWP" => sum(gL .* v), "dJ_DWP" => sum(gD .* v))
            ad["dJ"] = ad["dJ_LWP"] + ad["dJ_DWP"]
            fdd = Dict{String,Any}()
            for ε in eps_list
                Jp = objective(native_suffix_records(ε .* v, k0))
                Jm = objective(native_suffix_records(-ε .* v, k0))
                dL = (Jp.J_LWP - Jm.J_LWP) / 2ε
                dD = (Jp.J_DWP - Jm.J_DWP) / 2ε
                fdd[string(ε)] = Dict("dJ_LWP" => dL, "dJ_DWP" => dD, "dJ" => dL + dD)
                println("PHASE SFX K=$K $f eps=$ε fd dJ_LWP=$dL dJ_DWP=$dD | ad dJ_LWP=$(ad["dJ_LWP"]) dJ_DWP=$(ad["dJ_DWP"])")
                flush(stdout)
            end
            entry[f] = Dict("ad" => ad, "fd" => fdd)
            sfx["K$(K)"] = entry
            results["SFX"] = sfx
            save_ma30()
        end
    end
    results["SFX_norms"] = Dict(k => v for (k, v) in norms if !startswith(k, "kept_"))
    save_ma30()
    serialize(joinpath(output, "sfx_gradients.jls"), (; Ks, k0s, kept = Dict(k => v for (k, v) in norms if startswith(k, "kept_")),
        fields = fields_in, z = zc, scope = "suffix conditional derivative of the full-window MA30 objective"))
    println("MA30_CHAIN_DONE (suffix diagnosis)")
    exit()
end

# Last minute: reseed check (combined seed against the sum of the component sweeps) and repeat check.
last_s = @elapsed g_last, λ_last, exec_last = reverse_sweeps(cvjp, [minutes], (:LWP, :DWP, :J); checks = true)
results["P3_reseed_gradient_rel"] = record_relative(g_last[:LWP] .+ g_last[:DWP], g_last[:J])
results["P3_reseed_adjoint_rel"] = relative_tree(sum_tree(host(λ_last[:LWP]), host(λ_last[:DWP])), host(λ_last[:J]))
results["P3_last_minute_s"] = last_s
save_ma30()
println("PHASE P3 last minute: reseed gradient rel=$(results["P3_reseed_gradient_rel"]) adjoint rel=$(results["P3_reseed_adjoint_rel"]) repeat bitwise=$(results["P3_repeat_block_bitwise"])")
# Device allocator statistics (Reactant/PJRT BFC allocator: live and peak bytes over the whole process so far,
# i.e. including every executed staged piece and the resident model, shadow and inputs).
function device_memory_stats()
    st = Reactant.XLA.allocatorstats()
    return Dict(String(n) => getfield(st, n) for n in fieldnames(typeof(st)) if getfield(st, n) isa Number)
end
results["P3_device_memory_after_last_minute"] = device_memory_stats()
results["P3_last_minute_exec_s"] = exec_last
save_ma30()
note("device memory after last minute"; mem = results["P3_device_memory_after_last_minute"])
if get(ENV, "ATLANTIC_P3_LAST_ONLY", "false") == "true"
    println("MA30_CHAIN_DONE (P3 last minute only: bounded execution check, no full-window gradient)")
    exit()
end
rest_s = @elapsed g_rest, _, exec_rest = reverse_sweeps(
    cvjp, (minutes-1):-1:1, (:LWP, :DWP);
    λ_start = Dict(:LWP => λ_last[:LWP], :DWP => λ_last[:DWP]),
)
gL = g_last[:LWP] .+ g_rest[:LWP]
gD = g_last[:DWP] .+ g_rest[:DWP]
g = gL .+ gD
exec = vcat(exec_last, exec_rest)
results["P3_reverse_s"] = last_s + rest_s
results["P3_vjp_exec_first_s"] = exec[1]
results["P3_vjp_exec_warm_median_s"] = sort(exec[2:end])[cld(length(exec) - 1, 2)]
results["P3_vjp_exec_warm_max_s"] = maximum(exec[2:end])
results["P3_vjp_executions"] = length(exec)
results["gradient_finite_nonzero"] = all(isfinite, g) && any(!iszero, g)
cmp = Dict{String,Any}()
for (key, s) in fd
    v = direction(String(split(key, ":")[1]))
    ad = Dict("dJ_LWP" => sum(gL .* v), "dJ_DWP" => sum(gD .* v), "dJ" => sum(g .* v))
    cmp[key] = Dict(n => Dict("fd" => s[n], "ad" => ad[n], "rel" => abs(ad[n] - s[n]) / max(abs(s[n]), abs(ad[n]), eps()))
                    for n in ("dJ_LWP", "dJ_DWP", "dJ"))
    println("PHASE P3 $key ", join(("$n fd=$(s[n]) ad=$(ad[n]) rel=$(cmp[key][n]["rel"])" for n in ("dJ_LWP", "dJ_DWP", "dJ")), " | "))
end
results["P3_fd_vs_ad"] = cmp
ad_directional = Dict(f => Dict("dJ_LWP" => sum(gL .* direction(f)), "dJ_DWP" => sum(gD .* direction(f)), "dJ" => sum(g .* direction(f))) for f in fields_in)
results["P3_ad_directional"] = ad_directional
save_ma30()

# ---- persisted gradients ----
knot_times = Float64.(ftimes[active])
open(joinpath(output, "input_gradient.provenance.toml"), "w") do io
    TOML.print(io, Dict("commit" => get(ENV, "ATLANTIC_COMMIT", "unknown"), "dynamics" => String(ENV["ATLANTIC_DYNAMICS"]),
        "nx" => nx, "B" => B, "nb" => nb, "block1_Gn" => G1_MODE, "substeps" => SUBSTEPS_SETTING, "window_state" => ENV["ATLANTIC_STATE"],
        "window_state_sha256" => sha256_of(ENV["ATLANTIC_STATE"]), "input" => input,
        "forcing_sha256" => sha256_of(joinpath(input, "forcing.csv")),
        "radiation" => "ecCKD workspace cos(zenith) per step, restored-state IC solve with window-start SST (937858a)",
        "J_LWP" => J_baseline.J_LWP, "J_DWP" => J_baseline.J_DWP, "scales" => INPUT_SCALE, "units" => INPUT_UNITS,
        "scope" => results["scope"], "mask_definition" => results["mask_definition"],
        "component_finite_nonzero" => Dict("LWP" => all(isfinite, gL) && any(!iszero, gL), "DWP" => all(isfinite, gD) && any(!iszero, gD)),
        "gate_mode" => gate_mode, "original_parity_gate_passed" => parity_passed, "revised_gate_passed" => revised_passed,
        "revised_continuous_tolerance" => revised_continuous_tolerance, "continuous_tolerance" => continuous_tolerance,
        "continuous_state_worst_rel_max" => results["continuous_state_worst_rel_max"],
        "gpu" => try strip(read(`nvidia-smi --query-gpu=name --format=csv,noheader`, String)) catch; "unknown" end,
        "validated" => false))
end
serialize(joinpath(output, "input_gradient.jls"), (; dJ = g, dJ_LWP = gL, dJ_DWP = gD, fields = fields_in, z = zc, knot_times, units = INPUT_UNITS, scope = results["scope"]))
NCDatasets.NCDataset(joinpath(output, "input_gradient.nc"), "c") do ds
    ds.attrib["scope"] = results["scope"]
    ds.attrib["objective"] = "J = J_LWP + J_DWP, J_LWP = mean(((MA30 LWP - paper)/100 g m-2)^2), J_DWP = mean(((MA30 DWP - paper)/1 g m-2)^2), frozen masks, nL=$(count(L_mask)) nD=$(count(D_mask)), window $(h[1])-$(h[end]) UTC"
    ds.attrib["J_LWP"] = J_baseline.J_LWP
    ds.attrib["J_DWP"] = J_baseline.J_DWP
    ds.attrib["dynamics"] = string(native.dynamics)
    ds.attrib["commit"] = get(ENV, "ATLANTIC_COMMIT", "unknown")
    ds.attrib["window_state"] = ENV["ATLANTIC_STATE"]
    ds.attrib["mask_definition"] = results["mask_definition"]
    ds.attrib["method"] = "chained compiled single-block VJP (B=$B, $nb blocks), Reactant excluded_passes cse_*; component sweeps reseeded"
    NCDatasets.defDim(ds, "z", nz)
    NCDatasets.defDim(ds, "knot", nk)
    NCDatasets.defDim(ds, "record", nrec)
    NCDatasets.defVar(ds, "z", zc, ("z",); attrib = Dict("units" => "m", "long_name" => "model level centre height"))
    NCDatasets.defVar(ds, "knot_time", knot_times, ("knot",); attrib = Dict("units" => "s since $(epoch)", "utc_hour" => string(utc.(knot_times))))
    NCDatasets.defVar(ds, "record_utc", h, ("record",); attrib = Dict("units" => "hour UTC"))
    NCDatasets.defVar(ds, "L_mask", Int8.(L_mask), ("record",))
    NCDatasets.defVar(ds, "D_mask", Int8.(D_mask), ("record",))
    for (i, f) in enumerate(fields_in), (name, gv) in (("dJ", g), ("dJ_LWP", gL), ("dJ_DWP", gD))
        NCDatasets.defVar(ds, "$(name)_d$(f)", reshape(blk(gv, i), nz, nk), ("z", "knot");
            attrib = Dict("units" => "1 per ($(INPUT_UNITS[f]))",
                          "meaning" => "derivative of $name with respect to the forcing.csv value of $f at (level, knot); linear time interpolation between knots"))
    end
end
println("MA30_CHAIN_DONE")
