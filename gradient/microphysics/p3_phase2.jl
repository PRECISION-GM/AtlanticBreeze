# cand-1212-p3full2 (phase 2 of the full-P3 runtime registry). Included at the end of p3_traced.jl. Adds, on top of the
# phase-1 leaf (entries 1..16, untouched):
#   17..19  KK2000 power-law exponents (autoconversion cloud / droplet, accretion): guarded powers with fixed pivots
#   20..22  the ACTUAL AerosolActivation fields (timescale, activated-drop radius, supersaturation threshold)
#   23..32  the ten RainFallSpeed law coefficients (3 scales, 3 mass exponents, 3 transition diameters, plateau)
# and a derived block of 3 x 200 regenerated rain-table increments at the end of the SAME leaf array.
#
# Copied Breeze bodies (pinned e14ff928, sha256 checked below): rain_autoconversion_rate / rain_accretion_rate (KK2000,
# rain_process_rates.jl 43-58, 86-99) and aerosol_activation_rate (aerosol_activation.jl 339-369). Everything else is
# reached through dispatch on the wrapper types of p3_traced.jl; no pinned source is edited.
@isdefined(P3Dual) || include(joinpath(@__DIR__, "p3_dual.jl"))
const P3F2_PINNED_SHA = Dict(
    "aerosol_activation.jl" => "abe70e90b9385d2942718818df446ab883b355cc0690557f4f922bb95ca782e0", "cloud_droplet_activation_rates.jl" => "2bdb2a5ebe5483c8d5ab712f6a2999496e9a97e94d053da25446ccbc18240ea5",
    "warm_rain_schemes.jl" => "058a9ce0583228824635da9ddc1d754c6c56c27a2c6efcc1af4d4b027bd2f3d8")
let dir = joinpath(dirname(pathof(Breeze)), "Microphysics", "PredictedParticleProperties")
    for (f, want) in P3F2_PINNED_SHA
        got = bytes2hex(open(SHA.sha256, joinpath(dir, f)))
        got == want && continue
        message = "pinned P3 source $f has sha256 $got, the phase-2 wiring was derived from $want"
        # Engineering runs on other Breeze checkouts only: the wiring is unverified there.
        get(ENV, "ATLANTIC_ALLOW_P3_SOURCE_DRIFT", "false") == "true" || error("FAIL-CLOSED: ", message)
        println("P3_SOURCE_DRIFT ", message)
    end
end
const P3TracedScheme = PPP.PredictedParticlePropertiesMicrophysics{<:Any, <:Any, <:Any, <:Any, <:TracedProcessRate}
@inline p3f2_mult(p3) = getfield(getfield(p3, :process_rates), :multipliers)

# =====================================================================================================================
# 1. KK2000 exponents: guarded powers with fixed, recorded pivots
# =====================================================================================================================
# rate_auto = C1 q^p N^s (q*)^(p0 - p) (N*)^(s0 - s)      p = p0 exp(theta_p) > 0,  s = s0 exp(theta_s) < 0 (sign kept)
# rate_accr = C1 (qc qr)^p (x*)^(p0 - p)
# At theta = 0 the pivot factors are x^0 = 1 exactly, so the value is the stock expression bit for bit.
# d(x^p)/dp = x^p log x -> 0 as x -> 0+ for p > 0. Reverse mode evaluates 0 * (-Inf) = NaN there, so the EXISTING physical
# masks (autoconversion threshold q_c >= C_auto4; accretion q_c, q_r >= minimum_mass_mixing_ratio) supply a safe positive
# argument (the pivot) to pow and select the masked value 0 afterwards: the derivative in a masked cell is exactly the
# limit, 0. No new cutoff is introduced. N_c >= minimum_number_mixing_ratio * rho > 0 on the model path
# (diagnose_cloud_dsd), so N^s and log N are finite there; a direct call with N = 0 keeps the stock primal (Inf for
# q_c > 0, NaN = 0 * Inf otherwise) with a zero derivative.
const P3F2_QPIV = p3f2_pivot("autoconversion_exponent_cloud")      # kg/kg
const P3F2_NPIV = p3f2_pivot("autoconversion_exponent_droplet")    # in units of autoconversion_reference_concentration
const P3F2_XPIV = p3f2_pivot("accretion_exponent")                 # (kg/kg)^2
@inline PPP.rain_autoconversion_rate(::PPP.KhairoutdinovKogan2000, p3::P3TracedScheme, qᶜˡ, Nᶜˡ, ρ, qʳ) =
    p3f2_autoconversion_rate(p3.process_rates, qᶜˡ, Nᶜˡ)
@inline function p3f2_autoconversion_rate(parameters::TracedProcessRate, qᶜˡ, Nᶜˡ)
    FT = typeof(qᶜˡ)
    stock = getfield(parameters, :base)
    ℂᵃᵘᵗᵒ₁ = parameters.autoconversion_coefficient
    ℂᵃᵘᵗᵒ₂ = parameters.autoconversion_exponent_cloud
    ℂᵃᵘᵗᵒ₃ = parameters.autoconversion_exponent_droplet
    ℂᵃᵘᵗᵒ₄ = parameters.autoconversion_threshold
    qᶜˡ₊ = ifelse(qᶜˡ >= ℂᵃᵘᵗᵒ₄, max(0, qᶜˡ), zero(FT))
    scaled_cloud_number = Nᶜˡ / parameters.autoconversion_reference_concentration
    cloud_active = qᶜˡ₊ > 0                      # the threshold mask (C_auto4 > 0), no new cutoff
    number_active = scaled_cloud_number > 0
    q_safe = ifelse(cloud_active, qᶜˡ₊, FT(P3F2_QPIV))
    n_safe = ifelse(number_active, scaled_cloud_number, FT(P3F2_NPIV))
    pivot = FT(P3F2_QPIV)^(stock.autoconversion_exponent_cloud - ℂᵃᵘᵗᵒ₂) *
            FT(P3F2_NPIV)^(stock.autoconversion_exponent_droplet - ℂᵃᵘᵗᵒ₃)
    rate = ℂᵃᵘᵗᵒ₁ * q_safe^ℂᵃᵘᵗᵒ₂ * n_safe^ℂᵃᵘᵗᵒ₃ * pivot
    # N = 0 is unreachable on the model path; keep the stock primal there (negative droplet exponent: 0^s = Inf)
    negative = stock.autoconversion_exponent_droplet < 0
    no_number = ifelse(cloud_active, ifelse(negative, FT(Inf), zero(FT)), ifelse(negative, FT(NaN), zero(FT)))
    return ifelse(number_active, ifelse(cloud_active, rate, zero(FT)), no_number)
end
@inline PPP.rain_accretion_rate(::PPP.KhairoutdinovKogan2000, p3::P3TracedScheme, qᶜˡ, qʳ, ρ) =
    p3f2_accretion_rate(p3.process_rates, p3.minimum_mass_mixing_ratio, qᶜˡ, qʳ)
@inline function p3f2_accretion_rate(parameters::TracedProcessRate, minimum_mass_mixing_ratio, qᶜˡ, qʳ)
    FT = typeof(qᶜˡ)
    stock = getfield(parameters, :base)
    qᶜˡ₊ = max(0, qᶜˡ)
    qʳ₊ = max(0, qʳ)
    active = (qᶜˡ₊ >= minimum_mass_mixing_ratio) & (qʳ₊ >= minimum_mass_mixing_ratio)
    ℂᵃᶜᶜʳ₁ = parameters.accretion_coefficient
    ℂᵃᶜᶜʳ₂ = parameters.accretion_exponent
    x_safe = ifelse(active, qᶜˡ₊ * qʳ₊, FT(P3F2_XPIV))
    rate = ℂᵃᶜᶜʳ₁ * x_safe^ℂᵃᶜᶜʳ₂ * FT(P3F2_XPIV)^(stock.accretion_exponent - ℂᵃᶜᶜʳ₂)
    return ifelse(active, rate, zero(FT))
end

# =====================================================================================================================
# 2. Aerosol activation: the actual AerosolActivation fields, one rate for mass and number
# =====================================================================================================================
const P3F2_I_TAU = p3t_index("activation_timescale")
const P3F2_I_RAD = p3t_index("activated_droplet_radius")
const P3F2_I_SAT = p3t_index("activation_supersaturation_threshold")
all(>(0), (P3F2_I_TAU, P3F2_I_RAD, P3F2_I_SAT)) || error("registry lacks an activation row")
# COPY of the pinned aerosol_activation_rate with the three fields multiplied by their leaf entries. The number rate is
# computed once; the mass rate is that number rate times the seed mass (4 pi / 3 rho_w r^3, derived from the radius: not
# a separate coordinate); the prognostic aerosol reservoir loses the same number rate (Breeze, unchanged). The aerosol
# modes, chemistry and Koehler constants are read from the unmodified `aerosol`.
@eval @inline function p3f2_aerosol_activation_rate(aerosol, multipliers, nᶜˡ, nᵃ, qᵛ, qᵛ⁺ˡ, T)
    FT = typeof(T)
    ℂᶠᵒʳᵐ₂ = aerosol.activated_droplet_radius * @inbounds(multipliers[$P3F2_I_RAD])
    ℂᶠᵒʳᵐ₃ = aerosol.activation_supersaturation_threshold * @inbounds(multipliers[$P3F2_I_SAT])
    ℂᶠᵒʳᵐ₄ = aerosol.activation_timescale * @inbounds(multipliers[$P3F2_I_TAU])
    S = (qᵛ - qᵛ⁺ˡ) / max(qᵛ⁺ˡ, aerosol.minimum_saturation_mass_fraction)
    N_activated = PPP.total_activated_number(aerosol, T, S)
    nᵃ_available = max(0, nᵃ)
    N_target = min(N_activated, nᶜˡ + nᵃ_available)
    ncnuc = max(0, N_target - nᶜˡ) / ℂᶠᵒʳᵐ₄
    seed_mass = 4 * FT(π) / 3 * aerosol.liquid_water_density * ℂᶠᵒʳᵐ₂^3
    qcnuc = ncnuc * seed_mass
    is_supersaturated = S > ℂᶠᵒʳᵐ₃
    ncnuc = ifelse(is_supersaturated, ncnuc, zero(FT))
    qcnuc = ifelse(is_supersaturated, qcnuc, zero(FT))
    return (; ncnuc, qcnuc)
end
@inline function PPP.compute_cloud_droplet_activation(aerosol::PPP.AerosolActivation{<:Any, true}, p3::P3TracedScheme,
                                                      qᶜˡ, nᶜˡ, nᵃ, qᵛ, qᵛ⁺ˡ, T, ρ, constants)
    result = p3f2_aerosol_activation_rate(aerosol, p3f2_mult(p3), nᶜˡ, nᵃ, qᵛ, qᵛ⁺ˡ, T)
    return (; mass = result.qcnuc, number = result.ncnuc)
end
@inline function PPP.compute_cloud_droplet_activation(aerosol::PPP.AerosolActivation{<:Any, false}, p3::P3TracedScheme,
                                                      qᶜˡ, nᶜˡ, nᵃ, qᵛ, qᵛ⁺ˡ, T, ρ, constants)
    result = p3f2_aerosol_activation_rate(aerosol, p3f2_mult(p3), nᶜˡ, PPP.sum_aerosol_number(aerosol), qᵛ, qᵛ⁺ˡ, T)
    return (; mass = result.qcnuc, number = result.ncnuc)
end
# No other pinned method reads the three fields (checked at load: the only readers are aerosol_activation_rate and a
# zero(...) of the timescale type). P3F2_ACTIVATION_READERS_PINNED is false only when ATLANTIC_ALLOW_P3_SOURCE_DRIFT
# admits other readers; the driver then refuses any control set that perturbs an activation multiplier.
const P3F2_ACTIVATION_READERS_PINNED = let dir = joinpath(dirname(pathof(Breeze)), "Microphysics", "PredictedParticleProperties"), hits = String[], readers = String[]
    for f in readdir(dir; join = true), (n, l) in enumerate(eachline(f))
        if occursin(r"aerosol\.(activated_droplet_radius|activation_supersaturation_threshold|activation_timescale)", l)
            push!(hits, "$(basename(f)):$n")
            push!(readers, "$(basename(f)): $(strip(l))")
        end
    end
    pinned_lines = sort(hits) == ["aerosol_activation.jl:298", "aerosol_activation.jl:341", "aerosol_activation.jl:342", "aerosol_activation.jl:343"]
    # With ATLANTIC_ALLOW_P3_SOURCE_DRIFT, accept the same four reader statements at other line numbers.
    same_readers = sort(readers) == sort(["aerosol_activation.jl: N_total = zero(aerosol.activation_timescale)",
                                          "aerosol_activation.jl: ℂᶠᵒʳᵐ₂ = aerosol.activated_droplet_radius",
                                          "aerosol_activation.jl: ℂᶠᵒʳᵐ₃ = aerosol.activation_supersaturation_threshold",
                                          "aerosol_activation.jl: ℂᶠᵒʳᵐ₄ = aerosol.activation_timescale"])
    drift_allowed = get(ENV, "ATLANTIC_ALLOW_P3_SOURCE_DRIFT", "false") == "true"
    # ATLANTIC_PRIMAL_ONLY compiles the cost at baseline multipliers only: other readers do not change that primal,
    # but they would bypass the traced multipliers in a gradient, so the run stops before compiling one.
    primal_only = get(ENV, "ATLANTIC_PRIMAL_ONLY", "false") == "true"
    if pinned_lines || (drift_allowed && same_readers)
        pinned_lines || println("P3_SOURCE_DRIFT AerosolActivation readers moved to $hits; statements unchanged")
        true
    elseif primal_only || drift_allowed
        println("P3_SOURCE_DRIFT unexpected readers of the AerosolActivation fields (activation multipliers must stay fixed): ", readers)
        false
    else
        error("FAIL-CLOSED: unexpected readers of the AerosolActivation fields: $hits")
    end
end

# =====================================================================================================================
# 3. Rain fall-speed law: regenerated table increments (host), read from the leaf (device)
# =====================================================================================================================
# Candidate law from the ten multipliers mm = (s1, s2, s3, e1, e2, e3, d1, d2, d3, plateau):
#   e_b = e0_b mm[3+b],   a_b = a0_b mm[b] m(D*_b)^(e0_b - e_b),   d_b = d0_b mm[6+b],   plateau = 9.17 mm[10]
#   W(D) = a_b m(D)^e_b on branch b (edges d_1 < d_2 < d_3), plateau above d_3;  m(D) = drop mass / 1 g at 997 kg/m3.
# For every table node lambda_j the three Breeze integrals are evaluated with Breeze's own Chebyshev-Gauss nodes and
# diameter transform (rain_quadrature.jl), with branch membership fixed by the STOCK edges, and the moved edges are
# added as exact edge integrals  int_{d0_b}^{d_b} (W_b - W_{b+1}) g(D) exp(-lambda D) dD  (32-point Gauss-Legendre), so
# the result is the integral of the candidate law and is smooth in every parameter (no node staircase). The leaf carries
#   increment_j = integral_j(candidate) - integral_j(stock)      (exactly 0 at theta = 0)
# and the model reads  table_stock(x) + interp(increment)(x), times the joint scale s (velocities) or sqrt(s) (I_WD).
const P3F2_A0 = (4579.5, 49.62, 17.32)
const P3F2_E0 = (2 / 3, 1 / 3, 1 / 6)
const P3F2_D0 = (134.43e-6, 1511.64e-6, 3477.84e-6)
const P3F2_PL0 = 9.17
const P3F2_DPIV = Tuple(p3f2_pivot("rain_fall_speed_branch_exponent_$b") for b in 1:3)
let fs = PPP.RainFallSpeed(Float64)
    (fs.branch_velocity_scales == P3F2_A0 && fs.branch_mass_exponents == P3F2_E0 && fs.transition_diameters == P3F2_D0 &&
        fs.plateau_velocity == P3F2_PL0 && PPP.GUNN_KINZER_WATER_DENSITY == 997) || error("FAIL-CLOSED: pinned RainFallSpeed defaults differ from p3_phase2.jl")
end
@inline p3f2_mass_ratio(D) = (π / 6) * 997 * D^3 * 1000
function p3f2_law(mm)
    e = ntuple(b -> P3F2_E0[b] * mm[3 + b], 3)
    a = ntuple(b -> P3F2_A0[b] * mm[b] * p3f2_mass_ratio(P3F2_DPIV[b])^(P3F2_E0[b] - e[b]), 3)
    d = ntuple(b -> P3F2_D0[b] * mm[6 + b], 3)
    return (; a, e, d, plateau = P3F2_PL0 * mm[10])
end
p3f2_law_stock() = p3f2_law(ones(10))
@inline p3f2_branch_speed(b::Int, D, law) = b == 4 ? law.plateau + zero(D) * zero(law.plateau) : law.a[b] * p3f2_mass_ratio(D)^law.e[b]
@inline p3f2_stock_branch(D::Float64) = D <= P3F2_D0[1] ? 1 : D < P3F2_D0[2] ? 2 : D < P3F2_D0[3] ? 3 : 4
function p3f2_gauss_legendre(n::Int)
    x = zeros(n); w = zeros(n)
    for i in 1:n
        z = cos(π * (i - 0.25) / (n + 0.5)); dp = 1.0
        for _ in 1:100
            p1 = 1.0; p2 = 0.0
            for j in 1:n
                p3 = p2; p2 = p1; p1 = ((2j - 1) * z * p2 - (j - 1) * p3) / j
            end
            dp = n * (z * p1 - p2) / (z * z - 1); dz = p1 / dp; z -= dz
            abs(dz) < 1e-15 && break
        end
        x[i] = z; w[i] = 2 / ((1 - z * z) * dp * dp)
    end
    return x, w
end
const P3F2_GL = p3f2_gauss_legendre(32)
const P3F2_CHEB = PPP.chebyshev_gauss_nodes_weights(Float64, 128)
const P3F2_DIVISOR_FLOOR = Float64(PPP.NumericalFloors(Float64).divisor)
p3f2_node_log_lambda(j::Int) = P3F2_LOG_LAMBDA[1] + (j - 1) * (P3F2_LOG_LAMBDA[2] - P3F2_LOG_LAMBDA[1]) / (P3F2_NT - 1)
# The three integrals of a law at slope λ: (mass-velocity numerator, number-velocity numerator, I_WD) and the two
# law-independent denominators. Same node loop, operation order and floors as rain_velocity_moment_ratio /
# RainVelocityDiameterIntegral.
function p3f2_integrals(λ::Float64, law)
    nodes, weights = P3F2_CHEB
    T = typeof(law.plateau + law.a[1] + law.e[1] + law.d[1])
    nm = zero(T); nn = zero(T); ev = zero(T); dm = 0.0; dn = 0.0
    for i in eachindex(nodes)
        x = nodes[i]; w = weights[i]
        D = PPP.transform_to_diameter(x, λ); J = PPP.jacobian_diameter_transform(x, λ)
        𝕎 = p3f2_branch_speed(p3f2_stock_branch(D), D, law)
        psd = exp(-λ * D)
        nm += w * 𝕎 * D^3 * psd * J;   dm += w * D^3 * psd * J
        nn += w * 𝕎 * one(D) * psd * J; dn += w * one(D) * psd * J
        ev += w * D * sqrt(𝕎 * D) * psd * J
    end
    # exact edge integrals for moved transition diameters (zero width at the stock edges)
    gx, gw = P3F2_GL
    for b in 1:3
        half = (law.d[b] - P3F2_D0[b]) / 2
        iszero(p3dual_value(half)) && all(iszero, half isa P3Dual ? half.d : (0.0,)) && continue
        for k in eachindex(gx)
            D = P3F2_D0[b] + half * (1 + gx[k])
            lo = p3f2_branch_speed(b, D, law); hi = p3f2_branch_speed(b + 1, D, law)
            psd = exp(-λ * D); wk = gw[k] * half
            nm += wk * (lo - hi) * D^3 * psd
            nn += wk * (lo - hi) * psd
            ev += wk * D * (sqrt(lo * D) - sqrt(hi * D)) * psd
        end
    end
    return (; nm, nn, ev, dm, dn)
end
# Table VALUES of a law (the quantities Breeze tabulates) and the increments relative to the stock law.
function p3f2_table_values(λ::Float64, law)
    q = p3f2_integrals(λ, law)
    return (q.nm / max(q.dm, P3F2_DIVISOR_FLOOR), q.nn / max(q.dn, P3F2_DIVISOR_FLOOR), q.ev)
end
function p3f2_increments(mm)      # -> vector of length 3 P3F2_NT: [mass velocity | number velocity | I_WD]
    law = p3f2_law(mm); law0 = p3f2_law_stock()
    T = typeof(law.plateau + law.a[1] + law.e[1] + law.d[1])
    out = Vector{T}(undef, 3 * P3F2_NT)
    for j in 1:P3F2_NT
        λ = exp10(p3f2_node_log_lambda(j))
        v = p3f2_table_values(λ, law); v0 = p3f2_table_values(λ, law0)
        out[j] = v[1] - v0[1]; out[P3F2_NT + j] = v[2] - v0[2]; out[2 * P3F2_NT + j] = v[3] - v0[3]
    end
    return out
end
# Exact Jacobian d(increments)/d(mm) (3 NT x 10) by forward-mode duals through the same code.
function p3f2_increment_jacobian(mm)
    d = p3f2_increments([p3dual_seed(mm[i], i, 10) for i in 1:10])
    return [d[r].d[c] for r in eachindex(d), c in 1:10]
end
# The Jacobian depends only on the ten fall-law multipliers, which are fixed for a whole reverse sweep: it is cached, keyed
# by the EXACT bits of those multipliers plus the frozen table / registry identity, and recomputed whenever the key
# changes (one entry: a changed theta replaces it). P3F2_JAC_STATS counts computations and cache hits.
const P3F2_TABLE_IDENTITY = bytes2hex(SHA.sha256(string((P3T_REGISTRY_HASH, P3F2_A0, P3F2_E0, P3F2_D0, P3F2_PL0, P3F2_DPIV, P3F2_NT, P3F2_LOG_LAMBDA,
    P3F2_DIVISOR_FLOOR, reinterpret(UInt64, collect(Float64, P3F2_CHEB[1])), reinterpret(UInt64, collect(Float64, P3F2_CHEB[2])),
    reinterpret(UInt64, P3F2_GL[1]), reinterpret(UInt64, P3F2_GL[2]), P3F2_PINNED_SHA, P3T_PINNED_SHA["rain_quadrature.jl"]))))
const P3F2_JAC_CACHE = Ref{Any}(nothing)
const P3F2_JAC_STATS = Dict("computed" => 0, "hits" => 0)
p3f2_jacobian_key(mm) = (Tuple(reinterpret(UInt64, collect(Float64, mm))), P3F2_TABLE_IDENTITY)
function p3f2_increment_jacobian_cached(mm)
    key = p3f2_jacobian_key(mm); c = P3F2_JAC_CACHE[]
    if c !== nothing && c[1] == key
        P3F2_JAC_STATS["hits"] += 1
        return c[2]
    end
    J = p3f2_increment_jacobian(mm); P3F2_JAC_STATS["computed"] += 1
    P3F2_JAC_CACHE[] = (key, J)
    return J
end
p3f2_jacobian_cache_clear!() = (P3F2_JAC_CACHE[] = nothing)
# ---- the leaf ----
const P3F2_LEAF_CACHE = Ref{Any}(nothing)
function p3t_leaf(mult)
    length(mult) == P3T_N || error("p3t_leaf: expected $(P3T_N) multipliers, got $(length(mult))")
    v = Vector{Float64}(undef, P3T_LEAF_N)
    v[1:P3T_N] .= mult
    mm = Float64[mult[i] for i in P3F2_LAW_IDX]
    c = P3F2_LEAF_CACHE[]
    inc = (c !== nothing && c[1] == mm) ? c[2] : p3f2_increments(mm)
    P3F2_LEAF_CACHE[] = (mm, inc)
    v[(P3T_N + 1):end] .= inc
    all(isfinite, v) || error("FAIL-CLOSED: non-finite regenerated rain-table increment")
    return v
end
# dJ/dθ_i from the cotangent of the WHOLE leaf: θ_i = log m_i, and the table block is a function of the ten law
# multipliers, so  dJ/dθ_i = m_i (dJ/dm_i + sum_j dincrement_j/dm_i dJ/dincrement_j).
function p3t_gtheta(mult, gleaf)
    length(gleaf) == P3T_LEAF_N || error("p3t_gtheta: leaf cotangent has length $(length(gleaf)), expected $(P3T_LEAF_N)")
    g = collect(Float64, gleaf[1:P3T_N])
    mm = Float64[mult[i] for i in P3F2_LAW_IDX]
    g[P3F2_LAW_IDX] .+= transpose(p3f2_increment_jacobian_cached(mm)) * collect(Float64, gleaf[(P3T_N + 1):end])
    return mult .* g
end
# The stock tables must have the layout the increments assume (200 nodes on log10 lambda 2.5..5.5).
function p3f2_check_tables(r)
    for t in (r.velocity_number, r.velocity_mass, r.evaporation)
        (length(t.table) == P3F2_NT && Float64.(t.range[1]) == P3F2_LOG_LAMBDA && isapprox(Float64(t.inverse_Δ[1]), (P3F2_NT - 1) / (P3F2_LOG_LAMBDA[2] - P3F2_LOG_LAMBDA[1]); rtol = sqrt(eps(typeof(t.inverse_Δ[1]))))) ||
            error("FAIL-CLOSED: stock rain table layout $(length(t.table)) $(t.range) differs from the regenerated-increment layout")
    end
    return true
end
# ---- device side: the same linear interpolation as TabulatedFunction1D, of the increment block of the leaf ----
@inline function p3f2_increment(t::TracedRainTable, x, offset)
    f = t.table
    x_min, x_max = f.range[1]
    fractional_idx = (clamp(x, x_min, x_max) - x_min) * f.inverse_Δ[1]
    i⁻, i⁺, ξ = PPP.interpolator(fractional_idx)
    n = length(f.table)
    m = t.multipliers
    return @inbounds (1 - ξ) * m[offset + i⁻ + 1] + ξ * m[offset + min(i⁺ + 1, n)]
end
@eval @inline (t::TracedRainTable{:vmass})(x) = (t.table(x) + p3f2_increment(t, x, $P3F2_OFF_M)) * @inbounds(t.multipliers[$P3T_I_FALL])
@eval @inline (t::TracedRainTable{:vnum})(x) = (t.table(x) + p3f2_increment(t, x, $P3F2_OFF_N)) * @inbounds(t.multipliers[$P3T_I_FALL])
@eval @inline (t::TracedRainTable{:evap})(x) = (t.table(x) + p3f2_increment(t, x, $P3F2_OFF_E)) * sqrt(@inbounds(t.multipliers[$P3T_I_FALL]))

# =====================================================================================================================
# 4. Constructor-time counterpart of the phase-2 rows (reference for the runtime-vs-rebuilt checks)
# =====================================================================================================================
function p3f2_baked_finish(spec::AbstractDict, cloud, rain_phase1, aerosol, process_rates_phase1)
    m(name) = Float64(get(spec, name, 1.0))
    stock = p3t_stock_process_rates()
    kw = Dict{Symbol, Any}(f => getfield(stock, f) * m(String(f)) for f in P3T_PR_FIELDS)
    # exponents with their pivots: the equivalent stock coefficient is C1 (q*)^(p0 - p) (N*)^(s0 - s)
    kw[:autoconversion_coefficient] *= P3F2_QPIV^(stock.autoconversion_exponent_cloud - kw[:autoconversion_exponent_cloud]) *
                                       P3F2_NPIV^(stock.autoconversion_exponent_droplet - kw[:autoconversion_exponent_droplet])
    kw[:accretion_coefficient] *= P3F2_XPIV^(stock.accretion_exponent - kw[:accretion_exponent])
    process_rates = p3t_stock_process_rates(; kw...)
    law = p3f2_law([m(n) for n in P3F2_LAW_NAMES]); s = m("rain_fall_speed_scale")
    rain = PPP.RainDrops(Float64; fall_speed = PPP.RainFallSpeed(Float64; branch_velocity_scales = s .* law.a, branch_mass_exponents = law.e,
            transition_diameters = law.d, plateau_velocity = s * law.plateau),
        ventilation = PPP.RainVentilation(Float64; constant_coefficient = 0.78 * m("rain_ventilation_constant_coefficient"),
            reynolds_coefficient = 0.32 * m("rain_ventilation_reynolds_coefficient")))
    if aerosol !== nothing && any(n -> m(n) != 1, ("activation_timescale", "activated_droplet_radius", "activation_supersaturation_threshold"))
        vals = map(fieldnames(typeof(aerosol))) do f
            v = getfield(aerosol, f)
            f === :activation_timescale ? v * m("activation_timescale") : f === :activated_droplet_radius ? v * m("activated_droplet_radius") :
            f === :activation_supersaturation_threshold ? v * m("activation_supersaturation_threshold") : v
        end
        aerosol = typeof(aerosol)(vals...)
    end
    return PPP.P3Microphysics(; cloud, rain, aerosol, process_rates)
end

# =====================================================================================================================
# 5. Forwards the phase-1 audit cannot see
# =====================================================================================================================
# methodswith(ProcessRate) does not list methods whose argument is a UNION containing ProcessRate. Two such methods are on
# the model kernel path (p3_tendency_compute -> tendency_ρqʳ(rates, ρ, p3.process_rates); tendency_ρqʷⁱ likewise); both
# read only liquid_fraction_routing_active(parameters), a type-level switch. Without these forwards every model step with
# the wrapper fails with a MethodError. Found by tests/test_phase2_cells.jl (job 28644).
@inline PPP.tendency_ρqʳ(rates::PPP.P3ProcessRates, ρ, t::TracedProcessRate) = PPP.tendency_ρqʳ(rates, ρ, getfield(t, :base))
@inline PPP.tendency_ρqʷⁱ(rates::PPP.P3ProcessRates, ρ, t::TracedProcessRate) = PPP.tendency_ρqʷⁱ(rates, ρ, getfield(t, :base))
# Fail-closed audit over EVERY method of the module whose signature mentions ProcessRate anywhere (unions included).
let known = Set((P3T_FORWARD_FIRST..., :p3_vapor_excess_tendency_fields, :write_vapor_excess_diagnostic!, :add_vapor_excess_tendency!, :stage_vapor_excess_tendency,
        :summary, :show, :ProcessRate, :NumericalFloors, :convert, :tendency_ρqʳ, :tendency_ρqʷⁱ)), found = Set{Symbol}()
    for n in names(PPP; all = true)
        isdefined(PPP, n) || continue
        f = getfield(PPP, n); (f isa Function || f isa Type) || continue
        for m in methods(f)
            m.module === PPP || continue
            startswith(String(m.name), "#") && continue      # compiler-generated keyword-constructor bodies
            occursin(r"(?<![A-Za-z0-9_])ProcessRate(?![A-Za-z0-9_])", string(m.sig)) && push!(found, m.name)
        end
    end
    isempty(setdiff(found, known)) || error("FAIL-CLOSED: pinned P3 methods mention ProcessRate (possibly inside a Union) without a TracedProcessRate forward: $(collect(setdiff(found, known)))")
end
