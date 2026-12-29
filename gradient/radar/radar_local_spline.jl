# Radar observation operator for the ENA LES (Breeze e14ff928, P3): reflectivity Z, mean Doppler velocity (Vint)
# and Doppler spectrum width (Wint) of a vertically pointing 35 GHz cloud radar, from the P3 size distributions,
# the P3 fall-speed laws, the resolved vertical air velocity and the time/range sampling.
# Equations, sign, assumptions and limitations: DERIVATION.md. Harness requirements: INTEGRATION.md.
#
# Self-contained (Base + LinearAlgebra for the quadrature nodes, built once outside any traced code).
# The kernels are pure scalar functions of real numbers: no mutation, no data-dependent loops, fixed-count
# quadrature, branch selection only through ifelse/min/max/clamp, so they can be broadcast and differentiated
# (Enzyme, Reactant, dual numbers).
#
# Sign: velocities are positive UPWARD (away from the ground-based zenith radar). Falling drops give negative V.
# Neither V nor W is the air velocity, TKE or dissipation: V = power-weighted (w - fall speed), W^2 = power-weighted
# variance of (w - fall speed) over the size distribution and the sampling, plus an explicit unresolved term.
module RadarOperator

using LinearAlgebra: SymTridiagonal, eigen

export radar_parameters, cloud_moments, rain_moments, gate_power_moments, radar_gate, gate_S0, gate_S1, gate_S2,
    radar_moments, column_power_moments, sample_gates, gate_weights, detection_weight,
    rain_fall_speed, turbulence_broadening_variance, beam_broadening_variance, shear_broadening_variance,
    dissipation_from_structure_function, rain_reflectivity_fraction_above, two_way_liquid_attenuation_dB,
    scattering_table, scattering_ratio, mie_rayleigh_ratio, mie_backscatter_efficiency, water_permittivity

# ------------------------------------------------------------------------------------------------------------
# Quadrature: generalized Gauss-Laguerre, weight x^a exp(-x) on (0, inf), weights normalized to sum 1.
# With a = 6 the rule is the expectation over the REFLECTIVITY-weighted exponential rain distribution in x = lambda*D.
# ------------------------------------------------------------------------------------------------------------
function gauss_laguerre(n::Int, a::Real)
    d = [2k + a + 1.0 for k = 0:(n-1)]
    e = [sqrt(k * (k + a)) for k = 1:(n-1)]
    F = eigen(SymTridiagonal(d, e))
    w = abs2.(F.vectors[1, :])
    return Tuple(F.values), Tuple(w ./ sum(w))
end

# ------------------------------------------------------------------------------------------------------------
# Mie backscatter of liquid water spheres (setup only: complex arithmetic, never traced or differentiated).
# Used to build a table of xi(D) = sigma_b,Mie(D) / sigma_b,Rayleigh(D), which the kernels read through a smooth
# (C2) cubic B-spline in ln D. DERIVATION.md section 7.
# ------------------------------------------------------------------------------------------------------------
"""
    water_permittivity(f_GHz, T) -> complex relative permittivity (positive imaginary part)

Double-Debye model of Liebe, Hufford and Manabe (1991, Int. J. Infrared Millim. Waves 12, 659-675), written from
the published coefficients: e0 = 77.66 + 103.3 (th - 1), e1 = 0.0671 e0, e2 = 3.52, g1 = 20.20 - 146 (th - 1)
+ 316 (th - 1)^2 GHz, g2 = 39.8 g1, th = 300 K / T; e = e2 + (e0 - e1)/(1 - i f/g1) + (e1 - e2)/(1 - i f/g2).
"""
function water_permittivity(f_GHz, T)
    θ = 300 / T
    e0 = 77.66 + 103.3 * (θ - 1); e1 = 0.0671 * e0; e2 = 3.52
    g1 = 20.20 - 146 * (θ - 1) + 316 * (θ - 1)^2; g2 = 39.8 * g1
    return e2 + (e0 - e1) / (1 - im * f_GHz / g1) + (e1 - e2) / (1 - im * f_GHz / g2)
end

"""
    mie_backscatter_efficiency(x, m) -> sigma_b / (pi a^2)

Radar backscatter efficiency of a homogeneous sphere, size parameter x = pi D / wavelength, complex refractive index
m = n + i k (k > 0). Mie series with the logarithmic derivative by downward recurrence (Bohren and Huffman 1983,
appendix A). Rayleigh limit: 4 x^4 |K|^2, K = (m^2 - 1)/(m^2 + 2).
"""
function mie_backscatter_efficiency(x::Float64, m::ComplexF64)
    nstop = floor(Int, x + 4 * cbrt(x) + 2)
    nmx = max(nstop, ceil(Int, abs(m * x))) + 15
    y = m * x
    Dn = zeros(ComplexF64, nmx)
    for n = nmx:-1:2
        Dn[n-1] = n / y - 1 / (Dn[n] + n / y)
    end
    ψ0 = cos(x); ψ1 = sin(x); χ0 = -sin(x); χ1 = cos(x); ξ1 = complex(ψ1, -χ1)
    acc = zero(ComplexF64)
    for n = 1:nstop
        ψ = (2n - 1) / x * ψ1 - ψ0
        χ = (2n - 1) / x * χ1 - χ0
        ξ = complex(ψ, -χ)
        an = ((Dn[n] / m + n / x) * ψ - ψ1) / ((Dn[n] / m + n / x) * ξ - ξ1)
        bn = ((m * Dn[n] + n / x) * ψ - ψ1) / ((m * Dn[n] + n / x) * ξ - ξ1)
        acc += (2n + 1) * (-1)^n * (an - bn)
        ψ0 = ψ1; ψ1 = ψ; χ0 = χ1; χ1 = χ; ξ1 = complex(ψ1, -χ1)
    end
    return abs2(acc) / x^2
end

"""Mie-to-Rayleigh backscatter ratio xi(D) of a water drop; uses the small-argument series limit below x = 0.02."""
function mie_rayleigh_ratio(D, wavelength, m::ComplexF64)
    x = π * D / wavelength
    K2 = abs2((m^2 - 1) / (m^2 + 2))
    x < 0.02 && return 1.0
    return mie_backscatter_efficiency(x, m) / (4 * x^4 * K2)
end

"""
    scattering_table(; frequency_GHz = 35.0, temperature = 283.15, Dmin = 5e-5, Dmax = 0.03, knots = 128)

Table for the Mie option: ln xi at `knots` diameters log-spaced in [Dmin, Dmax], as interpolating cubic B-spline
coefficients (natural ends). Outside the range the end values are used (xi = 1 to 1e-4 below 50 um). The equivalent
reflectivity is referenced to |K|^2 of water at the same temperature, so small drops give exactly the Rayleigh Z.
"""
function scattering_table(; frequency_GHz = 35.0, temperature = 283.15, Dmin = 5e-5, Dmax = 0.03, knots::Int = 128)
    wavelength = 0.299792458 / frequency_GHz
    m = sqrt(complex(water_permittivity(frequency_GHz, temperature)))
    t = range(log(Dmin), log(Dmax), length = knots)
    yv = [log(mie_rayleigh_ratio(exp(ti), wavelength, m)) for ti in t]
    n = knots
    M = zeros(n + 2, n + 2); r = zeros(n + 2)
    M[1, 1] = 1; M[1, 2] = -2; M[1, 3] = 1                    # zero second derivative at both ends
    M[n+2, n] = 1; M[n+2, n+1] = -2; M[n+2, n+2] = 1
    for j = 1:n
        M[j+1, j] = 1 / 6; M[j+1, j+1] = 4 / 6; M[j+1, j+2] = 1 / 6; r[j+1] = yv[j]
    end
    c = M \ r
    return (; t0 = first(t), h = step(t), umax = Float64(n - 1), c = Tuple(c), frequency_GHz, temperature, wavelength,
        refractive_index = m, K2 = abs2((m^2 - 1) / (m^2 + 2)), Dmin, Dmax)
end

@inline bspline3(u) = (max(2 - abs(u), zero(u))^3 - 4 * max(1 - abs(u), zero(u))^3) / 6

"""
    scattering_ratio(D, tab) -> xi(D)

Smooth (C2 in ln D), branch-free evaluation of the Mie-to-Rayleigh ratio: exp of a cubic B-spline, written as a
fixed-length sum over all coefficients so that it can be traced and differentiated with respect to D.
"""
@inline function scattering_ratio(D, tab)
    u = clamp((log(D) - tab.t0) / tab.h, 0.0, tab.umax)
    # At the right endpoint use the preceding polynomial with t=1.
    i = clamp(floor(Int, u), 0, Int(tab.umax)-1)
    t = u - i
    a = (1-t)^3 / 6
    b = (3t^3 - 6t^2 + 4) / 6
    c = (-3t^3 + 3t^2 + 3t + 1) / 6
    d = t^3 / 6
    return exp(a*tab.c[i+1] + b*tab.c[i+2] + c*tab.c[i+3] + d*tab.c[i+4])
end

"""
    radar_parameters(; smooth = false, scattering = nothing, kwargs...) -> NamedTuple

`scattering = nothing`: Rayleigh (D^6). `scattering = :mie`: 35 GHz Mie backscatter of the RAIN category through
`scattering_table()` (cloud droplets stay Rayleigh; xi - 1 < 1e-4 below 50 um); a table from `scattering_table(...)`
may be passed instead. With Mie the default quadrature has 96 nodes.


All constants of the operator. Defaults are the pinned Breeze e14ff928 P3 values (file and symbol in DERIVATION.md).
Every numeric field may be replaced by a differentiable number. `smooth = false`: P3-identical hard clamps and the
piecewise Gunn-Kinzer/Beard law (ifelse). `smooth = true`: documented smooth alternatives (soft clamps of
log(lambda^3) and of mu, soft-min of the fall-speed branches).
"""
function radar_parameters(; smooth::Bool = false, scattering = nothing, quadrature_points::Int = scattering === nothing ? 48 : 96,
        liquid_water_density = 1000.0,                       # ThermodynamicConstants liquid density
        gravitational_acceleration = 9.81,                   # ThermodynamicConstants
        # rain: RainFallSpeed (rain_properties.jl), exponents act on drop mass in grams at 997 kg/m3
        fall_scales = (4579.5, 49.62, 17.32), fall_exponents = (2 / 3, 1 / 3, 1 / 6),
        fall_transition_diameters = (134.43e-6, 1511.64e-6, 3477.84e-6), fall_plateau = 9.17,
        gunn_kinzer_water_density = 997.0,
        rain_shape = 0.0,                                    # μ of the rain sizes D^μ exp(-λ D); 0 = P3 (exponential)
        rain_fall_speed_multiplier = 1.0,                    # operator-side multiplier (1 = P3)
        cloud_fall_speed_multiplier = 1.0,
        reference_air_density = 100000 / (8.314462618 / 0.02897 * 273.15),   # ProcessRate: 1000 hPa, 0 C, dry air
        density_correction_exponent = 0.54, minimum_fall_speed_air_density = 0.01,
        minimum_rain_slope = 500.0, maximum_rain_slope = 100000.0,           # ProcessRate, 1/m
        # cloud: CloudShape (Liu-Daum) and mean-diameter bounds (ProcessRate)
        dispersion_number_coefficient = 5.714e-10, dispersion_intercept = 0.2714,
        minimum_cloud_shape = 2.0, maximum_cloud_shape = 15.0,
        maximum_mean_droplet_diameter = 40e-6, minimum_mean_droplet_diameter = 1e-6,
        sutherland_coefficient = 1.496e-6, sutherland_temperature = 120.0,
        mass_floor = 1e-20, number_floor = 1e-16,            # NumericalFloors.mass_scale, minimum_number_mixing_ratio
        # operator choices (not P3)
        reflectivity_floor = 1e-7,                           # mm^6 m^-3 (-70 dBZ): passive tracer moving with the air
        doppler_sign = 1.0,                                  # +1: reported V positive upward (negative = toward the ground), the
                                                             # convention assumed for Vint (empirical + cited, NOT in the CDF metadata;
                                                             # DERIVATION.md 1). -1 reports positive downward. W and Z do not depend on it.
        softclamp_width = 0.1,                               # in ln(lambda^3) (and x10 in mu)
        softmin_power = 32.0,                                # soft-min of fall-speed branches
        minimum_width = 1e-4)                                # m/s, floor inside sqrt
    # Rain is carried with P3's slope λʳ, which sets the mean drop mass; the slope of the sizes is slope_ratio λʳ.
    # The nodes are λʳ D, and the reflectivity is rain_reflectivity_factor times N / λʳ^6. For μ = 0 the ratio is 1 and the factor is 720.
    slope_ratio = cbrt((rain_shape + 1) * (rain_shape + 2) * (rain_shape + 3) / 6)
    rain_reflectivity_factor = prod(rain_shape + n for n in 1:6) / slope_ratio^6
    x, w = gauss_laguerre(quadrature_points, 6 + rain_shape)
    x = x ./ slope_ratio
    scattering = scattering === :mie ? scattering_table() : scattering
    return (; smooth, scattering, gl_x = x, gl_w = w, rain_shape, rain_reflectivity_factor, liquid_water_density, gravitational_acceleration,
        fall_scales, fall_exponents, fall_transition_diameters, fall_plateau, gunn_kinzer_water_density,
        rain_fall_speed_multiplier, cloud_fall_speed_multiplier, reference_air_density, density_correction_exponent,
        minimum_fall_speed_air_density, minimum_rain_slope, maximum_rain_slope,
        dispersion_number_coefficient, dispersion_intercept, minimum_cloud_shape, maximum_cloud_shape,
        maximum_mean_droplet_diameter, minimum_mean_droplet_diameter, sutherland_coefficient, sutherland_temperature,
        mass_floor, number_floor, reflectivity_floor, doppler_sign, softclamp_width, softmin_power, minimum_width)
end

# ------------------------------------------------------------------------------------------------------------
# Smooth helpers
# ------------------------------------------------------------------------------------------------------------
"""Positive part with the RIGHT derivative at 0 (1, not 0) under every AD system: content appearing in an empty cell has a gradient."""
@inline positive_part(x) = ifelse(x >= zero(x), x, zero(x))
@inline softplus(y, s) = max(y, zero(y)) + s * log1p(exp(-abs(y) / s))
"""Smooth clamp: lo + softplus(x - lo) - softplus(x - hi); equals clamp(x, lo, hi) to O(s exp(-|x - bound|/s))."""
@inline softclamp(x, lo, hi, s) = lo + softplus(x - lo, s) - softplus(x - hi, s)

# ------------------------------------------------------------------------------------------------------------
# Rain fall speed (P3 rain_fall_speed, rain_quadrature.jl), at reference density, without multiplier
# ------------------------------------------------------------------------------------------------------------
@inline function rain_fall_speed_hard(D, p)
    m = (π / 6) * p.gunn_kinzer_water_density * D^3 * 1000          # drop mass / 1 g
    small = D <= p.fall_transition_diameters[1]
    medium = D < p.fall_transition_diameters[2]
    a = ifelse(small, p.fall_scales[1], ifelse(medium, p.fall_scales[2], p.fall_scales[3]))
    b = ifelse(small, p.fall_exponents[1], ifelse(medium, p.fall_exponents[2], p.fall_exponents[3]))
    V = a * m^b
    return ifelse(D < p.fall_transition_diameters[3], V, p.fall_plateau + zero(V))
end

# Smooth alternative: the piecewise law is (to 0.1 %) the minimum of its three power laws and the plateau, because
# the transition diameters are the crossing points. Soft-min with power q: V = (sum_i V_i^-q)^(-1/q), in log form.
# No transition diameters; all scales and exponents stay differentiable. At a crossing V is 2^(-1/q) of the hard law.
@inline function rain_fall_speed_smooth(D, p)
    lm = log((π / 6) * p.gunn_kinzer_water_density * 1000) + 3 * log(D)
    l1 = log(p.fall_scales[1]) + p.fall_exponents[1] * lm
    l2 = log(p.fall_scales[2]) + p.fall_exponents[2] * lm
    l3 = log(p.fall_scales[3]) + p.fall_exponents[3] * lm
    l4 = log(p.fall_plateau) + zero(lm)
    lmin = min(min(l1, l2), min(l3, l4))
    q = p.softmin_power
    s = exp(-q * (l1 - lmin)) + exp(-q * (l2 - lmin)) + exp(-q * (l3 - lmin)) + exp(-q * (l4 - lmin))
    return exp(lmin - log(s) / q)
end

@inline rain_fall_speed(D, p) = p.smooth ? rain_fall_speed_smooth(D, p) : rain_fall_speed_hard(D, p)

# ------------------------------------------------------------------------------------------------------------
# Rain: N(D) = N0 D^mu exp(-c lambda D), exponential (mu = 0, c = 1) by default. Inputs are absolute contents: Lr [kg/m3], Nr [1/m3], rho [kg/m3].
# Returns (Z [m^6/m^3 = m^3], reflectivity-weighted mean fall speed, reflectivity-weighted mean square fall speed).
# ------------------------------------------------------------------------------------------------------------
@inline function rain_slope_cubed(ρ, Lr, Nr, p)
    ρw = p.liquid_water_density
    L = max(Lr, p.mass_floor * ρ)          # P3: max(q, mass_scale) with q = L/rho
    N = max(Nr, zero(Nr))
    lo = p.minimum_rain_slope^3
    hi = p.maximum_rain_slope^3
    if p.smooth
        Ns = max(N, p.number_floor * ρ)
        return exp(softclamp(log(π * ρw) + log(Ns) - log(L), log(lo), log(hi), p.softclamp_width))
    else
        # clamp the cube and never take cbrt of the unclamped value: its derivative is infinite at 0
        return clamp(π * ρw * N / L, lo, hi)
    end
end

@inline function rain_moments(ρ, Lr, Nr, p)
    λ³ = rain_slope_cubed(ρ, Lr, Nr, p)
    λ = cbrt(λ³)
    # P3 bounded number: N = L lambda^3 / (pi rho_w) (equal to Nr when the clamp is inactive); Z = Gamma(7) N / lambda^6 for exponential rain
    Z = p.rain_reflectivity_factor * positive_part(Lr) / (π * p.liquid_water_density * λ³)
    c = p.rain_fall_speed_multiplier * (p.reference_air_density / max(ρ, p.minimum_fall_speed_air_density))^p.density_correction_exponent
    m1 = zero(λ)
    m2 = zero(λ)
    if p.scattering === nothing
        for i in eachindex(p.gl_x)
            V = rain_fall_speed(p.gl_x[i] / λ, p)
            m1 += p.gl_w[i] * V
            m2 += p.gl_w[i] * V * V
        end
        return Z, c * m1, c * c * m2
    else
        # Mie: every node keeps its weight times xi(D); no diameter is dropped. Z becomes the equivalent reflectivity.
        m0 = zero(λ)
        for i in eachindex(p.gl_x)
            D = p.gl_x[i] / λ
            V = rain_fall_speed(D, p)
            ξ = p.gl_w[i] * scattering_ratio(D, p.scattering)
            m0 += ξ
            m1 += ξ * V
            m2 += ξ * V * V
        end
        return Z * m0, c * m1 / m0, c * c * m2 / m0
    end
end

"""Fraction of the rain reflectivity carried by drops larger than `D0` (Mie diagnostic; not differentiable)."""
function rain_reflectivity_fraction_above(ρ, Lr, Nr, D0, p)
    λ = cbrt(rain_slope_cubed(ρ, Lr, Nr, p))
    return sum(p.gl_w[i] for i in eachindex(p.gl_x) if p.gl_x[i] / λ > D0; init = 0.0)
end

# ------------------------------------------------------------------------------------------------------------
# Cloud droplets: gamma N(D) = N0 D^mu exp(-lambda D), mu from Liu-Daum, slope bounded by the mean diameter
# (P3 diagnose_cloud_dsd, cloud_droplet_properties.jl); Stokes fall speed V = a D^2 (terminal_velocities.jl).
# Inputs: Lc [kg/m3], Nc [1/m3], T [K]. All gamma-function ratios have integer argument differences (polynomials).
# ------------------------------------------------------------------------------------------------------------
@inline function cloud_shape(ρ, Nc, p)
    N = max(Nc, p.number_floor * ρ)
    χ = p.dispersion_number_coefficient * N + p.dispersion_intercept
    μ = 1 / χ^2 - 1
    return p.smooth ? softclamp(μ, p.minimum_cloud_shape, p.maximum_cloud_shape, 10 * p.softclamp_width) :
           clamp(μ, p.minimum_cloud_shape, p.maximum_cloud_shape)
end

@inline function cloud_moments(ρ, T, Lc, Nc, p)
    ρw = p.liquid_water_density
    μ = cloud_shape(ρ, Nc, p)
    N = max(Nc, p.number_floor * ρ)
    L = max(Lc, p.mass_floor)
    lo = ((μ + 1) / p.maximum_mean_droplet_diameter)^3
    hi = ((μ + 1) / p.minimum_mean_droplet_diameter)^3
    k3 = (μ + 3) * (μ + 2) * (μ + 1)
    λ³ = if p.smooth
        exp(softclamp(log(π * ρw * k3 / 6) + log(N) - log(L), log(lo), log(hi), p.softclamp_width))
    else
        clamp(π * ρw * N * k3 / (6 * L), lo, hi)
    end
    λ² = cbrt(λ³)^2
    # bounded number N_b = 6 L lambda^3 / (pi rho_w k3); Z = N_b Gamma(mu+7)/Gamma(mu+1) / lambda^6
    Z = 6 * positive_part(Lc) * (μ + 6) * (μ + 5) * (μ + 4) / (π * ρw * λ³)
    η = p.sutherland_coefficient * sqrt(T)^3 / (T + p.sutherland_temperature)
    a = p.cloud_fall_speed_multiplier * p.gravitational_acceleration * ρw / (18 * η)
    m1 = a * (μ + 8) * (μ + 7) / λ²
    m2 = a^2 * (μ + 10) * (μ + 9) * (μ + 8) * (μ + 7) / λ²^2
    return Z, m1, m2
end

# ------------------------------------------------------------------------------------------------------------
# One model cell at one instant -> power moments of the Doppler spectrum
# ------------------------------------------------------------------------------------------------------------
"""
    gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) -> (S0, S1, S2)

Zeroth, first and second raw moments of the Doppler spectrum of one model cell (velocity positive upward):
    S0 = Z + Zfloor                       [mm^6 m^-3]
    S1 = S0 w - (Zc <Vc> + Zr <Vr>)      [mm^6 m^-3 m/s]
    S2 = S0 (w^2 + σu²) - 2 w (Zc <Vc> + Zr <Vr>) + Zc <Vc^2> + Zr <Vr^2>
`<.>` are reflectivity-weighted (D^6) averages over the cloud and rain distributions, `σu²` [m²/s²] is the
unresolved (turbulence within the sample volume + beam) variance supplied by the caller, and `Zfloor`
(`p.reflectivity_floor`) is a passive tracer moving with the air that keeps V and W defined (V -> w, W² -> σu²)
where the model has no hydrometeors. Moments are additive: sum them (with sampling weights) before forming V, W.
"""
@inline function gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)
    Zc, c1, c2 = cloud_moments(ρ, T, Lc, Nc, p)
    Zr, r1, r2 = rain_moments(ρ, Lr, Nr, p)
    S0 = (Zc + Zr) * 1e18 + p.reflectivity_floor
    F1 = (Zc * c1 + Zr * r1) * 1e18
    F2 = (Zc * c2 + Zr * r2) * 1e18
    S1 = S0 * w - F1
    S2 = S0 * (w * w + σu²) - 2 * w * F1 + F2
    return S0, S1, S2
end
@inline gate_S0(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) = gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)[1]
@inline gate_S1(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) = gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)[2]
@inline gate_S2(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) = gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)[3]

"""
    radar_moments(S0, S1, S2, p) -> (Z [mm^6 m^-3], V [m/s, positive up], W [m/s])

V = doppler_sign * S1/S0, W = sqrt(S2/S0 - (S1/S0)²). S0 > 0 always (reflectivity floor). The variance is analytically >= σu² >= 0; the
`max(., minimum_width²)` only guards rounding.
"""
@inline function radar_moments(S0, S1, S2, p)
    V = S1 / S0
    W = sqrt(max(S2 / S0 - V * V, p.minimum_width^2))
    return S0, p.doppler_sign * V, W
end

"""
    radar_gate(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) -> (Z, Vint, Wint)   one cell, one instant, no sampling.
"""
@inline radar_gate(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) = radar_moments(gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)..., p)

# ------------------------------------------------------------------------------------------------------------
# Column and time/range sampling
# ------------------------------------------------------------------------------------------------------------
"""
    column_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) -> (S0, S1, S2)

Broadcast of the cell kernel over arrays of any common shape (e.g. level x time-sample). `ρ` and `σu²` may be
vectors over levels or scalars. Non-mutating.
"""
function column_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)
    f0(a...) = gate_S0(a..., p)
    f1(a...) = gate_S1(a..., p)
    f2(a...) = gate_S2(a..., p)
    return f0.(ρ, T, Lc, Nc, Lr, Nr, w, σu²), f1.(ρ, T, Lc, Nc, Lr, Nr, w, σu²), f2.(ρ, T, Lc, Nc, Lr, Nr, w, σu²)
end

"""
    gate_weights(zf, zgate, dzgate) -> A (ngate x nlevel)

Fixed range-sampling matrix: A[g, k] = fraction of the radar gate [zgate[g] - dzgate/2, zgate[g] + dzgate/2] that lies
in model layer k (rows sum to 1 inside the model domain). Boxcar range weighting (assumption, DERIVATION.md).
"""
function gate_weights(zf, zgate, dzgate)
    A = zeros(length(zgate), length(zf) - 1)
    for g in eachindex(zgate), k = 1:(length(zf)-1)
        A[g, k] = max(0.0, min(zf[k+1], zgate[g] + dzgate / 2) - max(zf[k], zgate[g] - dzgate / 2)) / dzgate
    end
    return A
end

"""
    sample_gates(S0, S1, S2, A, ωt, p) -> (; Z, V, W_dwell, W_aggregate)

Time/range sampling of one column. `S0, S1, S2`: nlevel x nsample power moments; `A`: ngate x nlevel range weights;
`ωt`: nsample time weights (sum 1; one-hot = instantaneous profile). Power moments are averaged BEFORE the ratio, so
Z is the mean reflectivity and V the power-weighted mean Doppler velocity of everything the gate saw.
`W_aggregate`: width of the spectrum accumulated over the window (includes the spread of the mean velocity between
samples/levels). `W_dwell`: power-weighted mean of the single-sample, single-level variances (excludes that spread).
Linear algebra only; non-mutating.
"""
function sample_gates(S0, S1, S2, A, ωt, p)
    G0 = A * (S0 * ωt)
    G1 = A * (S1 * ωt)
    G2 = A * (S2 * ωt)
    Q = A * ((S1 .* S1 ./ S0) * ωt)          # power-weighted mean-velocity-squared of the individual samples
    V = G1 ./ G0
    wmin2 = p.minimum_width^2
    W_aggregate = sqrt.(max.(G2 ./ G0 .- V .* V, wmin2))
    W_dwell = sqrt.(max.((G2 .- Q) ./ G0, wmin2))
    return (; Z = G0, V = p.doppler_sign .* V, W_dwell, W_aggregate)
end

"""
    detection_weight(Z, Zmin; width_dB = 0) -> weight in [0, 1]

Radar detectability of a gate with reflectivity `Z` given the minimum detectable reflectivity `Zmin` (same units).
`width_dB = 0`: hard threshold Z >= Zmin (zero derivative). `width_dB > 0`: logistic in dBZ,
1 / (1 + (Zmin/Z)^(10 / (width_dB ln 10))), the documented smooth alternative. For reporting and for loss terms on
reflectivity/occurrence; V and W themselves need no threshold (reflectivity floor).
"""
@inline detection_weight(Z, Zmin; width_dB = 0.0) =
    width_dB > 0 ? 1 / (1 + (Zmin / Z)^(10 / (width_dB * log(10.0)))) : ifelse(Z >= Zmin, one(Z), zero(Z))

# ------------------------------------------------------------------------------------------------------------
# Unresolved broadening (assumptions; DERIVATION.md section 5) and diagnostics
# ------------------------------------------------------------------------------------------------------------
"""
    turbulence_broadening_variance(ε, U, z; dwell, beamwidth, wavelength, a = 0.5)

Variance [m²/s²] of the vertical velocity at scales smaller than the radar sample, for inertial-range turbulence with
dissipation `ε` [m²/s³]: (3a/2) (ε/2π)^(2/3) (Ls^(2/3) - Lλ^(2/3)), Ls = U*dwell + 2 z sin(beamwidth/2), Lλ = wavelength/2.
"""
@inline function turbulence_broadening_variance(ε, U, z; dwell, beamwidth, wavelength, a = 0.5)
    Ls = U * dwell + 2 * z * sin(beamwidth / 2)
    return 1.5 * a * cbrt(ε / (2π))^2 * (cbrt(Ls)^2 - cbrt(wavelength / 2)^2)
end

"""
    shear_broadening_variance(dwdz, Δr)

Variance [m²/s²] from a linear gradient of the radial velocity across a boxcar range gate of length Δr: (dwdz Δr)²/12.
With resolved dw/dz this is a resolved-scale term (state-dependent, differentiable); sub-grid shear is not included.
"""
@inline shear_broadening_variance(dwdz, Δr) = (dwdz * Δr)^2 / 12

"""Beam-broadening variance of a transverse wind U through a Gaussian beam of one-way half-power full width θ [rad]."""
@inline beam_broadening_variance(U, θ) = U^2 * θ^2 / (16 * log(2.0))

"""
    dissipation_from_structure_function(D, r; C = 4/3 * 2.0)

ε from the transverse second-order structure function of w at horizontal separation r: D = C (ε r)^(2/3).
Resolved-scale estimate; biased low when r is inside the numerically damped range of the LES.
"""
@inline dissipation_from_structure_function(D, r; C = 4 / 3 * 2.0) = sqrt(max(D, zero(D)) / C)^3 / r

"""
    two_way_liquid_attenuation_dB(L, dz; k = 0.9)

Cumulative two-way attenuation [dB] from the ground to the top of each level by liquid water content `L` [kg/m3]
(levels of thickness `dz` [m]); `k` one-way specific attenuation [dB km^-1 (g m^-3)^-1] near 35 GHz, 5-10 C (assumed).
Diagnostic only: quantifies what the Rayleigh, unattenuated Z of this operator omits.
"""
two_way_liquid_attenuation_dB(L, dz; k = 0.9) = 2 * k * cumsum(L .* 1000 .* dz ./ 1000)

end # module
