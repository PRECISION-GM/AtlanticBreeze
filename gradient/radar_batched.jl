# Batched (array-form) implementation of the approved v3 radar operator's per-cell kernel and of the
# r15–r17 radar record plumbing (atlantic-compile %2). Same equations as
# codex-radar-validation-20261211/v3/radar_local_spline.jl (gate_power_moments, cloud_moments, rain_moments,
# rain_fall_speed_hard, scattering_ratio), which is not modified. Purpose: avoid the closure broadcast that sends
# Reactant to elem_apply_via_while_loop (one unrolled scalar kernel per element), so the kernel traces as a few
# array operations. Hard (smooth = false) branch only, which is what the objective uses.

# Mie-to-Rayleigh ratio of an array of diameters: the same cubic B-spline as scattering_ratio, with the four
# coefficients fetched by one gather per coefficient instead of four scalar reads per diameter.
function scattering_ratio_array(D, tab)
    u = clamp.((log.(D) .- tab.t0) ./ tab.h, 0.0, tab.umax)
    i = clamp.(floor.(Int, u), 0, Int(tab.umax) - 1)
    t = u .- i
    a = (1 .- t) .^ 3 ./ 6
    b = (3 .* t .^ 3 .- 6 .* t .^ 2 .+ 4) ./ 6
    c = (-3 .* t .^ 3 .+ 3 .* t .^ 2 .+ 3 .* t .+ 1) ./ 6
    d = t .^ 3 ./ 6
    coefficients = D isa Reactant.AnyTracedRArray ? Reactant.Ops.constant(collect(Float64, tab.c)) : tab.c
    gather(o) = reshape(coefficients[vec(i) .+ o], size(i))
    return exp.(a .* gather(1) .+ b .* gather(2) .+ c .* gather(3) .+ d .* gather(4))
end

# Conditions are evaluated inside scalar functions so that no Bool array is an argument of a broadcast:
# Enzyme-MLIR has no reverse rule for a select whose predicate is a function argument (radar-batched-v4, 30250).
@inline _fall_speed(D, gk, a1, a2, a3, b1, b2, b3, d1, d2, d3, plateau) =
    ifelse(D < d3, ifelse(D <= d1, a1, ifelse(D < d2, a2, a3)) * ((π / 6) * gk * D^3 * 1000)^ifelse(D <= d1, b1, ifelse(D < d2, b2, b3)),
           plateau + zero(D))
rain_fall_speed_array(D, p) = _fall_speed.(D, p.gunn_kinzer_water_density, p.fall_scales..., p.fall_exponents...,
                                           p.fall_transition_diameters..., p.fall_plateau)

@inline _pick(j, k, new, old) = ifelse(j == k, new, old)

"""
    batched_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p) -> (S0, S1, S2)

`gate_power_moments` for arrays of a common shape, written as array operations. Quadrature over a trailing
node dimension.
"""
function batched_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)
    p.smooth && error("batched_power_moments implements the hard (smooth = false) operator only")
    ρw = p.liquid_water_density
    # cloud_moments
    Ncf = max.(Nc, p.number_floor .* ρ)
    χ = p.dispersion_number_coefficient .* Ncf .+ p.dispersion_intercept
    μ = clamp.(1 ./ χ .^ 2 .- 1, p.minimum_cloud_shape, p.maximum_cloud_shape)
    L = max.(Lc, p.mass_floor)
    lo = ((μ .+ 1) ./ p.maximum_mean_droplet_diameter) .^ 3
    hi = ((μ .+ 1) ./ p.minimum_mean_droplet_diameter) .^ 3
    k3 = (μ .+ 3) .* (μ .+ 2) .* (μ .+ 1)
    λ³c = clamp.(π * ρw .* Ncf .* k3 ./ (6 .* L), lo, hi)
    λ²c = cbrt.(λ³c) .^ 2
    Zc = 6 .* RadarOperator.positive_part.(Lc) .* (μ .+ 6) .* (μ .+ 5) .* (μ .+ 4) ./ (π * ρw .* λ³c)
    η = p.sutherland_coefficient .* sqrt.(T) .^ 3 ./ (T .+ p.sutherland_temperature)
    ac = p.cloud_fall_speed_multiplier * p.gravitational_acceleration * ρw ./ (18 .* η)
    c1 = ac .* (μ .+ 8) .* (μ .+ 7) ./ λ²c
    c2 = ac .^ 2 .* (μ .+ 10) .* (μ .+ 9) .* (μ .+ 8) .* (μ .+ 7) ./ λ²c .^ 2
    # rain_moments
    λ³r = clamp.(π * ρw .* max.(Nr, zero.(Nr)) ./ max.(Lr, p.mass_floor .* ρ), p.minimum_rain_slope^3, p.maximum_rain_slope^3)
    λr = cbrt.(λ³r)
    Zr = p.rain_reflectivity_factor .* RadarOperator.positive_part.(Lr) ./ (π * ρw .* λ³r)
    cr = p.rain_fall_speed_multiplier .* (p.reference_air_density ./ max.(ρ, p.minimum_fall_speed_air_density)) .^ p.density_correction_exponent
    nd = ndims(λr) + 1
    node(v) = reshape(collect(Float64, v), ntuple(_ -> 1, nd - 1)..., length(v))      # gl_x/gl_w are tuples
    D = node(p.gl_x) ./ λr
    V = rain_fall_speed_array(D, p)
    if p.scattering === nothing
        r1 = cr .* dropdims(sum(node(p.gl_w) .* V; dims = nd); dims = nd)
        r2 = cr .* cr .* dropdims(sum(node(p.gl_w) .* V .* V; dims = nd); dims = nd)
    else
        ξ = node(p.gl_w) .* scattering_ratio_array(D, p.scattering)
        m0 = dropdims(sum(ξ; dims = nd); dims = nd)
        r1 = cr .* dropdims(sum(ξ .* V; dims = nd); dims = nd) ./ m0
        r2 = cr .* cr .* dropdims(sum(ξ .* V .* V; dims = nd); dims = nd) ./ m0
        Zr = Zr .* m0
    end
    # gate_power_moments
    S0 = (Zc .+ Zr) .* 1e18 .+ p.reflectivity_floor
    F1 = (Zc .* c1 .+ Zr .* r1) .* 1e18
    F2 = (Zc .* c2 .+ Zr .* r2) .* 1e18
    S1 = S0 .* w .- F1
    S2 = S0 .* (w .* w .+ σu²) .- 2 .* w .* F1 .+ F2
    return S0, S1, S2
end

"""
    radar_sample_columns(fields, z, columns) -> (8, ncolumns, K)

The radar inputs of `store_radar_sample!` for all columns at once: `fields` = (ρ, T, ρqᶜˡ, ρnᶜˡ, ρqʳ, ρnʳ, w
centred), each nx × ny × K (ρ may be 1 × 1 × K); field 8 is the shear variance over a range gate. One gather
per field.
"""
function radar_sample_columns(fields, z, columns)
    w = fields[7]
    K = size(w, 3)
    up = vcat(2:K, K)
    down = vcat(1, 1:K-1)
    h = reshape(z[up] .- z[down], 1, 1, K)
    shear = ((w[:, :, up] .- w[:, :, down]) ./ h .* RADAR_GATE) .^ 2 ./ 12
    gathered = map((fields..., shear)) do field
        nx, ny = size(field, 1), size(field, 2)
        index = [(min(j, ny) - 1) * nx + min(i, nx) for (i, j) in columns]       # column-major, as view(field, i, j, :)
        reshape(reshape(field, nx * ny, K)[index, :], 1, length(columns), K)
    end
    return cat(gathered...; dims = 1)
end

radar_fields(model) = (interior(model.dynamics.reference_state.density), interior(model.temperature),
                       interior(model.microphysical_fields.ρqᶜˡ), interior(model.microphysical_fields.ρnᶜˡ),
                       interior(model.microphysical_fields.ρqʳ), interior(model.microphysical_fields.ρnʳ),
                       centred(interior(model.velocities.w)))

"""
    store_radar_sample_batched!(records, n, model, constants)

`store_radar_sample!` with one gather per field over the 16 columns and one write per sample.
"""
function store_radar_sample_batched!(r, n, model, c)
    r.samples[:, :, :, n] .= radar_sample_columns(radar_fields(model), c.z, c.columns)
    return nothing
end

"""
    close_radar_record_batched!(records, k, multipliers, constants)

`close_radar_record!` with the cell kernel evaluated once for all columns, levels and samples.
"""
function close_radar_record_batched!(r, k, m, c)
    law = p3f2_law(m[P3F2_LAW_IDX])
    p = radar_parameters(; scattering = c.scattering, doppler_sign = c.doppler_sign, quadrature_points = 96,
                         rain_shape = ATL_RAIN_SHAPE,
                         fall_scales = law.a, fall_exponents = law.e, fall_transition_diameters = law.d,
                         fall_plateau = law.plateau, rain_fall_speed_multiplier = m[P3T_I_JOINT],
                         dispersion_number_coefficient = 5.714e-10 * m[P3T_I_CL1],
                         dispersion_intercept = 0.2714 * m[P3T_I_CL2],
                         minimum_rain_slope = 500.0 * m[p3t_index("minimum_rain_slope")],
                         maximum_rain_slope = 100000.0 * m[p3t_index("maximum_rain_slope")],
                         density_correction_exponent = 0.54 * m[p3t_index("fall_speed_density_correction_exponent")],
                         maximum_mean_droplet_diameter = 40e-6 * m[p3t_index("maximum_mean_droplet_diameter")],
                         minimum_mean_droplet_diameter = 1e-6 * m[p3t_index("minimum_mean_droplet_diameter")])
    weights = fill(1 / length(c.offsets), length(c.offsets))
    ncolumns = length(c.columns)
    X(f) = r.samples[f, :, :, :]                                     # columns × levels × samples
    σ² = X(8) .+ reshape(r.broadening, 1, :, 1)
    S0, S1, S2 = batched_power_moments(X(1), X(2), X(3), X(4), X(5), X(6), X(7), σ², p)
    Z = zero(r.Z[:, k])
    V = zero(Z)
    W = zero(Z)
    for column in 1:ncolumns
        g = sample_gates(S0[column, :, :], S1[column, :, :], S2[column, :, :], c.gate_weights, weights, p)
        Z = Z .+ g.Z ./ ncolumns
        V = V .+ g.V ./ ncolumns
        W = W .+ g.W_dwell ./ ncolumns
    end
    j = reshape(1:size(r.Z, 2), 1, :)
    r.Z .= _pick.(j, k, Z, r.Z)
    r.V .= _pick.(j, k, V, r.V)
    r.W .= _pick.(j, k, W, r.W)
    return nothing
end
