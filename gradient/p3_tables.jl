# Rain-table increments for the ten P3 fall-speed-law multipliers, computed on the device inside
# `cost` so the gradient includes the table dependence. Same quadrature as p3_phase2.jl
# (p3f2_integrals): Breeze's 128 Chebyshev–Gauss nodes and diameter transform at the 200 table
# slopes, branch membership fixed by the stock transition diameters, plus exact 32-point
# Gauss–Legendre edge integrals for moved transition diameters. Written as array operations over
# (slope, node) so it traces as a few large kernels instead of ~10⁵ scalar operations.

"""
    rain_table_quadrature()

Host, once: nodes, weights, diameters and Jacobians at every table slope, the stock branch of
each diameter, and the edge-integral nodes. Returned as device arrays.
"""
function rain_table_quadrature(; device = Reactant.to_rarray)
    nodes, weights = P3F2_CHEB
    λ = [exp10(p3f2_node_log_lambda(j)) for j in 1:P3F2_NT]
    D = [PPP.transform_to_diameter(x, l) for l in λ, x in nodes]
    J = [PPP.jacobian_diameter_transform(x, l) for l in λ, x in nodes]
    branch = p3f2_stock_branch.(D)
    w = permutedims(collect(Float64, weights))
    gx, gw = P3F2_GL
    return (; λ = device(λ), D = device(D), J = device(J), w = device(w),
              on_branch = map(b -> device(Float64.(branch .== b)), (1, 2, 3, 4)),
              gx = device(permutedims(gx)), gw = device(permutedims(gw)))
end

"""
    rain_table_increments(mm, q)

Table values of the candidate fall law `mm` (ten multipliers) minus those of the stock law, as one
vector [mass velocity | number velocity | I_WD] of length 3 × 200.
"""
function rain_table_increments(mm, q)
    law = p3f2_law(mm)
    law0 = p3f2_law_stock()
    return vcat(rain_table_values(law, q)...) .- vcat(rain_table_values(law0, q)...)
end

branch_speed(b, D, law) = b == 4 ? law.plateau .+ zero.(D) : law.a[b] .* p3f2_mass_ratio.(D) .^ law.e[b]

function rain_table_values(law, q)
    D, J, w, λ = q.D, q.J, q.w, q.λ
    W = sum(q.on_branch[b] .* branch_speed(b, D, law) for b in 1:4)
    psd = exp.(-λ .* D) .* J .* w
    nm = vec(sum(W .* D .^ 3 .* psd; dims = 2))
    dm = vec(sum(D .^ 3 .* psd; dims = 2))
    nn = vec(sum(W .* psd; dims = 2))
    dn = vec(sum(psd; dims = 2))
    ev = vec(sum(D .* sqrt.(W .* D) .* psd; dims = 2))
    for b in 1:3
        half = (law.d[b] - P3F2_D0[b]) / 2
        De = P3F2_D0[b] .+ half .* (1 .+ q.gx)                              # 1 × 32
        lo = branch_speed(b, De, law)
        hi = branch_speed(b + 1, De, law)
        edge = q.gw .* half .* exp.(-λ .* De)                               # 200 × 32
        nm = nm .+ vec(sum(edge .* (lo .- hi) .* De .^ 3; dims = 2))
        nn = nn .+ vec(sum(edge .* (lo .- hi); dims = 2))
        ev = ev .+ vec(sum(edge .* De .* (sqrt.(lo .* De) .- sqrt.(hi .* De)); dims = 2))
    end
    return nm ./ max.(dm, P3F2_DIVISOR_FLOOR), nn ./ max.(dn, P3F2_DIVISOR_FLOOR), ev
end
