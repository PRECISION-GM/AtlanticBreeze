# A dense fixed window operator avoids tracing the scalar loop over ~20,000 weights.
# Each row is the exact sparse observation window used by trajectory_loss.
function window_matrix(op, minutes)
    matrix = zeros(length(op.rowptr) - 1, minutes)
    for j in axes(matrix, 1)
        for k in op.rowptr[j]:op.rowptr[j+1]-1
            matrix[j, op.cols[k]] += op.wts[k]
        end
    end
    @assert maximum(abs, sum(matrix; dims = 2) .- 1) < 1e-12
    return matrix
end

function dense_targets(targets)
    w, g, p, v = targets.water, targets.geometry, targets.presence, targets.pwv
    matrix(t) = window_matrix(t.op, targets.n_model)
    return (; water = matrix(w), geometry = matrix(g), presence = matrix(p), pwv = matrix(v),
              L = w.oL, D = w.oD, w11 = w.l11, w21 = w.l21, w22 = w.l22,
              base = g.ob, top = g.ot, g11 = fill(g.l11, length(g.ob)), g21 = fill(g.l21, length(g.ob)),
              g22 = fill(g.l22, length(g.ob)), clear_scale = fill(p.sigma, length(p.op.rowptr) - 1),
              V = v.o, V_scale = v.sigma)
end

function device_loss(r, t, radar)
    liquid = (t.water * r.L .- t.L) ./ t.w11
    drizzle = (t.water * r.D .- t.D .- t.w21 .* liquid) ./ t.w22
    base = (t.geometry * r.base .- t.base) ./ t.g11
    top = (t.geometry * r.top .- t.top .- t.g21 .* base) ./ t.g22
    cap = LossConfigV2().cap
    water = mean(liquid .^ 2 .+ drizzle .^ 2) / 2
    geometry = mean((cap .* tanh.(base ./ cap)) .^ 2 .+ (cap .* tanh.(top ./ cap)) .^ 2) / 2
    presence = mean(((t.presence * r.clear) ./ t.clear_scale) .^ 2)
    pwv = mean(((t.pwv * r.PWV .- t.V) ./ t.V_scale) .^ 2)
    v = radar.values
    m = radar.masks
    block(x, y, mask, scale) = sum(ifelse.(mask, ((x .- y) ./ scale) .^ 2, 0.0)) / sum(ifelse.(mask, 1.0, 0.0))
    velocity = block(r.V, v.V, m.V, RADAR_SCALES.V)
    width = block(r.W, v.W, m.W, RADAR_SCALES.W)
    reflectivity = block(10 .* log10.(r.Z), v.Z_dB, m.Z_dB, RADAR_SCALES.Z_dB)
    return water + geometry + presence + pwv + (velocity + width + reflectivity) / 3
end

# Independent comparison against the unmodified reference equations, first here
# and then for every saved output. There is no data transfer inside run!.
function check_loss(targets, radar, reference)
    n = reference.n_model
    u = collect(range(0.05, 0.95; length = n))
    m = size(radar.values.V)
    synthetic = (; L = 80 .* u, D = 4 .* u, base = 900 .* u, top = 1700 .* u,
                   clear = u, PWV = 2 .* u, V = fill(0.3, m), W = fill(0.1, m), Z = fill(0.01, m))
    a = device_loss(synthetic, targets, radar)
    b, _ = trajectory_loss(synthetic, reference, radar)
    @assert isfinite(a) && isapprox(a, b; rtol = 1e-12)
    println("LOSS_PRECHECK device_formula=", a, " reference=", b)
end
