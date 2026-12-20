include("optimizer.jl")

# Read results only after the entire trajectory has returned.
function save_applied_controls(dir, state, frozen)
    # Measure the change actually represented in Float32, including any rounded-away entries.
    h = state.handles
    fields = map(keys(CONTROL_FIELDS)) do name
        applied = Array(parent(h.series[name]))[1, 1, frozen.interior_z, :]
        original = Array(frozen.references.series[name])[1, 1, frozen.interior_z, :]
        applied .- original
    end
    profiles = cat(fields...; dims=3)
    sst = Array(h.sst) .- Array(frozen.references.sst)
    multipliers = Array(h.multipliers)[1:P3T_N]
    serialize(joinpath(dir, "applied.jls"), (; profiles, sst, multipliers))
    return Dict("max_profile_changes" => [maximum(abs, a) for a in fields],
                "max_sst_change" => maximum(abs, sst),
                "max_p3_change" => maximum(abs, multipliers .- 1))
end

function score_trial(compiled, simulation, initial, frozen, targets, radar, out, label, u, full_day)
    dir = mkdir(joinpath(out, label))
    save_controls(dir, u)
    inputs = map(Reactant.to_rarray, (vec(u.profiles), u.sst, u.p3))
    stage("trial_" * label)
    seconds = @elapsed result = compiled(inputs..., simulation, initial, frozen)
    state = simulation.callbacks[:case].func
    r = state.records
    records = map(Array, (; r.L, r.D, r.base, r.top, r.clear, r.PWV, r.V, r.W, r.Z))
    serialize(joinpath(dir, "predictions.jls"), records)
    metrics = Dict{String, Any}("label" => label, "seconds" => seconds, "minutes" => length(records.L))
    if full_day
        final_time, steps, device_J = Float64.(result)
        @assert final_time == 43280 && steps == 43280 && length(records.L) == 721
        metrics["time_s"] = final_time
        metrics["steps"] = steps
        merge!(metrics, save_applied_controls(dir, state, frozen))
    else
        @assert length(records.L) == 10
        device_J = Float64(result)
    end

    valid = isfinite(device_J) && all(a -> all(isfinite, a), records) && all(>(0), records.Z)
    score, blocks = valid ? trajectory_loss(records, targets, radar) : (Inf, (;))
    for (name, value) in pairs(blocks)
        metrics[string(name)] = Float64(value)
    end
    metrics["J"] = Float64(score)
    metrics["device_J"] = device_J
    metrics["finite"] = valid && isfinite(score)
    save_toml(joinpath(dir, "score.toml"), metrics)
    println("TRIAL ", label, " J=", score, " device_J=", device_J, " seconds=", seconds, " ", blocks)
    flush(stdout)
    metrics["finite"] || return Inf
    @assert isapprox(score, device_J; atol = 1e-7, rtol = 1e-6)
    return Float64(score)
end

function calibrate_from_gradient(compiled, simulation, initial, frozen, objective, run_case, g, out; full_day)
    @assert Tuple(g.fields) == Tuple(keys(CONTROL_FIELDS)) && g.names == active_names
    @assert g.z ≈ run_case.z && g.knots == Array(run_case.handles.times)
    @assert length.(g.gradients) == (10850, 14, 17)
    increment = gradient_step(g.gradients)
    radar = (; values = map(Array, objective.radar_targets.values),
               masks = map(Array, objective.radar_targets.masks))
    serialize(joinpath(out, "targets.jls"), (; targets = objective.targets, radar))
    serialize(joinpath(out, "design.jls"), (; z = g.z, times = g.knots, names = g.names, fields = g.fields,
              registry = P3T_REGISTRY_HASH, gradient = g.gradients, increment))
    evaluate(label, u) = score_trial(compiled, simulation, initial, frozen, objective.targets,
                                     radar, out, label, u, full_day)
    scales = full_day ? (1.0, -1.0) : (1.0, -1.0, 0.25, -0.25)
    return line_search(evaluate, increment, out; scales, full_day)
end
