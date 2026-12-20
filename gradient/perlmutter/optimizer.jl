# Increments are in the native units of the five forcing columns, K for SST,
# and log multipliers for the 17 selected warm-rain parameters.
const forcing_limits = (0.1 / 86400, 1e-4 / 86400, 0.001, 0.2, 0.2)
const arm_names = (:forcing, :p3, :joint)
const active_names = [P3T_NAMES[i] for i in P3_ENABLED]

function bounded_direction(gradient, radius)
    g = Float64.(gradient)
    @assert all(isfinite, g)
    n = count(!iszero, g)
    n == 0 && return zeros(Float32, size(g))
    # Diagonal preconditioning preserves the sign and support of the derivative.
    # Limit the influence of an isolated large value without clipping nearby levels.
    scale = sqrt(sum(abs2, g) / n)
    return Float32.(-0.9 .* radius .* g ./ (abs.(g) .+ scale))
end

function gradient_step(g)
    @assert length.(g) == (10850, 14, 17)
    x = reshape(g[1], 155, 14, 5)
    profiles = similar(x, Float32)
    for f in 1:5
        profiles[:, :, f] .= bounded_direction(view(x, :, :, f), forcing_limits[f])
    end
    sst = bounded_direction(g[2], 0.1)
    radii = min.(0.1, -log.(P3T_TRUST_LO[P3_ENABLED]), log.(P3T_TRUST_HI[P3_ENABLED]))
    @assert all(>(0), radii)
    p3 = bounded_direction(g[3], radii)
    return (; profiles, sst, p3)
end

function proposal(step, arm, alpha)
    @assert arm in arm_names && abs(alpha) <= 1
    a = arm == :p3 ? 0f0 : Float32(alpha)
    b = arm == :forcing ? 0f0 : Float32(alpha)
    u = (; profiles = a .* step.profiles, sst = a .* step.sst, p3 = b .* step.p3)
    for f in 1:5
        @assert maximum(abs, view(u.profiles, :, :, f)) <= forcing_limits[f]
    end
    @assert maximum(abs, u.sst) <= 0.1
    multipliers = ones(P3T_N)
    multipliers[P3_ENABLED] .= exp.(Float64.(u.p3))
    @assert all(P3T_TRUST_LO .<= multipliers .<= P3T_TRUST_HI)
    p3t_check_bounds2(multipliers)
    arm == :p3 && @assert iszero(u.profiles) && iszero(u.sst)
    arm == :forcing && @assert iszero(u.p3)
    return u
end

function save_toml(path, values)
    open(path * ".tmp", "w") do io
        TOML.print(io, values; sorted = true)
    end
    mv(path * ".tmp", path; force = true)
end

function save_controls(dir, u)
    serialize(joinpath(dir, "controls.jls"), u)
    writedlm(joinpath(dir, "profile_increments.tsv"), reshape(u.profiles, 155, :), '\t')
    writedlm(joinpath(dir, "sst_increments_K.tsv"), u.sst, '\t')
    save_toml(joinpath(dir, "warm_rain.toml"), Dict(active_names .=> exp.(Float64.(u.p3))))
end

# Search along each projected gradient independently. First take the descent step,
# then test the other sign only if needed, since the computed derivative can be wrong.
# On the short window also shrink steps that fail. Compare all arms before proceeding to the next scale.
function line_search(evaluate, step, out; full_day = false, arms = arm_names, scales = (1.0, -1.0, 0.25, -0.25))
    base = proposal(step, :joint, 0)
    start = evaluate("baseline", base)
    @assert isfinite(start)
    summary = Dict{String, Any}("baseline" => start, "direction" => "preconditioned reverse gradient",
                                "gradient_validated" => false)
    save_toml(joinpath(out, "results.toml"), summary)
    best = Dict(a => (start, 0.0, "baseline") for a in arms)
    margin = 1e-6 * max(abs(start), 1.0)
    for (k, alpha) in enumerate(scales)
        # Reserve the final part of the allocation for confirmations. With a fast
        # forecast there is time for six trials and up to three confirmations.
        if full_day && k > 1 && haskey(ENV, "ATL_END_TIME")
            cost_s = TOML.parsefile(joinpath(out, "baseline", "score.toml"))["seconds"]
            remaining = parse(Float64, ENV["ATL_END_TIME"]) - time()
            if 6 * cost_s * 1.10 > remaining
                println("Retaining time for repeats of improvements in the first round.")
                break
            end
        end
        for arm in arms
            best[arm][1] < start - margin && continue
            label = "$(arm)_$(k)"
            trial = proposal(step, arm, alpha)
            score = evaluate(label, trial)
            if isfinite(score) && score < best[arm][1] - margin
                best[arm] = (score, alpha, label)
            end
            summary[label] = Dict("score" => score, "alpha" => alpha, "improvement" => start - score)
            save_toml(joinpath(out, "results.toml"), summary)
        end
    end
    for arm in arms
        score, alpha, label = best[arm]
        confirmed = false
        if alpha != 0
            repeat_score = evaluate("$(arm)_repeat", proposal(step, arm, alpha))
            summary["$(arm)_repeat_score"] = repeat_score
            confirmed = isfinite(repeat_score) && max(score, repeat_score) <
                        start - max(margin, abs(score - repeat_score))
        end
        summary[string(arm)] = Dict("accepted" => confirmed, "best_trial" => label,
            "alpha" => confirmed ? alpha : 0.0, "score" => confirmed ? score : start)
        save_toml(joinpath(out, "results.toml"), summary)
        println("RESULT ", arm, " ", summary[string(arm)])
        flush(stdout)
    end
    return summary
end
