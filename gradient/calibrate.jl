# ATLANTIC_CALIBRATION: fit the controls to the observations with the trajectory gradient, and record every evaluation.
#
# "p3" fits the 17 warm-rain log-multipliers, "forcing" the forcing and SST increments, and "joint" both. Each iteration
# computes the gradient at the current controls, moves along a bounded descent direction, and keeps the best of a few
# step lengths. "evaluate" runs the baseline and the controls saved in ATLANTIC_CALIBRATION_CONTROLS (colon-separated
# best.jls files) forward only, for other rounding seeds and for a longer window whose second part was not fitted.
#
# ATLANTIC_CALIBRATION_FITTED_MINUTES (default 90) is the length of the fitted window; later minutes are held out.
# ATLANTIC_CALIBRATION_P3 (default all 17) names the P3 multipliers to fit, separated by commas.
# ATLANTIC_CALIBRATION_FORCING_SMOOTHING (m, default 0) is the standard deviation in height of the Gaussian that smooths
# every change of the forcing. The gradient is resolved by level, and unsmoothed steps make profiles jagged.
#
# The host sees only controls, gradients and records between runs. Files in <result directory>/calibration:
#   setup.jls            observations, targets of each scoring window, coordinates, bounds and control names
#   evaluation_NNN.jls   controls, cost, loss blocks and minute records of one forward run
#   gradient_NNN.jls     controls, cost and gradient of one reverse run
#   best.jls             the best controls so far
#   log.toml             one summary entry per run, in order
using Serialization

const CALIBRATION_ARMS = ("p3", "forcing", "joint")

# Largest change of each forcing entry in one unit step, and over the whole fit: T (K/s), q (kg/kg/s), w (m/s), ug, vg (m/s).
const FORCING_STEP = (T = 0.1 / 86400, q = 1e-4 / 86400, w = 0.001, ug = 0.2, vg = 0.2)
const FORCING_BOUND = map(step -> 5 * step, FORCING_STEP)
const SST_STEP = 0.1            # K
const SST_BOUND = 0.5           # K
const P3_STEP = 0.1             # log-multiplier; the bound is two prior standard deviations, inside the registry's validity box

const INITIAL_SCALE = 0.25      # first step length, in unit steps
const LARGEST_SCALE = 4.0
const SMALLEST_SCALE = 0.01
# Runs that differ only in their rounding seed differ by about 0.003 in the cost; a smaller decrease is not kept.
const COST_MARGIN = 0.01

const FITTED_MINUTES = parse(Int, get(ENV, "ATLANTIC_CALIBRATION_FITTED_MINUTES", "90"))
const FORCING_SMOOTHING = parse(Float64, get(ENV, "ATLANTIC_CALIBRATION_FORCING_SMOOTHING", "0"))
const FITTED_P3_NAMES = split(get(ENV, "ATLANTIC_CALIBRATION_P3", join([P3T_NAMES[i] for i in P3_ENABLED], ',')), ','; keepempty = false)
const FITTED_P3 = [P3T_NAMES[i] in FITTED_P3_NAMES for i in P3_ENABLED]
count(FITTED_P3) == length(FITTED_P3_NAMES) || error("ATLANTIC_CALIBRATION_P3 names an unknown or disabled control: $FITTED_P3_NAMES")
FORCING_SMOOTHING >= 0 || error("ATLANTIC_CALIBRATION_FORCING_SMOOTHING=$FORCING_SMOOTHING m must not be negative")

p3_bounds() = (max.(-2 .* P3T_PRIOR_SIGMA[P3_ENABLED], log.(P3T_MULT_LO[P3_ENABLED])),
               min.(2 .* P3T_PRIOR_SIGMA[P3_ENABLED], log.(P3T_MULT_HI[P3_ENABLED])))

# Descent direction with every entry smaller than `step`: proportional to the gradient where it is small, saturating
# where it is large. Entries with zero gradient do not move.
function bounded_direction(gradient, step)
    active = filter(!iszero, gradient)
    isempty(active) && return zero(gradient)
    typical = sqrt(sum(abs2, active) / length(active))
    return -step .* gradient ./ (abs.(gradient) .+ typical)
end

# Weights S of a Gaussian mean over height, with each level counted by its thickness. Rows sum to one, so a smoothed
# step is never larger than the unsmoothed one.
function height_smoothing(z, faces, width)
    width == 0 && return Float64.(z .== z')
    weights = exp.(-((z .- z') ./ width) .^ 2 ./ 2) .* diff(faces)'
    return weights ./ sum(weights; dims = 2)
end

# With x = S c the gradient with respect to c is Sᵀ ∂J/∂x, so stepping c along its own descent direction and applying S
# still lowers the cost.
function smooth_direction(gradient, step, S)
    Nknots = length(gradient) ÷ size(S, 1)
    coefficients = S' * reshape(gradient, :, Nknots)
    return vec(S * reshape(bounded_direction(vec(coefficients), step), :, Nknots))
end

function descent_direction(arm, gradient, Nz, Nknots, S)
    direction = map(zero, gradient)
    if arm in ("forcing", "joint")
        for (i, step) in enumerate(FORCING_STEP)
            entries = (i - 1) * Nz * Nknots + 1:i * Nz * Nknots
            direction.x[entries] .= smooth_direction(gradient.x[entries], step, S)
        end
        direction.s .= bounded_direction(gradient.s, SST_STEP)
    end
    if arm in ("p3", "joint")
        direction.θ .= bounded_direction(gradient.θ .* FITTED_P3, P3_STEP)
    end
    return direction
end

# The controls a step of length `scale` reaches, held inside the bounds of the fit.
function step_controls(controls, direction, scale, Nz, Nknots)
    moved = map((c, d) -> c .+ scale .* d, controls, direction)
    for (i, bound) in enumerate(FORCING_BOUND)
        entries = (i - 1) * Nz * Nknots + 1:i * Nz * Nknots
        moved.x[entries] .= clamp.(moved.x[entries], -bound, bound)
    end
    moved.s .= clamp.(moved.s, -SST_BOUND, SST_BOUND)
    moved.θ .= clamp.(moved.θ, p3_bounds()...)
    multipliers = ones(P3T_N)
    multipliers[P3_ENABLED] .= exp.(moved.θ)
    p3t_check_bounds2(multipliers)
    return moved
end

"""
    search_step(trial, controls, J, scale)

Try steps from `controls`, whose cost is `J`, starting at length `scale`. Lengthen the step while the cost keeps falling,
or shorten it until the cost falls by more than `COST_MARGIN`. `trial(α)` returns the controls at length α and their cost.
Return the best controls, their cost and step length; `controls` itself when no step is good enough.
"""
function search_step(trial, controls, J, scale)
    α = scale
    candidate, J_candidate = trial(α)
    while J_candidate >= J - COST_MARGIN
        α /= 4
        α >= SMALLEST_SCALE || return controls, J, scale
        candidate, J_candidate = trial(α)
    end
    best, J_best, α_best = candidate, J_candidate, α
    # After shortening, the longer step is already known to be worse.
    while α_best >= scale && 2 * α_best <= LARGEST_SCALE
        candidate, J_candidate = trial(2 * α_best)
        J_candidate < J_best || break
        best, J_best, α_best = candidate, J_candidate, 2 * α_best
    end
    return best, J_best, α_best
end

"""
    scoring_window(name, minutes, start_h, radar)

Targets for the records `minutes` of the run, frozen from the observations as if the window were a run of its own, so
no averaging window crosses its edges.
"""
function scoring_window(name, minutes, start_h, radar)
    targets, information = freeze_targets(read_observations(OBS_FILE), start_h + first(minutes) / 60, length(minutes), SpecV21(; protocol = OBJECTIVE_PROTOCOL))
    return (; name, minutes, targets, information, radar = map(group -> map(a -> a[:, minutes], group), radar))
end

function score(records, window)
    selected = map(a -> ndims(a) == 1 ? a[window.minutes] : a[:, window.minutes], records)
    J, blocks = trajectory_loss(selected, window.targets, window.radar)
    return (; J, blocks...)
end

function calibrate(mode, compiled_cost, x, s, θ, simulation, initial, frozen, case, start_h, measurements, directory)
    mode in (CALIBRATION_ARMS..., "evaluate") || error("ATLANTIC_CALIBRATION=$mode is not p3, forcing, joint or evaluate")
    ATL_P3 || error("the calibration needs ATLANTIC_MICROPHYSICS=p3")
    output = mkpath(joinpath(directory, "calibration"))
    Nz, Nknots = frozen.shape
    state = simulation.callbacks[:case].func
    record_names = (:L, :D, :PWV, :base, :top, :clear, :V, :W, :Z)
    Nminutes = length(state.records.L)
    began = time()

    S = height_smoothing(case.z, case.faces, FORCING_SMOOTHING)

    # Scoring windows. Only the first is fitted, so a fit must not run past it.
    mode == "evaluate" || Nminutes == FITTED_MINUTES || error("a fit of $FITTED_MINUTES minutes cannot use a run of $Nminutes minutes")
    radar = map(group -> map(Array, group), frozen.radar_targets)
    windows = [scoring_window("fitted", 1:FITTED_MINUTES, start_h, radar)]
    Nminutes >= FITTED_MINUTES + 60 && push!(windows, scoring_window("held out", FITTED_MINUTES+1:Nminutes, start_h, radar))

    observations = read_observations(OBS_FILE)
    observed = findall(h -> start_h - 1e-6 <= h <= start_h + Nminutes / 60 + 1e-6, observations.hour)
    radar_file = deserialize(RADAR_TARGETS)
    gates = findall(z -> case.faces[1] + RADAR_GATE / 2 <= z <= case.faces[end] - RADAR_GATE / 2, radar_file.z_m)
    lower, upper = p3_bounds()
    serialize(joinpath(output, "setup.jls"),
              (; mode, start_h, record_hours = start_h .+ (1:Nminutes) ./ 60, z = case.z, faces = case.faces, dx = case.dx,
                 knot_times = Array(case.handles.times), t0 = case.t0, epoch = case.config["epoch"],
                 control_fields = keys(CONTROL_FIELDS), p3_names = [P3T_NAMES[i] for i in P3_ENABLED],
                 reference_forcing = map(a -> Float64.(Array(a)[1, 1, frozen.interior_z, :]), frozen.references.series),
                 reference_sst = Array(frozen.references.sst), forcing_step = FORCING_STEP, forcing_bound = FORCING_BOUND,
                 sst_step = SST_STEP, sst_bound = SST_BOUND, p3_step = P3_STEP, p3_bounds = (lower, upper),
                 fitted_p3 = FITTED_P3, forcing_smoothing = FORCING_SMOOTHING, radar_scales = RADAR_SCALES,
                 objective_protocol = OBJECTIVE_PROTOCOL,
                 rain_shape = ATL_RAIN_SHAPE, rain_evaporation_number = ATL_RAIN_EVAPORATION_NUMBER,
                 radar_heights = radar_file.z_m[gates], radar, windows,
                 observations = map(a -> a isa AbstractVector && length(a) == length(observations.hour) ? a[observed] : a, observations),
                 aerosol = "prognostic (aer1)", float_type = string(ATL_FT), seed = Int(ATL_STAGE_ROUNDING_SEED),
                 state_file = WINDOW_STATE_128, state_sha256 = WINDOW_STATE_128_SHA256,
                 observation_file = OBS_FILE, observation_sha256 = bytes2hex(open(SHA.sha256, OBS_FILE)),
                 radar_target_file = RADAR_TARGETS, radar_target_sha256 = bytes2hex(open(SHA.sha256, RADAR_TARGETS))))

    log = Dict{String, Any}[]
    function save_log!(entry)
        entry["utc"] = Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS")
        push!(log, entry)
        open(io -> TOML.print(io, Dict("run" => log); sorted = true), joinpath(output, "log.toml"), "w")
        flush(stdout)
        return nothing
    end
    numbered(kind) = joinpath(output, @sprintf("%s_%03d.jls", kind, length(log) + 1))
    device(controls) = map(Reactant.to_rarray, controls)

    function evaluate(controls; label, iteration = 0, scale = 0.0, predicted = 0.0)
        c = device(controls)
        seconds = @elapsed J_run = Float64(compiled_cost(c.x, c.s, c.θ, simulation, initial, frozen))
        records = map(Array, NamedTuple{record_names}(state.records))
        scores = [score(records, window) for window in windows]
        # The host scores must reproduce the compiled cost when the window is the one the run was compiled for.
        Nminutes == FITTED_MINUTES && !isapprox(scores[1].J, J_run; rtol = 1e-6) && @warn "host and compiled costs differ" J_run scores[1].J
        file = numbered("evaluation")
        serialize(file, (; label, iteration, scale, predicted, controls, J = J_run, scores, window_names = [w.name for w in windows], records, seconds))
        @printf "EVALUATION %-10s iteration=%d scale=%.4g J=%.5f predicted change=%.4f (%.0f s)\n" label iteration scale J_run predicted seconds
        save_log!(Dict{String, Any}("kind" => "evaluation", "label" => label, "iteration" => iteration, "scale" => scale,
                                    "predicted_change" => predicted, "J" => J_run, "seconds" => seconds, "file" => basename(file),
                                    "scores" => Dict(w.name => Dict(string(k) => v for (k, v) in pairs(r)) for (w, r) in zip(windows, scores))))
        return J_run
    end

    zero_controls = (; x = zeros(length(x)), s = zeros(length(s)), θ = zeros(length(θ)))

    if mode == "evaluate"
        evaluate(zero_controls; label = "baseline")
        for file in split(get(ENV, "ATLANTIC_CALIBRATION_CONTROLS", ""), ':'; keepempty = false)
            saved = deserialize(String(file))
            saved.p3_names == [P3T_NAMES[i] for i in P3_ENABLED] || error("$file was fitted with other P3 controls")
            evaluate(saved.controls; label = saved.arm)
        end
        return nothing
    end

    iterations = parse(Int, get(ENV, "ATLANTIC_CALIBRATION_ITERATIONS", "6"))
    hours = parse(Float64, get(ENV, "ATLANTIC_CALIBRATION_HOURS", "20"))      # start no iteration after this many hours
    stage("compile_gradient")
    measurements["gradient_compile_s"] = @elapsed compiled_gradient =
        @compile compile_options = ATL_COMPILE_OPTIONS cost_and_gradient(gradient_arguments(x, s, θ, simulation)..., initial, frozen)
    save_measurements()

    save_best(controls, J, iteration) =
        serialize(joinpath(output, "best.jls"), (; arm = mode, controls, J, iteration, p3_names = [P3T_NAMES[i] for i in P3_ENABLED]))

    stage("calibrate")
    controls = zero_controls
    J = evaluate(controls; label = "baseline")
    save_best(controls, J, 0)
    scale = INITIAL_SCALE
    for iteration in 1:iterations
        (time() - began) / 3600 < hours || break
        GC.gc()                                       # free the previous shadows before allocating new ones
        c = device(controls)
        seconds = @elapsed (J_gradient, gx, gs, gθ) = compiled_gradient(gradient_arguments(c.x, c.s, c.θ, simulation)..., initial, frozen)
        gradient = (; x = Array(gx), s = Array(gs), θ = Array(gθ))
        file = numbered("gradient")
        serialize(file, (; arm = mode, iteration, controls, J = Float64(J_gradient), gradient, seconds))
        nonfinite = sum(g -> count(!isfinite, g), gradient)
        @printf "GRADIENT iteration=%d J=%.5f norms=%s nonfinite=%d (%.0f s)\n" iteration Float64(J_gradient) string(map(g -> sqrt(sum(abs2, g)), values(gradient))) nonfinite seconds
        save_log!(Dict{String, Any}("kind" => "gradient", "label" => mode, "iteration" => iteration, "J" => Float64(J_gradient),
                                    "seconds" => seconds, "nonfinite" => nonfinite, "file" => basename(file),
                                    "norms" => [sqrt(sum(abs2, g)) for g in gradient]))
        nonfinite == 0 || error("nonfinite gradient at iteration $iteration")

        direction = descent_direction(mode, gradient, Nz, Nknots, S)
        function trial(α)
            candidate = step_controls(controls, direction, α, Nz, Nknots)
            predicted = sum(sum(g .* (new .- old)) for (g, new, old) in zip(gradient, candidate, controls))
            return candidate, evaluate(candidate; label = mode, iteration, scale = α, predicted)
        end
        best, J_best, scale = search_step(trial, controls, J, scale)
        if best === controls
            println("CALIBRATION stopped: no step along the gradient lowered the cost by more than ", COST_MARGIN)
            break
        end
        controls, J = best, J_best
        save_best(controls, J, iteration)
        println("ACCEPTED iteration=$iteration scale=$scale J=$J")
    end
    measurements["J_calibrated"] = J
    measurements["peak_device_bytes"] = Reactant.XLA.allocatorstats().peak_bytes_in_use
    return nothing
end
