# Figures of the calibration recorded by gradient/calibrate.jl.
#
#     julia --project=. scripts/plot_calibration.jl output_directory gradient_check.log fit_directories validation_directories
#
# The last two arguments are comma-separated <run>/calibration directories: one per fit (p3, forcing, joint), and one
# per rounding seed for the evaluations over the longer window. The aerosol is prognostic in every run. Radar error
# scales are provisional. Also writes scores.csv, the numbers behind the score figures.
using CairoMakie
using Printf
using Serialization
using Statistics
using TOML
include(joinpath(@__DIR__, "..", "gradient", "observations", "v2.1", "loss_v2.jl"))     # types stored in setup.jls

output, check_log = ARGS[1:2]
fit_directories, validation_directories = split.(ARGS[3:4], ','; keepempty = false)
mkpath(output)

const RUNS = (baseline = (name = "baseline", color = colorant"#6b6a66", marker = :rect),
              p3 = (name = "rain parameters", color = colorant"#2a78d6", marker = :circle),
              forcing = (name = "forcing + SST", color = colorant"#eda100", marker = :utriangle),
              joint = (name = "both", color = colorant"#1baf7a", marker = :diamond))
const INK = colorant"#1f1e1c"
const MUTED = colorant"#6b6a66"
const HELD_OUT = (colorant"#6b6a66", 0.10)
const BLOCKS = (J = "total loss", J_L_marginal = "liquid water path", J_D_marginal = "drizzle water path",
                J_base_marginal = "cloud base", J_top_marginal = "cloud top", J_pwv = "water vapour path",
                radar_V = "radar velocity", radar_W = "radar spectral width", radar_Z = "radar reflectivity")
run_style(label) = RUNS[Symbol(label)]

set_theme!(Theme(fontsize = 15, textcolor = INK, backgroundcolor = :white,
                 Axis = (xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06), topspinevisible = false,
                         rightspinevisible = false, titlealign = :left, titlesize = 15, titlefont = :regular)))
save_figure(name, figure) = (save(joinpath(output, name * ".png"), figure; px_per_unit = 2); println("wrote ", name, ".png"))

load_runs(directory, kind) = [deserialize(joinpath(directory, file)) for file in sort(readdir(directory)) if startswith(file, kind * "_")]
fits = map(fit_directories) do directory
    (; setup = deserialize(joinpath(directory, "setup.jls")), best = deserialize(joinpath(directory, "best.jls")),
       evaluations = load_runs(directory, "evaluation"))
end
validations = map(validation_directories) do directory
    (; setup = deserialize(joinpath(directory, "setup.jls")), evaluations = load_runs(directory, "evaluation"))
end

# The evaluations kept by a fit: the baseline, then the lowest cost of each iteration that improved on the one before.
function accepted(evaluations)
    kept = [first(evaluations)]
    for iteration in 1:maximum(e -> e.iteration, evaluations)
        tried = filter(e -> e.iteration == iteration, evaluations)
        isempty(tried) && continue
        best = argmin(e -> e.J, tried)
        best.J < last(kept).J && push!(kept, best)
    end
    return kept
end

# 1. Gradient against centered finite differences, by control and size of the cost change.
let
    checks = [match(r"FD_DIRECTION (\S+)\s+ΔJ=(\S+).*FD/AD=(\S+)", line) for line in eachline(check_log)]
    checks = [(String(c[1]), parse(Float64, c[2]), parse(Float64, c[3])) for c in checks if c !== nothing]
    names = ["T" => "temperature", "q" => "moisture", "w" => "vertical velocity", "ug" => "east-west wind",
             "vg" => "north-south wind", "sst" => "sea surface temperature", "p3" => "rain parameters"]
    figure = Figure(size = (820, 420))
    axis = Axis(figure[1, 1]; xlabel = "finite-difference slope / computed gradient", yreversed = true,
                yticks = (1:length(names), last.(names)), title = "Gradient check at 32 × 32 (1 = perfect agreement)")
    vlines!(axis, 1; color = INK, linewidth = 1)
    for (change, marker, color) in ((0.1, :rect, colorant"#9ec5f4"), (0.03, :circle, colorant"#2a78d6"), (0.01, :utriangle, colorant"#0d366b"))
        rows = [(ratio, findfirst(==(control), first.(names))) for (control, size, ratio) in checks if size == change]
        scatter!(axis, first.(rows), last.(rows); marker, color, markersize = 14, label = "$change")
    end
    Legend(figure[1, 2], axis, "aimed change\nin loss"; framevisible = false)
    save_figure("1_gradient_check", figure)
end

# 2. Loss against iteration: the total and every block, each with its own scale.
let
    figure = Figure(size = (1100, 860))
    for (n, (block, title)) in enumerate(pairs(BLOCKS))
        axis = Axis(figure[fldmod1(n, 3)...]; title, xticks = 0:6, xlabel = n > 6 ? "iteration" : "", ylabel = n % 3 == 1 ? "loss" : "")
        for fit in fits
            (; name, color, marker) = run_style(fit.setup.mode)
            kept = accepted(fit.evaluations)
            scatterlines!(axis, [e.iteration for e in kept], [e.scores[1][block] for e in kept]; color, marker, linewidth = 2, markersize = 10, label = name)
        end
        ylims!(axis, 0, 1.08 * maximum(e.scores[1][block] for fit in fits for e in accepted(fit.evaluations)))
    end
    Legend(figure[4, 1:3], contents(figure[1, 1])[1]; orientation = :horizontal, framevisible = false)
    Label(figure[0, 1:3], "Loss over the fitted window, 13:30–15:00 UTC (32 × 32, rounding seed 1)"; halign = :left, fontsize = 18, tellwidth = false)
    save_figure("2_loss_by_iteration", figure)
end

# 3. Change of the loss predicted by the gradient against the change found by the forward run.
let
    figure = Figure(size = (640, 560))
    axis = Axis(figure[1, 1]; xlabel = "decrease predicted by the gradient", ylabel = "decrease found by the forward run",
                title = "Every step tried")
    largest = maximum(-e.predicted for fit in fits for e in fit.evaluations)
    lines!(axis, [0, largest], [0, largest]; color = MUTED, linewidth = 1, linestyle = :dash, label = "equal")
    hlines!(axis, 0; color = INK, linewidth = 1)
    for fit in fits
        (; name, color, marker) = run_style(fit.setup.mode)
        kept = Dict(e.iteration => e.J for e in accepted(fit.evaluations))
        start(iteration) = kept[maximum(filter(<(iteration), keys(kept)))]
        steps = filter(e -> e.iteration > 0, fit.evaluations)
        scatter!(axis, [-e.predicted for e in steps], [start(e.iteration) - e.J for e in steps]; color, marker, markersize = 13, label = name)
    end
    axislegend(axis; position = :lt, framevisible = false)
    save_figure("3_predicted_and_actual_change", figure)
end

# 4. Rain parameters: fitted multipliers inside their allowed range.
let
    fitted = filter(fit -> fit.setup.mode != "forcing", fits)
    parameters = first(fitted).best.p3_names
    lower, upper = first(fitted).setup.p3_bounds
    figure = Figure(size = (980, 620))
    axis = Axis(figure[1, 1]; xscale = log2, xticks = [0.5, 0.67, 0.8, 1, 1.25, 1.5, 2], yreversed = true, xlabel = "multiplier (bar: allowed range)",
                yticks = (1:length(parameters), replace.(parameters, '_' => ' ')), title = "Fitted rain parameters")
    rangebars!(axis, 1:length(parameters), exp.(lower), exp.(upper); direction = :x, color = (MUTED, 0.3), linewidth = 7)
    vlines!(axis, 1; color = INK, linewidth = 1)
    for (fit, offset) in zip(fitted, (-0.16, 0.16))
        (; name, color, marker) = run_style(fit.setup.mode)
        scatter!(axis, exp.(fit.best.controls.θ), (1:length(parameters)) .+ offset; color, marker, markersize = 13, strokecolor = :white, strokewidth = 1, label = name)
    end
    Legend(figure[1, 2], axis; framevisible = false)
    save_figure("4_rain_parameters", figure)
end

# 5. Forcing and SST increments, as fractions of the largest allowed change.
let
    fitted = filter(fit -> fit.setup.mode != "p3", fits)
    titles = ("temperature", "moisture", "vertical velocity", "east-west wind", "north-south wind")
    figure = Figure(size = (1280, 330 * length(fitted) + 260))
    colormap = cgrad([colorant"#1c5cab", colorant"#f0efec", colorant"#b8322f"])
    local image
    for (row, fit) in enumerate(fitted)
        (; setup, best) = fit
        hours = setup.start_h .+ (setup.knot_times .- setup.t0) ./ 3600
        # The knots that bracket the fitted window: 13:00, 14:00 and 15:00.
        knots = findall(h -> 12.9 < h < 15.1, hours)
        increments = reshape(best.controls.x, length(setup.z), length(hours), :)
        for (i, bound) in enumerate(setup.forcing_bound)
            axis = Axis(figure[row, i]; title = titles[i], xticks = (hours[knots], [@sprintf("%d:00", h) for h in hours[knots]]),
                        ylabel = i == 1 ? run_style(setup.mode).name * "\nheight (km)" : "", yticklabelsvisible = i == 1)
            image = heatmap!(axis, hours[knots], setup.z ./ 1000, permutedims(increments[:, knots, i]) ./ bound; colormap, colorrange = (-1, 1))
            ylims!(axis, 0, 3)
        end
    end
    Colorbar(figure[1:length(fitted), 6], image; label = "increment / largest allowed")
    axis = Axis(figure[length(fitted)+1, 1:5]; ylabel = "SST increment (K)", xlabel = "UTC", height = 150,
                xticks = (12:17, ["$h:00" for h in 12:17]))
    for fit in fitted
        (; name, color, marker) = run_style(fit.setup.mode)
        hours = fit.setup.start_h .+ (fit.setup.knot_times .- fit.setup.t0) ./ 3600
        knots = findall(h -> 11.9 < h < 17.1, hours)
        scatterlines!(axis, hours[knots], fit.best.controls.s[knots]; color, marker, linewidth = 2, markersize = 12, label = name)
    end
    hlines!(axis, first(fitted).setup.sst_bound; color = MUTED, linestyle = :dash, linewidth = 1)
    axislegend(axis; position = :rt, framevisible = false)
    bounds = first(fitted).setup.forcing_bound
    Label(figure[0, 1:6], @sprintf("Fitted forcing increments. Largest allowed: %.1f K/day, %.1f g/kg/day, %.0f mm/s, %.0f m/s, %.0f m/s",
                                   86400 * bounds.T, 86400e3 * bounds.q, 1000 * bounds.w, bounds.ug, bounds.vg); halign = :left, fontsize = 18, tellwidth = false)
    save_figure("5_forcing_increments", figure)
end

isempty(validations) && exit()
(; setup, evaluations) = first(validations)
shade_held_out!(axis) = vspan!(axis, setup.start_h + 1.5, setup.start_h + 3; color = HELD_OUT)
hour_ticks = (13.5:0.5:16.5, ["13:30", "14:00", "14:30", "15:00", "15:30", "16:00", "16:30"])

# 6. Observed and modelled series: minute values, before the averaging that the loss applies to both.
let
    observed = setup.observations
    figure = Figure(size = (1150, 1080), figure_padding = (16, 36, 16, 16))
    panels = (("liquid water path (g m⁻²)", observed.lwp, :L), ("drizzle water path (g m⁻²)", observed.drizzle_lwp, :D),
              ("cloud base (m)", observed.cloud_base, :base), ("cloud top (m)", observed.cloud_top, :top), ("water vapour path (cm)", observed.pwv, :PWV))
    for (row, (title, values, name)) in enumerate(panels)
        axis = Axis(figure[row, 1]; title, xticks = hour_ticks, xticklabelsvisible = row == length(panels))
        shade_held_out!(axis)
        scatter!(axis, observed.hour, values; color = INK, markersize = 5, label = "observed")
        for evaluation in evaluations
            style = run_style(evaluation.label)
            lines!(axis, setup.record_hours, evaluation.records[name]; style.color, linewidth = 2, label = style.name)
        end
        xlims!(axis, setup.start_h, setup.start_h + 3)
    end
    Legend(figure[length(panels)+1, 1], contents(figure[1, 1])[1]; orientation = :horizontal, framevisible = false)
    Label(figure[0, 1], "Observed and modelled cloud, rounding seed $(setup.seed). Shaded: held out of the fit"; halign = :left, fontsize = 18, tellwidth = false)
    save_figure("6_series", figure)
end

# 7. Radar: observed, baseline and each fit.
let
    columns = [("observed", nothing); [(run_style(e.label).name, e.records) for e in evaluations]]
    fields = ((:Z_dB, "reflectivity (dBZ)", (-50, 10), cgrad([colorant"#eef4fd", colorant"#2a78d6", colorant"#0d2a52"]), r -> 10 .* log10.(r.Z)),
              (:V, "Doppler velocity\n(m s⁻¹, up positive)", (-3, 3), cgrad([colorant"#1c5cab", colorant"#f0efec", colorant"#b8322f"]), r -> r.V),
              (:W, "spectral width (m s⁻¹)", (0, 1.2), cgrad([colorant"#eef4fd", colorant"#2a78d6", colorant"#0d2a52"]), r -> r.W))
    figure = Figure(size = (320 * length(columns) + 160, 860))
    for (row, (name, label, colorrange, colormap, model)) in enumerate(fields)
        mask = setup.radar.masks[name]
        local image
        for (column, (title, records)) in enumerate(columns)
            values = records === nothing ? setup.radar.values[name] : model(records)
            # Only gates with an observation enter the loss, so the model is shown at those gates.
            shown = ifelse.(mask, values, NaN)
            axis = Axis(figure[row, column]; title = row == 1 ? title : "", xticks = ([13.5, 14.5, 15.5, 16.5], ["13:30", "14:30", "15:30", "16:30"]),
                        xticklabelsvisible = row == length(fields), yticklabelsvisible = column == 1, ylabel = column == 1 ? "height (km)" : "")
            image = heatmap!(axis, setup.record_hours, setup.radar_heights ./ 1000, permutedims(shown); colorrange, colormap)
            vlines!(axis, setup.start_h + 1.5; color = INK, linestyle = :dash, linewidth = 1)
            ylims!(axis, 0, 1.6)
        end
        Colorbar(figure[row, length(columns)+1], image; label)
    end
    Label(figure[0, 1:length(columns)], "Radar at the gates used by the loss, seed $(setup.seed). Right of dashed line: held out"; halign = :left, fontsize = 18, tellwidth = false)
    save_figure("7_radar", figure)
end

# 8. Scores of the fitted and held-out periods for every rounding seed.
let
    arms = [k for k in keys(RUNS) if any(e -> e.label == string(k), evaluations)]
    figure = Figure(size = (1150, 900))
    for (n, (block, title)) in enumerate(pairs(BLOCKS))
        axis = Axis(figure[fldmod1(n, 3)...]; title, xticks = ([1, 2], ["fitted\n13:30–15:00", "held out\n15:00–16:30"]), ylabel = n % 3 == 1 ? "loss" : "")
        for (column, arm) in enumerate(arms)
            (; name, color, marker) = RUNS[arm]
            points = [Point2f(period + 0.17 * (column - (length(arms) + 1) / 2), e.scores[period][block])
                      for v in validations for e in v.evaluations if e.label == string(arm) for period in 1:2]
            scatter!(axis, points; color, marker, markersize = 12, strokecolor = :white, strokewidth = 1, label = name)
        end
        xlims!(axis, 0.5, 2.5)
        ylims!(axis, 0, 1.08 * maximum(e.scores[period][block] for v in validations for e in v.evaluations for period in 1:2))
    end
    Legend(figure[4, 1:3], contents(figure[1, 1])[1]; orientation = :horizontal, framevisible = false)
    Label(figure[0, 1:3], "Loss before and after fitting; one marker per rounding seed ($(length(validations)) seeds)"; halign = :left, fontsize = 18, tellwidth = false)
    save_figure("8_scores", figure)
end

open(joinpath(output, "scores.csv"), "w") do io
    println(io, "seed,run,period,", join(keys(first(evaluations).scores[1]), ","))
    for v in validations, e in v.evaluations, (period, scores) in zip(e.window_names, e.scores)
        println(io, join((v.setup.seed, e.label, period, values(scores)...), ","))
    end
end
