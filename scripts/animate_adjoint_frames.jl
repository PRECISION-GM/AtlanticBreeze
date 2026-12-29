# Animate the state adjoint saved by gradient/adjoint_frames.jl beside the cloud that produced it.
#
#     julia --project=. scripts/animate_adjoint_frames.jl adjoint_frames.jls state_frames.jls movie.mp4 [seconds per frame]
#
# Columns are cloud liquid and the sensitivity of the cost J to potential temperature, vapor and vertical velocity in
# each cell at the time shown. Rows are one x-z transect and the cloud-level horizontal slice. The adjoint's size
# changes over the window, so colors are relative to each time's own scale, and the lower panel gives that scale.
using CairoMakie
using Dates
using Printf
using Serialization
using Statistics

gradient_file, state_file, movie_file = ARGS[1:3]
seconds_per_frame = length(ARGS) > 3 ? parse(Float64, ARGS[4]) : 1 / 12

adjoint_data = deserialize(gradient_file)
state_data = deserialize(state_file)
layout = adjoint_data.layout
@assert state_data.layout == layout "the adjoint and the state come from different configurations"
isapprox(adjoint_data.J, state_data.J; rtol = 1e-3) || @warn "costs differ" adjoint_data.J state_data.J
(; nx, Nz, z, density, times) = layout
Nframes = length(times)
transect_row = 1                  # index into layout.rows; the loss reads cloud base and top along it
level = 2                         # index into layout.levels; the cloud level

# One field of a frame array as a transect (x, z, time) and a horizontal slice (x, y, time).
function field_slices(data, name)
    field_length = 2 * nx * Nz + 2 * nx^2
    offset = (findfirst(==(name), layout.fields) - 1) * field_length
    transect_start = offset + (transect_row - 1) * nx * Nz
    slice_start = offset + 2 * nx * Nz + (level - 1) * nx^2
    transect = reshape(data[transect_start+1:transect_start+nx*Nz, :], nx, Nz, Nframes)
    slice = reshape(data[slice_start+1:slice_start+nx^2, :], nx, nx, Nframes)
    return Float64.(transect), Float64.(slice)
end

k_cloud = layout.levels[level]
density_profile = reshape(density, 1, Nz, 1)

# ∂J/∂(ρφ) = gradient / (Δt × stage weight), and ∂J/∂φ = ρ ∂J/∂(ρφ).
adjoint_scale = 1 / (layout.Δt * layout.stage_weight)
function sensitivity(name, unit)
    transect, slice = field_slices(adjoint_data.gradient, name)
    return (transect .* density_profile .* adjoint_scale .* unit,
            slice .* density[k_cloud] .* adjoint_scale .* unit)
end

cloud_transect, cloud_slice = field_slices(state_data.state, :ρqᶜˡ)
cloud_transect .*= 1000 ./ density_profile           # g/kg
cloud_slice .*= 1000 / density[k_cloud]
sensitivities = [("potential temperature", "per K", sensitivity(:ρθ, 1)),
                 ("water vapor", "per g/kg", sensitivity(:ρqᵛ, 1e-3)),
                 ("vertical velocity", "per m/s", sensitivity(:ρw, 1))]

# Color limit of each panel and time: the 99.5th percentile of |∂J/∂φ|, smoothed over neighboring frames.
function color_scale(values)
    limits = [quantile(vec(abs.(view(values, :, :, n))), 0.995) for n in 1:Nframes]
    smooth = [exp(mean(log.(max.(limits[max(1, n - 4):min(Nframes, n + 4)], 1e-300)))) for n in 1:Nframes]
    return smooth
end

surface = colorant"#1a1a19"
ink = colorant"#f0efec"
muted = colorant"#c3c2b7"
diverging = cgrad([colorant"#9ec5f4", colorant"#3987e5", colorant"#383835", colorant"#e66767", colorant"#f7bcbc"])
sequential = cgrad([surface, colorant"#184f95", colorant"#3987e5", colorant"#cde2fb"])
line_colors = [colorant"#3987e5", colorant"#d95926", colorant"#199e70"]

set_theme!(Theme(fontsize = 17, backgroundcolor = surface, textcolor = ink,
                 Axis = (backgroundcolor = surface, xgridvisible = false, ygridvisible = false,
                         xtickcolor = muted, ytickcolor = muted, xticklabelcolor = muted, yticklabelcolor = muted,
                         bottomspinecolor = muted, leftspinecolor = muted, topspinevisible = false,
                         rightspinevisible = false, titlefont = :regular),
                 Colorbar = (ticklabelcolor = muted, tickcolor = muted)))

x = ((1:nx) .- 0.5) .* layout.dx ./ 1000             # km
heights = z ./ 1000
minutes = (times .- times[1] .+ (times[2] - times[1])) ./ 60
clock(n) = Dates.format(DateTime(layout.epoch) + Millisecond(round(Int, 1000 * times[n])), "HH:MM:SS")
frame = Observable(1)

figure = Figure(size = (1920, 1080))
Label(figure[0, 1:4], @lift(@sprintf("Which cells the cost depends on   •   %s UTC, 4 March 2016   •   %.1f min before the window ends",
                                     clock($frame), minutes[end] - minutes[$frame])); fontsize = 26, halign = :left)

top = 2.0                                             # km
cloud_max = quantile(vec(cloud_transect), 0.9995)
panels = Any[("Cloud liquid (g/kg)", cloud_transect, cloud_slice, nothing)]
for (name, unit, (transect, slice)) in sensitivities
    push!(panels, ("∂J/∂ $name", transect, slice, (color_scale(transect), color_scale(slice))))
end

for (column, (title, transect, slice, scales)) in enumerate(panels)
    transect_axis = Axis(figure[1, column]; title, ylabel = column == 1 ? "Height (km)" : "",
                         yticklabelsvisible = column == 1, limits = (0, x[end] + x[1], 0, top))
    slice_axis = Axis(figure[2, column]; xlabel = "x (km)", ylabel = column == 1 ? "y (km)" : "",
                      yticklabelsvisible = column == 1, aspect = DataAspect(),
                      title = column == 1 ? @sprintf("at %.0f m", z[k_cloud]) : "")
    if scales === nothing
        options = (colormap = sequential, colorrange = (0, cloud_max))
        shown = (@lift(transect[:, :, $frame]), @lift(slice[:, :, $frame]))
    else
        options = (colormap = diverging, colorrange = (-1, 1))
        shown = (@lift(transect[:, :, $frame] ./ scales[1][$frame]), @lift(slice[:, :, $frame] ./ scales[2][$frame]))
    end
    plot = heatmap!(transect_axis, x, heights, shown[1]; options...)
    heatmap!(slice_axis, x, x, shown[2]; options...)
    hlines!(transect_axis, z[k_cloud] / 1000; color = (ink, 0.35), linewidth = 1, linestyle = :dash)
    Colorbar(figure[3, column], plot; vertical = false, flipaxis = false, height = 12,
             ticks = scales === nothing ? Makie.automatic : ([-0.95, 0, 0.95], ["−1", "0", "1"]),
             label = scales === nothing ? "g/kg" : "relative to this time's scale; red raises J")
end

scale_axis = Axis(figure[4, 1:4]; yscale = log10, xlabel = "Minutes into the window",
                  ylabel = "Color scale of ∂J/∂φ\n(one cell, transect)", limits = (0, minutes[end], nothing, nothing))
for (i, (name, unit, (transect, _))) in enumerate(sensitivities)
    lines!(scale_axis, minutes, color_scale(transect); color = line_colors[i], linewidth = 2, label = "$name, $unit")
end
vlines!(scale_axis, @lift(minutes[$frame]); color = ink, linewidth = 1)
Legend(figure[5, 1:4], scale_axis; tellwidth = false, tellheight = true, halign = :center,
       orientation = :horizontal, framevisible = false, padding = 0)
Label(figure[6, 1:4], @sprintf("Breeze LES, %d × %d × %d cells, Δx = %.0f m, Float32, P3 microphysics with prognostic aerosol, stochastic stage rounding seed 1. J = %.3f. Transect at y = %.1f km.",
                               nx, nx, Nz, layout.dx, adjoint_data.J, (layout.rows[transect_row] - 0.5) * layout.dx / 1000);
      fontsize = 15, color = muted, halign = :left)
rowsize!(figure.layout, 1, Relative(0.27))
rowsize!(figure.layout, 4, Relative(0.17))

mkpath(dirname(abspath(movie_file)))
framerate = round(Int, 1 / seconds_per_frame)
record(figure, movie_file, 1:Nframes; framerate, compression = 16) do n
    frame[] = n
end
for n in (1, Nframes ÷ 2, Nframes - 2)
    frame[] = n
    save(replace(movie_file, ".mp4" => "-frame$n.png"), figure)
end
