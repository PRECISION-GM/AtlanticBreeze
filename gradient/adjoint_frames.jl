# ATLANTIC_ADJOINT_FRAMES: the adjoint of the cost with respect to the model state every FRAME_INTERVAL seconds, on two
# x-z transects and two horizontal levels, from one gradient call.
#
# A perturbation p, zero in the run itself, is added to the tendencies after the step that ends at each frame time. The
# next step's first stage applies them, and the first of SSP RK3's three tendencies enters the step with weight 1/6, so
# ∂J/∂p = Δt/6 × ∂J/∂(state at the frame time), up to O(Δt) corrections. p is a control like the forcing increments:
# nothing is saved or replayed while stepping, and Reactant manages the checkpoints.
#
# "gradient" saves the adjoint frames; "state" runs the cost once and saves the same slices of the state; "check" also
# compares the gradient saved in ATLANTIC_ADJOINT_FRAMES_FILE with central differences.
using Serialization

const FRAME_INTERVAL = parse(Float64, get(ENV, "ATLANTIC_ADJOINT_FRAME_INTERVAL", "30"))      # s
const FRAME_FIELDS = (:ρθ, :ρqᵛ, :ρqᶜˡ, :ρw)

# Callback, run every step. One column of `perturbation` and `state` is one frame: for each field, the transects, then
# the levels. `state` is nothing in the gradient, where recording it would add to every checkpoint.
struct AdjointFrames{P, S}
    perturbation :: P
    state :: S
    rows :: NTuple{2, Int}           # y indices of the transects
    levels :: NTuple{2, Int}         # z indices of the horizontal slices
    steps :: Int                     # time steps per frame
end

frame_length(nx, Nz) = length(FRAME_FIELDS) * (2 * nx * Nz + 2 * nx * nx)

# The slices of `fields` in the order of a frame column. ρw is taken at the bottom face of each cell.
function frame_slices(frames, fields, Nz)
    slices = []
    for name in FRAME_FIELDS
        data = interior(fields[name])
        foreach(j -> push!(slices, view(data, :, j, 1:Nz)), frames.rows)
        foreach(k -> push!(slices, view(data, :, :, k)), frames.levels)
    end
    return slices
end

function (frames::AdjointFrames)(simulation)
    CUDA.@allowscalar apply_frame!(frames, simulation.model)      # traced column index, as in CaseState
    return nothing
end

function apply_frame!(frames, model)
    Nz = size(model.grid, 3)
    Nframes = size(frames.perturbation, 2)
    iteration = model.clock.iteration
    m = div(iteration, frames.steps)
    active = (mod(iteration, frames.steps) == 0) & (m >= 1) & (m <= Nframes)
    column = frames.perturbation[:, clamp(m, 1, Nframes)] .* ifelse(active, one(ATL_FT), zero(ATL_FT))
    offset = 0
    for slice in frame_slices(frames, model.timestepper.Gⁿ, Nz)
        slice .+= reshape(view(column, offset+1:offset+length(slice)), size(slice))
        offset += length(slice)
    end
    frames.state === nothing || record_frame!(frames, model, m, active, Nz)
    return nothing
end

# Selects with ifelse rather than a traced branch: GPUCompiler fails on this loop inside `@trace if`.
function record_frame!(frames, model, m, active, Nz)
    n = clamp(m, 1, size(frames.state, 2))
    column = frames.state[:, n]
    offset = 0
    for slice in frame_slices(frames, prognostic_fields(model), Nz)
        entries = offset+1:offset+length(slice)
        column[entries] = ifelse.(active, vec(copy(slice)), column[entries])
        offset += length(slice)
    end
    frames.state[:, n] = column
    return nothing
end

function frame_cost(p, x, s, θ, simulation, initial, frozen)
    simulation.callbacks[:adjoint_frames].func.perturbation .= p
    return cost(x, s, θ, simulation, initial, frozen)
end

function frame_cost_and_gradient(p, dp, x, dx, s, ds, θ, dθ, simulation, dsimulation, initial, frozen)
    for shadow in (dp, dx, ds, dθ)
        shadow .= 0
    end
    _, J = Enzyme.autodiff(Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal),
                           frame_cost, Enzyme.Active,
                           Enzyme.Duplicated(p, dp),
                           Enzyme.Duplicated(x, dx),
                           Enzyme.Duplicated(s, ds),
                           Enzyme.Duplicated(θ, dθ),
                           Enzyme.Duplicated(simulation, dsimulation),
                           Enzyme.Const(initial),
                           Enzyme.Const(frozen))
    return J, dp, dx, ds, dθ
end

function adjoint_frames(mode, x, s, θ, simulation, initial, frozen, case, measurements, directory)
    mode in ("gradient", "state", "check") || error("ATLANTIC_ADJOINT_FRAMES=$mode is not gradient, state or check")
    model = simulation.model
    nx, _, Nz = size(model.grid)
    steps = round(Int, FRAME_INTERVAL / frozen.Δt)
    Nframes = floor(Int, case.window / FRAME_INTERVAL)
    # The loss reads cloud base and top from the row y = 1, and the radar columns from rows including nx/8.
    rows = (1, round(Int, nx / 8))
    cloud = vec(sum(Float64.(Array(interior(model.microphysical_fields.ρqᶜˡ))); dims = (1, 2)))
    levels = (argmin(abs.(case.z .- 300)), argmax(cloud))
    device_zeros() = Reactant.to_rarray(zeros(ATL_FT, frame_length(nx, Nz), Nframes))
    callback(state) = Callback(AdjointFrames(device_zeros(), state, rows, levels, steps), IterationInterval(1))
    layout = (; fields = FRAME_FIELDS, nx, Nz, rows, levels, z = case.z, faces = case.faces, dx = case.dx, Δt = frozen.Δt,
                density = Float64.(Array(interior(model.dynamics.reference_state.density, 1, 1, :))),
                times = case.t0 .+ FRAME_INTERVAL .* (1:Nframes), epoch = case.config["epoch"], stage_weight = 1 / 6)
    println("ADJOINT_FRAMES $mode: $Nframes frames, rows $rows, levels at ", case.z[collect(levels)], " m")
    p = device_zeros()

    if mode == "gradient"
        simulation.callbacks[:adjoint_frames] = callback(nothing)
        arguments() = (p, Enzyme.make_zero(p), gradient_arguments(x, s, θ, simulation)...)
        stage("compile_frame_gradient")
        measurements["frame_gradient_compile_s"] = @elapsed compiled_gradient =
            @compile compile_options = ATL_COMPILE_OPTIONS frame_cost_and_gradient(arguments()..., initial, frozen)
        # Free the arguments used only for compilation: the gradient needs almost all of the device memory.
        GC.gc()
        measurements["device_bytes_before_gradient"] = Reactant.XLA.allocatorstats().bytes_in_use
        save_measurements()
        stage("frame_gradient")
        measurements["frame_gradient_s"] = @elapsed (J, dp, gx, gs, gθ) = compiled_gradient(arguments()..., initial, frozen)
        gradient = Array(dp)
        serialize(joinpath(directory, "adjoint_frames.jls"),
                  (; layout, J = Float64(J), gradient, forcing = Array(gx), sst = Array(gs), p3 = Array(gθ)))
        measurements["J_gradient"] = Float64(J)
        measurements["frame_gradient_nonfinite"] = count(!isfinite, gradient)
        measurements["gradient_norms"] = [sqrt(sum(abs2, Array(g))) for g in (gx, gs, gθ)]
        measurements["peak_device_bytes"] = Reactant.XLA.allocatorstats().peak_bytes_in_use
        save_measurements()
        return nothing
    end

    simulation.callbacks[:adjoint_frames] = callback(device_zeros())
    stage("compile_frame_cost")
    measurements["frame_cost_compile_s"] = @elapsed compiled_cost =
        @compile compile_options = ATL_COMPILE_OPTIONS frame_cost(p, x, s, θ, simulation, initial, frozen)
    stage("frame_state")
    measurements["frame_cost_s"] = @elapsed J = Float64(compiled_cost(p, x, s, θ, simulation, initial, frozen))
    measurements["J"] = J
    state = Array(simulation.callbacks[:adjoint_frames].func.state)
    serialize(joinpath(directory, "state_frames.jls"), (; layout, J, state))
    save_measurements()
    mode == "state" && return nothing

    saved = deserialize(ENV["ATLANTIC_ADJOINT_FRAMES_FILE"])
    saved.layout == layout || error("the saved gradient comes from a different configuration")
    gradient = saved.gradient
    println("saved gradient: J = ", saved.J, ", this run: J = ", J)
    # One field at a time, along its own gradient, over all frames together and over the first third alone.
    stage("frame_checks")
    n = frame_length(nx, Nz) ÷ length(FRAME_FIELDS)
    for (f, name) in enumerate(FRAME_FIELDS), (label, columns) in (("all", 1:Nframes), ("first third", 1:Nframes ÷ 3))
        direction = zeros(size(gradient))
        direction[(f - 1) * n + 1:f * n, columns] .= gradient[(f - 1) * n + 1:f * n, columns]
        AD = sqrt(sum(abs2, direction))
        (isfinite(AD) && AD > 0) || continue
        for ΔJ in (0.1, 0.03)
            ε = ΔJ / AD
            perturbed(sign) = Float64(compiled_cost(Reactant.to_rarray(ATL_FT.(sign * ε / AD .* direction)), x, s, θ,
                                                    simulation, initial, frozen))
            FD = (perturbed(1) - perturbed(-1)) / 2ε
            @printf "FD_FRAMES %-5s %-11s ΔJ=%.2g AD=%.6g FD=%.6g FD/AD=%.4f\n" name label ΔJ AD FD FD / AD
            flush(stdout)
        end
    end
    return nothing
end
