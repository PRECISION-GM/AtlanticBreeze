# The seven-block trajectory objective on the device.
#
# Water (total and drizzle liquid path), cloud geometry (base, top), cloud presence and PWV are
# the frozen full12h-v2.1 loss (loss_v2.jl) with its x–z transect geometry. Radar mean Doppler
# velocity, spectrum width and reflectivity use the approved operator of the expanded objective
# (codex-expanded-model-20261211 trajectory_objective.jl + radar bridge): 16 fixed columns, six
# 10 s samples at −30…+20 s around each record time, U1 unresolved broadening from the centre
# state plus per-sample shear, 30 m range gates, Mie 35 GHz table, W_dwell; Z averaged linearly
# over the columns then converted to dBZ, V and W averaged over the columns. Targets, windows and masks
# come only from observations and are frozen on the host before compiling.

using Statistics: mean
using Serialization
include(joinpath(OBSOP, "v2.1", "freeze_v21.jl"))      # freeze_targets, SpecV21; includes loss_v2.jl
include(joinpath(RADAR_V3, "radar_local_spline.jl"))       # module RadarOperator (approved v3 operator)
include("radar_batched.jl")      # %2 radar-batched-v5: the v3 kernel and record plumbing as array operations (same equations)
using .RadarOperator: radar_parameters, column_power_moments, sample_gates, gate_weights
include(joinpath(OBSOP, "obs_operators.jl"))           # read_observations

# The frozen v2.1 targets are observation constants. TargetsV2 declares `info::NamedTuple` (an abstract
# type), which Reactant's type tracer cannot handle, so the struct is passed through tracing unchanged
# and its arrays enter the compiled program as constants.
Base.@nospecializeinfer Reactant.traced_type_inner(@nospecialize(T::Type{TargetsV2}), seen, @nospecialize(mode::Reactant.TraceMode),
                                                   @nospecialize(track_numbers::Type), @nospecialize(ndevices),
                                                   @nospecialize(runtime)) = T
Reactant.make_tracer(seen, @nospecialize(prev::TargetsV2), @nospecialize(path), mode; kwargs...) = prev

const PWV_ABOVE_TOP_CM = 0.0112                         # initial sounding above 8 km (v2 provenance)
const CLOUD_THRESHOLD = 1e-5                            # kg/kg, v2.1 geometry
const CLOUD_WIDTH = 1e-6                                # kg/kg, v2.1 smooth operator
const RADAR_SCALES = (V = 0.3, W = 0.2, Z_dB = 5.0)     # provisional; no supplied radar errors
const RADAR_OFFSETS = (-30, -20, -10, 0, 10, 20)      # s, around each record time
const RADAR_CENTRE = 4                                  # the offset-0 sample
const RADAR_GATE = 30.0                                 # m
const RADAR_DWELL = 2.0                                 # s
const RADAR_BEAMWIDTH = deg2rad(0.3)
const RADAR_WAVELENGTH = 8.6e-3                         # m

# ATLANTIC_RADAR_MAXIMUM_HEIGHT (m) masks the radar observations of all range gates centred above it, for isolated echoes
# where the model has no condensate: there V, W and dBZ respond to traces of cloud water near the operator's −70 dBZ
# floor. This changes the loss wherever an observation is dropped. Unset keeps every valid observation.
const ATL_RADAR_MAXIMUM_HEIGHT = parse(Float64, get(ENV, "ATLANTIC_RADAR_MAXIMUM_HEIGHT", "Inf"))

# ATLANTIC_OBJECTIVE_PROTOCOL sets which 30 min averages of the water, geometry and PWV observations are used: "strict"
# (default) needs 95 % of the minutes and no gap over 2 min, "pilot60" needs 60 % of the minutes. This changes the loss.
const OBJECTIVE_PROTOCOL = Symbol(get(ENV, "ATLANTIC_OBJECTIVE_PROTOCOL", "strict"))
OBJECTIVE_PROTOCOL in (:strict, :pilot60) || error("ATLANTIC_OBJECTIVE_PROTOCOL=$OBJECTIVE_PROTOCOL is not strict or pilot60")

"""
    CaseState

Callback, run every step by `run!`. Holds the handles the controls write to, the constant
operators the records need, and the per-step model records the loss reads.
"""
struct CaseState{H, C, R}
    handles :: H
    constants :: C
    records :: R
end

"""
    freeze_objective(case; Δt, spec = SpecV21())

Host, before compiling. Model record k is the state at t = 60k s, paired with the observation
minute start + k (v2.1 convention: the first record is one minute after the start).
"""
function freeze_objective(case; Δt, spec = SpecV21())
    duration = case.window
    steps_per_record = round(Int, 60 / Δt)
    steps_per_record * Δt ≈ 60 || error("Δt must divide one minute")
    all(o -> isinteger(o / Δt), RADAR_OFFSETS) || error("radar sample offsets must be whole steps")
    n_records = round(Int, duration / 60)
    n_records * 60 ≈ duration || error("duration must be whole minutes")
    epoch = DateTime(case.config["epoch"])
    start_h = Dates.hour(epoch) + Dates.minute(epoch) / 60 + case.t0 / 3600
    targets, _ = freeze_targets(read_observations(OBS_FILE), start_h + 1 / 60, n_records, spec)

    radar = deserialize(RADAR_TARGETS)
    rows = round(Int, start_h * 60) + 1 .+ (1:n_records)
    gates = findall(z -> case.faces[1] + RADAR_GATE / 2 <= z <= case.faces[end] - RADAR_GATE / 2, radar.z_m)
    all(abs.(radar.hour_utc[rows] .- (start_h .+ (1:n_records) ./ 60)) .< 1e-4) || error("radar minutes do not match the records")
    after_spinup = permutedims(radar.hour_utc[rows] .>= spec.spinup_end_h)
    observed(name) = permutedims(getproperty(radar, name)[rows, gates])             # gates × records
    observations = (V = observed(:Vint_ms), W = observed(:Wint_ms), Z_dB = observed(:Z_dBZ))
    masks = map(o -> isfinite.(o) .& after_spinup, observations)
    masks = merge(masks, (; W = masks.W .& (observations.W .>= 0)))
    below_maximum = radar.z_m[gates] .<= ATL_RADAR_MAXIMUM_HEIGHT
    dropped = map(m -> count(m .& .!below_maximum), masks)
    masks = map(m -> m .& below_maximum, masks)
    println("RADAR_MAXIMUM_HEIGHT ", ATL_RADAR_MAXIMUM_HEIGHT, " m dropped ", dropped, " kept ", map(count, masks))
    values = map(o -> ifelse.(isfinite.(o), o, 0.0), observations)
    table = deserialize(RADAR_TABLE)                                          # approved 512-knot Mie spline
    scattering = merge(table, (; c = collect(table.c)))

    Nz = length(case.z)
    Ng = length(gates)
    device = Reactant.to_rarray
    constants = (; steps_per_record, dz = device(diff(case.faces)), zf = device(case.faces),
                   gate_weights = device(gate_weights(case.faces, radar.z_m[gates], RADAR_GATE)),
                   columns = radar_columns(size(case.model.grid, 1)), z = device(case.z), dx = case.dx,
                   offsets = round.(Int, RADAR_OFFSETS ./ Δt),
                   scattering, doppler_sign = radar.sign_config.sign_multiplier_to_downward_positive == -1 ? 1.0 : -1.0)
    records = map(device, (L = zeros(n_records), D = zeros(n_records), PWV = zeros(n_records),
                           base = zeros(n_records), top = zeros(n_records), clear = zeros(n_records),
                           samples = zeros(8, 16, Nz, length(RADAR_OFFSETS)),
                           broadening = zeros(Nz),
                           V = zeros(Ng, n_records), W = zeros(Ng, n_records), Z = ones(Ng, n_records)))
    radar_targets = (; values = map(device, values), masks = map(device, masks))
    return (; constants, records, targets, radar_targets)
end

column_path(ρq, dz) = mean(sum(ρq .* reshape(dz, 1, 1, :); dims = 3))
centred(w) = (view(w, :, :, 1:size(w, 3)-1) .+ view(w, :, :, 2:size(w, 3))) ./ 2

"""
    transect_geometry(q, zf)

v2.1 geometry of one x–z transect of cloud liquid `q` (nx × nz): cloud base, top and the
probability that no column is cloudy, with the smooth cloud indicator, as array operations.
"""
function transect_geometry(q, zf)
    c0 = 1 / (1 + exp(CLOUD_THRESHOLD / CLOUD_WIDTH))
    s = (1 ./ (1 .+ exp.(-(q .- CLOUD_THRESHOLD) ./ CLOUD_WIDTH)) .- c0) ./ (1 - c0)
    s = clamp.(s, 0, 1 - 1e-12)
    log_clear = log1p.(-s)
    clear_below = exp.(cumsum(log_clear; dims = 2) .- log_clear)
    clear_above = exp.(reverse(cumsum(reverse(log_clear; dims = 2); dims = 2); dims = 2) .- log_clear)
    presence = 1 .- exp.(sum(log_clear; dims = 2))
    base_sum = sum(s .* clear_below .* reshape(zf[1:end-1], 1, :))
    top_sum = sum(s .* clear_above .* reshape(zf[2:end], 1, :))
    δ = 1e-3
    z_top = zf[end]
    base = (base_sum + δ * z_top) / (sum(presence) + δ)
    top = (top_sum + δ * z_top) / (sum(presence) + δ)
    clear = exp(sum(log1p.(-clamp.(presence, 0, 1 - 1e-12))))
    return base, top, clear
end

"""
    (state::CaseState)(simulation)

Every step: update SST; at each record time (t = 60k s) store water paths, PWV and transect
geometry; at each radar sample time (60k − 30 … 60k + 20 s) store the 16 columns' operator inputs,
at the centre sample the U1 broadening, and at the last sample close record k. Iteration 0
(initialization) records nothing.
"""
function (state::CaseState)(simulation)
    # Traced element reads/writes below (r.L[k], m[i]) lower to device dynamic slices; Reactant's scalar-indexing
    # assertion fires at trace time, so it is allowed here (runtime-repro/table-ad-v2, job 30065).
    CUDA.@allowscalar record_step!(state, simulation)
    return nothing
end

# Rain mass density for the water paths. P3's liquid on ice counts as rain. A function, not a conditional in the
# record's @trace block, so the choice is made at trace time.
rain_density(water) = ATL_P3 ? interior(water.ρqʳ) .+ interior(water.ρqʷⁱ) : interior(water.ρqʳ)

function record_step!(state::CaseState, simulation)
    model = simulation.model
    update_surface_temperature!(state.handles, model.clock.time)
    c = state.constants
    r = state.records
    n = c.steps_per_record
    iteration = model.clock.iteration
    k = div(max(iteration, 1) - 1, n) + 1
    within = iteration - (k - 1) * n
    water = model.microphysical_fields

    @trace track_numbers = false if (iteration > 0) & (within == n) & (k <= length(r.L))
        cloud = interior(water.ρqᶜˡ)
        rain = rain_density(water)
        r.L[k] = 1000 * (column_path(cloud, c.dz) + column_path(rain, c.dz))
        r.D[k] = 1000 * column_path(rain, c.dz)
        r.PWV[k] = column_path(interior(model.moisture_density), c.dz) / 10 + PWV_ABOVE_TOP_CM
        base, top, clear = transect_geometry(view(interior(water.qᶜˡ), :, 1, :), c.zf)
        r.base[k] = base
        r.top[k] = top
        r.clear[k] = clear
    end

    # Radar: record k is at t = 60k s; its samples are at 60k + offset; the last (+20 s) closes it.
    # The radar operator needs P3's rain size distribution; the one-moment case has no radar records.
    ATL_P3 || return nothing
    for (n, offset) in enumerate(c.offsets)
        kr = div(iteration - offset, c.steps_per_record)
        @trace track_numbers = false if (iteration - offset > 0) & (mod(iteration - offset, c.steps_per_record) == 0) & (kr <= length(r.L))
            store_radar_sample_batched!(r, n, model, c)
            @trace track_numbers = false if n == RADAR_CENTRE
                r.broadening .= u1_broadening(model, c)
            end
            @trace track_numbers = false if n == length(c.offsets)
                close_radar_record_batched!(r, kr, state.handles.multipliers, c)
            end
        end
    end
    return nothing
end

radar_columns(nx) = [(i, j) for i in round.(Int, range(nx / 8, step = nx / 4, length = 4)),
                               j in round.(Int, range(nx / 8, step = nx / 4, length = 4))]

"""
    store_radar_sample!(records, n, model, constants)

Store the operator inputs of the 16 radar columns for sample `n`: density, temperature, cloud and
rain water content and number, centred w, and the sample's shear variance over a range gate.
"""
function store_radar_sample!(r, n, model, c)
    water = model.microphysical_fields
    w = centred(interior(model.velocities.w))
    ρ = interior(model.dynamics.reference_state.density)
    fields = (ρ, interior(model.temperature), interior(water.ρqᶜˡ), interior(water.ρnᶜˡ),
              interior(water.ρqʳ), interior(water.ρnʳ), w)
    K = size(w, 3)
    up = vcat(2:K, K)
    down = vcat(1, 1:K-1)
    h = reshape(c.z[up] .- c.z[down], 1, 1, K)
    shear = ((w[:, :, up] .- w[:, :, down]) ./ h .* RADAR_GATE) .^ 2 ./ 12
    for (m, (i, j)) in enumerate(c.columns)
        for (f, field) in enumerate(fields)
            r.samples[f, m, :, n] .= vec(view(field, min(i, size(field, 1)), min(j, size(field, 2)), :))
        end
        r.samples[8, m, :, n] .= vec(view(shear, i, j, :))
    end
    return nothing
end

"""
    u1_broadening(model, constants)

U1 unresolved-broadening profile (turbulence and beam) from the domain state: the w structure
function at separations of 2, 4 and 8 cells (largest value), the mean horizontal wind, dwell time,
beamwidth and wavelength, as in the radar bridge's `broadening_profiles`.
"""
function u1_broadening(model, c)
    w = centred(interior(model.velocities.w))
    u = vec(mean(interior(model.velocities.u); dims = (1, 2)))
    v = vec(mean(interior(model.velocities.v); dims = (1, 2)))
    U = sqrt.(u .^ 2 .+ v .^ 2)
    C = 8 / 3
    structure(r) = vec(mean((w .- circshift(w, (r, 0, 0))) .^ 2 .+ (w .- circshift(w, (0, r, 0))) .^ 2; dims = (1, 2))) ./
                   (2 * C * (r * c.dx)^(2 / 3))
    S = max.(structure(2), structure(4), structure(8))
    lengthscale = U .* RADAR_DWELL .+ 2 .* c.z .* sin(RADAR_BEAMWIDTH / 2)
    a = 0.5
    return 1.5a / (2π)^(2 / 3) .* S .* (lengthscale .^ (2 / 3) .- (RADAR_WAVELENGTH / 2)^(2 / 3)) .+
           U .^ 2 .* RADAR_BEAMWIDTH^2 ./ (16 * log(2.0))
end

"""
    close_radar_record!(records, k, multipliers, constants)

Radar predictions of record `k` from its six stored samples: per column, power moments and gate
sampling with the record's U1 broadening plus each sample's shear; then the column average
(Z linear, V and W directly).
"""
pick_column(j, k, new, old) = ifelse(j == k, new, old)

function close_radar_record!(r, k, m, c)
    law = p3f2_law(m[P3F2_LAW_IDX])           # the model's candidate fall law (declared extension)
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
    Z = zero(r.Z[:, k])
    V = zero(Z)
    W = zero(Z)
    for column in 1:ncolumns
        input(f) = r.samples[f, column, :, :]
        σ² = input(8) .+ r.broadening
        S0, S1, S2 = column_power_moments(input(1), input(2), input(3), input(4), input(5), input(6), input(7), σ², p)
        g = sample_gates(S0, S1, S2, c.gate_weights, weights, p)
        Z = Z .+ g.Z ./ ncolumns
        V = V .+ g.V ./ ncolumns
        W = W .+ g.W_dwell ./ ncolumns
    end
    # Column k is traced: a view with a traced index has no method, so write by a device-side column mask
    # (the column range is a trace-time constant; no transfer).
    # The condition is formed inside the scalar function, so no traced Bool array becomes an argument of the
    # batched select (Enzyme-MLIR has no reverse rule for that argument; %2's 30250).
    columns = reshape(1:size(r.Z, 2), 1, :)
    r.Z .= pick_column.(columns, k, Z, r.Z)
    r.V .= pick_column.(columns, k, V, r.V)
    r.W .= pick_column.(columns, k, W, r.W)
    return nothing
end

"""
    trajectory_loss(records, targets, radar_targets)

Total loss and its seven blocks.
"""
function trajectory_loss(records, targets, radar_targets)
    series = (; L = records.L, D = records.D, PWV = records.PWV, base = records.base, top = records.top, clear = records.clear)
    J4, blocks = loss_v2(series, targets; config = LossConfigV2(validate = false))
    ATL_P3 || return J4, blocks
    v = radar_targets.values
    m = radar_targets.masks
    block(x, y, mask, scale) = sum(ifelse.(mask, ((x .- y) ./ scale) .^ 2, 0)) / max(sum(ifelse.(mask, 1.0, 0.0)), 1)   # a traced Bool mask cannot be summed by Base's Bool reduction
    J_V = block(records.V, v.V, m.V, RADAR_SCALES.V)
    J_W = block(records.W, v.W, m.W, RADAR_SCALES.W)
    J_Z = block(10 .* log10.(records.Z), v.Z_dB, m.Z_dB, RADAR_SCALES.Z_dB)
    return J4 + (J_V + J_W + J_Z) / 3, (; blocks..., radar_V = J_V, radar_W = J_W, radar_Z = J_Z)
end
