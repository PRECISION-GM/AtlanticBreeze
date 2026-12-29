# The 128×128×155 ENA case on Reactant, with the current case's physics (cand-1212-p3full2/scripts/model.jl):
# aer1 prognostic aerosol, P3, ecCKD radiation every 30 s with the continued column above the LES top,
# WENO5 momentum and scalars, no explicit closure, Δt = 1 s, a moving sun. Differences from that file, all for
# tracing: the SST host callback is a device interpolation; the solar position is Breeze's
# DiurnalSolarPosition (clock-based; ApparentSolarPosition builds a DateTime from the clock and does not trace)
# with the ENA latitude, the March 4 declination and the local solar noon; the gas-optics lookup is
# FixedBinarySearch (the default binary search is a data-dependent loop Enzyme cannot reverse).
# Everything the controls change is reachable from the simulation passed to `cost`:
#   - the forcing time series (the objects the model's forcing holds),
#   - the SST knots and the surface-temperature field (held by the bulk fluxes and radiation),
#   - the P3 multiplier leaf (held by the traced P3 wrappers in the microphysics),
# and a `CaseState` callback (simulation.callbacks[:case]) holds the handles to them plus the
# per-step model records, so no compiled code reads a global.

using Breeze, Oceananigans, Reactant, CUDA
import NumericalRadiation
using Oceananigans.Architectures: ReactantState
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Dates
using DelimitedFiles, Serialization, TOML
import SHA
using Oceananigans: prognostic_fields

include(joinpath(pkgdir(Breeze), "examples", "lasso_ena", "LassoENA.jl"))
const L = LassoENA
include(joinpath(P3FULL2_SCRIPTS, "p3_traced.jl"))     # traced P3 wrappers around one device multiplier leaf

# ATLANTIC_MICROPHYSICS selects the scheme: "p3" (the case's physics, default) or "one_moment", Breeze's warm
# non-equilibrium one-moment scheme (cloud liquid ρqᶜˡ and rain ρqʳ from CloudMicrophysics.jl), a diagnostic
# alternative with fixed (no prognostic) aerosol, no microphysics controls, and no radar terms in the loss.
const ATL_MICROPHYSICS = get(ENV, "ATLANTIC_MICROPHYSICS", "p3")
ATL_MICROPHYSICS in ("p3", "one_moment") || error("ATLANTIC_MICROPHYSICS=$(ATL_MICROPHYSICS) is not p3 or one_moment")
const ATL_P3 = ATL_MICROPHYSICS == "p3"
ATL_P3 || @eval using CloudMicrophysics

# ATLANTIC_FLOAT_TYPE sets the model's floating-point type: the grid, prognostic and diagnostic fields, tendencies,
# radiation and P3 (Float32 by default, Float64 for the earlier runs). The controls, the observation operators
# and the loss stay in Float64; their values are converted where they meet the model (forcing series, SST
# field, P3 multiplier leaf, records).
const ATL_FT = Dict("Float32" => Float32, "Float64" => Float64)[get(ENV, "ATLANTIC_FLOAT_TYPE", "Float32")]

# ATLANTIC_SCALAR_LIMITERS, a diagnostic for the gradient: "all" (default) keeps the case's bounds-preserving WENO on
# vapor, condensate masses and moments; "no_condensates" uses plain WENO for the condensate masses; "none" uses plain
# WENO for every scalar. The default is the case's physics; the others change the model.
const ATL_SCALAR_LIMITERS = get(ENV, "ATLANTIC_SCALAR_LIMITERS", "all")
ATL_SCALAR_LIMITERS in ("all", "no_condensates", "none") || error("ATLANTIC_SCALAR_LIMITERS=$(ATL_SCALAR_LIMITERS) is not all, no_condensates or none")

# ATLANTIC_WENO_EPSILON, a diagnostic for the gradient: replaces the ZWENO regularization ϵ★ (Oceananigans' absolute
# 1e-8, raised for Float32 schemes only when τ is huge) for every WENO scheme. A large ϵ★ makes the weights nearly the
# optimal linear ones wherever the smoothness indicators are small, so the tangent linear loses the weight derivatives;
# the bounds-preserving limiter still keeps vapor and condensate within bounds. Unset keeps the case's WENO.
const ATL_WENO_EPSILON = get(ENV, "ATLANTIC_WENO_EPSILON", "")
if !isempty(ATL_WENO_EPSILON)
    const atl_weno_epsilon = parse(Float64, ATL_WENO_EPSILON)
    @eval Oceananigans.Advection.zweno_regularization(::WENO{N, $ATL_FT}, τ) where N = oftype(τ, $atl_weno_epsilon)
end

# ATLANTIC_WENO_RELATIVE_EPSILON=true, a diagnostic for the gradient: the ZWENO regularization ϵ★ = 1e-8 is absolute, so
# for θ ~ 300 K and number concentrations ~ 1e8 the weights respond to differences near Float32 roundoff, and the
# tangent of the nearly uniform rows grows exponentially. This divides the differences that set the weights by
# max(1, |ψ₀|), with ψ₀ the upwind cell value, which makes ϵ★ relative for large fields: the weights become the optimal
# linear ones where relative differences are well below 1e-4. Fields of magnitude below one are unchanged.
const ATL_WENO_RELATIVE_EPSILON = get(ENV, "ATLANTIC_WENO_RELATIVE_EPSILON", "false") == "true"
if ATL_WENO_RELATIVE_EPSILON
    @eval Oceananigans.Advection @inline function weno_interpolate(i, j, k, grid, scheme::WENO{N, $ATL_FT}, bias, dir, ℓ,
                                                                   ::DefaultStencil, ψ, args...) where N
        ψₛ = upwind_stencil(i, j, k, grid, scheme, bias, dir, ℓ, ψ, args...)
        ψ₀ = weno_anchor(scheme, ψₛ)
        δ = weno_differences(scheme, ψₛ)
        σ⁻¹ = one(ψ₀) / max(one(ψ₀), abs(ψ₀))
        ω = biased_weno_weights(δ .* σ⁻¹, grid, scheme)
        return weno_reconstruction(scheme, ψ₀, δ, ω)
    end
end

# ATLANTIC_STAGE_ROUNDING, Float32 only: "nearest" (default) is Breeze's stage update, which drops tendencies below about
# one ulp per step; "stochastic" rounds each stage update up or down at random so they are kept on average.
const ATL_STAGE_ROUNDING = get(ENV, "ATLANTIC_STAGE_ROUNDING", "nearest")
ATL_STAGE_ROUNDING in ("nearest", "stochastic") || error("ATLANTIC_STAGE_ROUNDING=$(ATL_STAGE_ROUNDING) is not nearest or stochastic")
ATL_STAGE_ROUNDING == "stochastic" && ATL_FT != Float32 && error("ATLANTIC_STAGE_ROUNDING=stochastic needs ATLANTIC_FLOAT_TYPE=Float32")
# ATLANTIC_STAGE_ROUNDING_SEED (default 0) picks the random sequence of the stochastic rounding.
const ATL_STAGE_ROUNDING_SEED = parse(UInt32, get(ENV, "ATLANTIC_STAGE_ROUNDING_SEED", "0"))
include("stage_rounding.jl")

# ATLANTIC_RADIATION, a diagnostic for the gradient: "ecckd" (default) is the case's radiation; "none" removes it, so
# the model has no radiative heating and SST acts only through the bulk surface fluxes; "clear_sky" drops the cloud
# optics; "night" moves solar noon by 12 h, so the shortwave is zero and only the longwave acts. All but "ecckd"
# change the model.
const ATL_RADIATION = get(ENV, "ATLANTIC_RADIATION", "ecckd")
ATL_RADIATION in ("ecckd", "none", "clear_sky", "night") ||
    error("ATLANTIC_RADIATION=$(ATL_RADIATION) is not ecckd, none, clear_sky or night")

# ATLANTIC_RAIN_FALL_FLOOR, a diagnostic for the gradient: the one-moment rain fall speed v ∝ qʳ^(1/8) has a slope that
# grows as qʳ^(-7/8) toward rain-free air. A value (kg/kg) evaluates the fall speed at max(qʳ, floor), so it is constant,
# with zero slope, below the floor. This changes the model wherever qʳ < floor. Unset keeps the scheme's fall speed.
const ATL_RAIN_FALL_FLOOR = get(ENV, "ATLANTIC_RAIN_FALL_FLOOR", "")
if !isempty(ATL_RAIN_FALL_FLOOR)
    ATL_P3 && error("ATLANTIC_RAIN_FALL_FLOOR applies only to ATLANTIC_MICROPHYSICS=one_moment")
    const atl_rain_fall_floor = parse(Float64, ATL_RAIN_FALL_FLOOR)
    @eval @inline function CloudMicrophysics.Microphysics1M.terminal_velocity(rain::CloudMicrophysics.Parameters.Rain,
                                                                              velocity::CloudMicrophysics.Parameters.Blk1MVelTypeRain,
                                                                              ρ, q)
        qᶠ = max(q, convert(typeof(q), $atl_rain_fall_floor))
        v₀ = CloudMicrophysics.Microphysics1M.get_v0(velocity, ρ)
        λ⁻¹ = CloudMicrophysics.Microphysics1M.lambda_inverse(rain.pdf, rain.mass, qᶠ, ρ)
        return CloudMicrophysics.Microphysics1M.terminal_velocity(rain, velocity, ρ, qᶠ, v₀, λ⁻¹)
    end
end

include("rain_size_distribution.jl")

function case_scalar_advection(microphysics)
    schemes = L.scalar_advection_schemes(5, microphysics, :qᵛ; bounded_condensates = ATL_SCALAR_LIMITERS == "all")
    ATL_SCALAR_LIMITERS == "none" || return schemes
    return map(_ -> WENO(order = 5), schemes)
end

read_csv(path) = readdlm(path, ',', Float64; skipstart = 1)

# Forcing columns of forcing.csv under calibration.
const CONTROL_FIELDS = (T = 3, q = 4, w = 5, ug = 6, vg = 7)

"""
    build_case(input; nx, architecture = ReactantState())

Build the model once, outside any compiled function. Returns the model, the handles the
controls write to, and their reference values.
"""
function build_case(input; nx, state_file, state_sha256, dx = 100.0, window = 5400.0, architecture = ReactantState())
    config = TOML.parsefile(joinpath(input, "interval.toml"))
    Oceananigans.defaults.FloatType = ATL_FT
    faces = vec(readdlm(joinpath(input, "faces.csv"), ',', Float64))
    initial = read_csv(joinpath(input, "initial.csv"))
    forcing_data = read_csv(joinpath(input, "forcing.csv"))
    z = initial[:, 1]
    times = unique(forcing_data[:, 1])
    columns(c) = [forcing_data[forcing_data[:, 1] .== t, c] for t in times]

    grid = RectilinearGrid(architecture, ATL_FT; size = (nx, nx, length(z)), x = (0, nx * dx),
                           y = (0, nx * dx), z = faces, halo = (5, 5, 5),
                           topology = (Periodic, Periodic, Bounded))
    constants = Breeze.ThermodynamicConstants(ATL_FT)
    surface_pressure = initial[1, 2] * exp(9.80665 * z[1] / (287.05 * initial[1, 3] * (initial[1, 2] / 1e5)^0.2857))
    profiles = L.SoundingProfiles(z, initial[:, 3], initial[:, 4], initial[:, 5], initial[:, 6], surface_pressure, false)
    reference = L.sounding_reference_state(grid, profiles, constants)
    pressure = Array(interior(reference.pressure, 1, 1, :))
    density = Array(interior(reference.density, 1, 1, :))

    # Fixed fall law: use the stock tables without regenerating candidate increments.
    multipliers = Reactant.to_rarray(vcat(ones(ATL_FT, P3T_N), zeros(ATL_FT, 3 * P3F2_NT)))
    if ATL_P3
        aerosol = L.lasso_aerosol(; setting = :aer1, reference_density = density[1], maximum_supersaturation = 0.003)
        stock_microphysics = P3Microphysics(; cloud = L.CloudDroplets(; number_concentration = 75e6), aerosol)
        ATL_RAIN_SHAPE == 0 || (stock_microphysics = with_rain_shape(stock_microphysics, ATL_RAIN_SHAPE))
        microphysics = p3t_wrap(stock_microphysics, multipliers)
    else
        OneMoment = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt).OneMomentCloudMicrophysics
        stock_microphysics = OneMoment(ATL_FT)
        microphysics = stock_microphysics
    end

    series = map(c -> L.profile_time_series(grid, times, columns(c)), CONTROL_FIELDS)
    reference_series = map(s -> copy(parent(s)), series)
    thermo = L.large_scale_thermodynamic_forcings(series.T, series.q; microphysics, thermodynamic_constants = constants,
                                                  moisture_name = :qᵛ, moisture_basis = :mass_fraction)
    geostrophic = L.time_varying_geostrophic_forcings(series.ug, series.vg)
    subsidence = L.LargeScaleVerticalAdvection(series.w)
    sponge = L.SAMSponge(; damping_depth_fraction = 0.2)
    forcing = Dict{Symbol, Tuple}(:u => (geostrophic.u, subsidence, sponge), :v => (geostrophic.v, subsidence, sponge),
                                  :w => (sponge,), :E => (thermo.E,), :θ => (subsidence,))
    for name in L.specific_prognostic_names(microphysics)
        forcing[name] = (subsidence,)
    end
    forcing[:qᵛ] = (thermo.qᵛ, subsidence)

    sst_knots = [first(c) for c in columns(8)]
    surface_temperature = Field{Center, Center, Nothing}(grid)
    set!(surface_temperature, sst_knots[1])
    surface_density = L.sam_surface_interface_density(pressure, z, constants.gravitational_acceleration)
    boundary_conditions = L.sam_ocean_surface_flux_boundary_conditions(grid, surface_temperature; moisture_name = :qᵛ,
                                                                       microphysics, thermodynamic_constants = constants,
                                                                       surface_density)
    radiation = RadiativeTransferModel(grid, EcCKDOptics(; clouds = ATL_RADIATION == "clear_sky" ? nothing : CloudScatteringTables(),
                                                         lookup_search = NumericalRadiation.FixedBinarySearch()),
                                       constants;
                                       surface_temperature, surface_albedo = 0.07, surface_emissivity = 0.95,
                                       background_atmosphere = BackgroundAtmosphere(CO₂ = 405e-6, CH₄ = 1.85e-6, N₂O = 330e-9),
                                       solar_position = ena_solar_position(DateTime(config["epoch"])),
                                       schedule = IterationInterval(round(Int, 30 / config["dt"])),
                                       liquid_effective_radius = ConstantRadiusParticles(14e-6),
                                       ice_effective_radius = ConstantRadiusParticles(30e-6),
                                       overlying_atmosphere = OverlyingAtmosphereColumn(ATL_FT; top = 65e3, layers = 40))
    radiation = ATL_RADIATION == "none" ? nothing : radiation

    model = AtmosphereModel(grid; dynamics = AnelasticDynamics(reference), formulation = :LiquidIcePotentialTemperature,
                            microphysics, radiation, forcing = L.compact_forcing(forcing), boundary_conditions,
                            thermodynamic_constants = constants, coriolis = FPlane(f = 9.19626e-5),
                            timestepper_kwargs = ATL_STAGE_ROUNDING == "stochastic" ? (; rounding = DifferentiableStochasticRounding(ATL_STAGE_ROUNDING_SEED)) : NamedTuple(),
                            closure = nothing, momentum_advection = WENO(order = 5),
                            scalar_advection = case_scalar_advection(microphysics))

    # The restored window state below overwrites every prognostic field. The one-moment case skips the sounding
    # initialization: its moisture check calls eps(eltype(grid)), which has no method for a traced grid's
    # TracedRNumber element type (Breeze set_moisture.jl, total_moisture_validation_margin).
    if ATL_P3
        # Host columns from the Float64 sounding, with Float64 constants whatever the model's float type.
        sounding_pressure = Float64.(pressure)
        state = L.initial_state_columns(profiles, z, sounding_pressure; constants = Breeze.ThermodynamicConstants(Float64))
        state = merge(state, (; T_condensate_free = initial[:, 3] .* (sounding_pressure ./ 1e5).^0.2857))
        L.set_sounding_initial_state!(model, state; perturbation = L.InitialPerturbation(; seed = 3042016),
                                      moisture_basis = :mass_fraction, initialization = :condensate_free)
    end

    # Authorized calibration window: start from the restored post-spin-up state (window_state.jls,
    # sha256 checked by the caller) at its saved time, and run `window` seconds.
    bytes2hex(open(SHA.sha256, state_file)) == state_sha256 || error("window state $state_file: sha256 differs from $state_sha256")
    saved = deserialize(state_file)
    saved_fields = ATL_P3 ? saved.fields : one_moment_state(saved.fields)
    for (name, field) in pairs(prognostic_fields(model))
        size(saved_fields[String(name)]) == size(interior(field)) ||
            error("window state field $name has size $(size(saved_fields[String(name)])), model has $(size(interior(field)))")
    end
    for (name, field) in pairs(prognostic_fields(model))
        interior(field) .= Reactant.to_rarray(ATL_FT.(saved_fields[String(name)]))   # saved in Float64
    end
    t0 = Float64(saved.time)
    # The clock must already be at t0 when the Simulation is built: it converts stop_time to a step count
    # from the clock at construction.
    model.clock.time = typeof(model.clock.time)(t0)

    handles = (; series, multipliers, surface_temperature,
                 sst = Reactant.to_rarray(copy(sst_knots)), times = Reactant.to_rarray(times))
    references = (; series = reference_series, sst = Reactant.to_rarray(sst_knots))
    return (; model, config, z, faces, pressure, handles, references, stock_microphysics, t0, window, dx)
end

"""
    one_moment_state(fields)

The P3 window state as a one-moment state: cloud liquid is kept, liquid on ice joins rain (the loss already
counts it as rain), and the P3 number, ice, rime and aerosol fields are dropped. The dropped ice mass is
reported; the case is warm, so it should be negligible. A state saved by the one-moment case is returned as it is.
"""
function one_moment_state(fields)
    haskey(fields, "ρqʷⁱ") || return fields
    state = copy(fields)
    state["ρqʳ"] = fields["ρqʳ"] .+ fields["ρqʷⁱ"]
    ice = sum(fields["ρqⁱ"])
    condensate = sum(fields["ρqᶜˡ"]) + sum(state["ρqʳ"]) + ice
    @printf "ONE_MOMENT_STATE dropped ice mass fraction of condensate %.3g\n" ice / max(condensate, eps())
    return state
end

"""
    build_case_on_device(input; kwargs...)

Build the case as the authorized harness does on ReactantState (block_chain_setup.jl `make`): with
scalar indexing allowed during construction (one-off host setup of forcings such as the SAM sponge),
on a task with a 512 MiB stack.
"""
function build_case_on_device(input; kwargs...)
    task = Task(() -> CUDA.@allowscalar(build_case(input; kwargs...)), 512 * 1024^2)
    schedule(task)
    return fetch(task)
end

"""
    update_surface_temperature!(handles, time)

Linear interpolation of the SST knots at `time` into the surface-temperature field. Device only.
"""
# Traced SST knot reads (sst[i]) lower to dynamic slices; allow them past Reactant's trace-time scalar assert.
update_surface_temperature!(handles, time) = CUDA.@allowscalar _update_surface_temperature!(handles, time)

function _update_surface_temperature!(handles, time)
    t = handles.times
    sst = handles.sst
    T = sst[1]
    for i in 1:length(t)-1
        w = clamp((time - t[i]) / (t[i+1] - t[i]), 0, 1)
        T = ifelse(time >= t[i], sst[i] + w * (sst[i+1] - sst[i]), T)
    end
    fill!(handles.surface_temperature, T)
    fill_halo_regions!(handles.surface_temperature)
    return nothing
end

const ENA_LONGITUDE = -28.0257
const ENA_LATITUDE = 39.0916

"""
    ena_solar_position(epoch)

Breeze's clock-based `DiurnalSolarPosition` at the ENA site: declination and equation of time
for the epoch date (NOAA low-precision formulas), and local solar noon in model seconds after
`epoch`. Over the 12 h run the declination changes by about 0.2°, which this holds fixed.
"""
function ena_solar_position(epoch)
    γ = 2π / 365 * (Dates.dayofyear(epoch) - 1)
    declination = rad2deg(0.006918 - 0.399912cos(γ) + 0.070257sin(γ) - 0.006758cos(2γ) + 0.000907sin(2γ) -
                          0.002697cos(3γ) + 0.00148sin(3γ))
    equation_of_time = 229.18 * (0.000075 + 0.001868cos(γ) - 0.032077sin(γ) - 0.014615cos(2γ) - 0.040849sin(2γ))  # minutes
    noon_utc_minutes = 720 - 4ENA_LONGITUDE - equation_of_time
    epoch_utc_minutes = 60Dates.hour(epoch) + Dates.minute(epoch)
    return DiurnalSolarPosition(ATL_FT; latitude = ENA_LATITUDE, declination, day_length = 86400.0,
                                noon_offset = 60 * (noon_utc_minutes - epoch_utc_minutes) + (ATL_RADIATION == "night" ? 43200 : 0))
end
