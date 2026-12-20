# Adapted for the March ENA interval from the LASSO example. See NOTICE and LICENSE.
using Adapt: Adapt, adapt
using Oceananigans: Field, Average, compute!, set!
using Oceananigans.Grids: Center, Face, XDirection, YDirection, znodes, znode
using Oceananigans.Architectures: architecture, on_architecture
using Oceananigans.Operators: Δzᶜᶜᶠ, Δzᶜᶜᶜ
using Oceananigans.Units: Time
using Oceananigans.Utils: prettysummary
using Breeze.AtmosphereModels: AtmosphereModels, grid_moisture_fractions
using Breeze.Thermodynamics: mixture_heat_capacity, dry_air_mass_fraction

function profile_time_series(grid, times, columns; location = Center)
    FT = eltype(grid)
    fts = FieldTimeSeries{Nothing, Nothing, location}(grid, FT.(times))
    Nz = size(grid, 3)
    for n in eachindex(times)
        column = columns[n]
        length(column) == Nz || throw(ArgumentError("column $n has $(length(column)) levels, grid has $Nz"))
        set!(fts[n], reshape(FT.(column), 1, 1, Nz))
    end
    return fts
end

# Read a horizontally uniform profile time series at level k and time t.
@inline profile_value(fts, k, t) = @inbounds fts[1, 1, k, Time(t)]

# Look a model field up by name at kernel time; `name` is a `Val` so the lookup is static.
@inline field_by_name(fields, ::Val{name}) where name = getproperty(fields, name)

#####
##### Time-varying geostrophic forcing
#####

"""
    TimeVaryingGeostrophicForcing

Specific momentum tendency from the large-scale pressure gradient expressed through the
geostrophic wind: `-f vᵍ(z, t)` for `u` and `+f uᵍ(z, t)` for `v`. Unlike Breeze's
`GeostrophicForcing`, the profile is a `FieldTimeSeries` read at the current time.
Construct the pair with [`time_varying_geostrophic_forcings`](@ref).
"""
struct TimeVaryingGeostrophicForcing{D, V, F}
    direction :: D
    geostrophic_velocity :: V  # FieldTimeSeries of the *other* component
    coriolis_parameter :: F
end

Adapt.adapt_structure(to, f::TimeVaryingGeostrophicForcing) =
    TimeVaryingGeostrophicForcing(f.direction, adapt(to, f.geostrophic_velocity), adapt(to, f.coriolis_parameter))

Base.summary(f::TimeVaryingGeostrophicForcing) =
    string("TimeVaryingGeostrophicForcing{", nameof(typeof(f.direction)), "}",
           isnothing(f.coriolis_parameter) ? "" : "(f=$(prettysummary(f.coriolis_parameter)))")
Base.show(io::IO, f::TimeVaryingGeostrophicForcing) = print(io, summary(f))

"""
    time_varying_geostrophic_forcings(uᵍ, vᵍ)

Return `(; u, v)` geostrophic forcings from the profile time series `uᵍ(z, t)`, `vᵍ(z, t)`.
The Coriolis parameter is taken from the model's `coriolis` at materialization.
"""
function time_varying_geostrophic_forcings(uᵍ, vᵍ)
    Fu = TimeVaryingGeostrophicForcing(XDirection(), vᵍ, nothing)
    Fv = TimeVaryingGeostrophicForcing(YDirection(), uᵍ, nothing)
    return (; u = Fu, v = Fv)
end

@inline function (f::TimeVaryingGeostrophicForcing{<:XDirection})(i, j, k, grid, clock, fields)
    vᵍ = profile_value(f.geostrophic_velocity, k, clock.time)
    return - f.coriolis_parameter * vᵍ
end

@inline function (f::TimeVaryingGeostrophicForcing{<:YDirection})(i, j, k, grid, clock, fields)
    uᵍ = profile_value(f.geostrophic_velocity, k, clock.time)
    return + f.coriolis_parameter * uᵍ
end

function AtmosphereModels.materialize_atmosphere_model_forcing(f::TimeVaryingGeostrophicForcing,
                                                               field, name, model_field_names, context::NamedTuple)
    FT = eltype(field.grid)
    fᶜ = convert(FT, context.coriolis.f)
    return TimeVaryingGeostrophicForcing(f.direction, f.geostrophic_velocity, fᶜ)
end

#####
##### Full-field large-scale vertical advection (SAM subsidence.f90)
#####

"""
    LargeScaleVerticalAdvection(wls)

Specific tendency `-wls(z, t) ∂z ϕ` applied to the *instantaneous three-dimensional* field
`ϕ`, with the first-order upwind vertical derivative of `subsidence.f90`:

    wls ≥ 0 :  ∂zϕ ≈ (ϕₖ - ϕₖ₋₁) / (zₖ - zₖ₋₁)
    wls < 0 :  ∂zϕ ≈ (ϕₖ₊₁ - ϕₖ) / (zₖ₊₁ - zₖ)

and no tendency in the bottom and top cells (SAM loops `k = 2, nzm-1`). `wls` is a
profile time series on cell centers. Supply the same object under every specific key it
should act on (`u`, `v`, `s`, `qᵛ`, and the microphysical species); the field is looked up
by name at kernel time. This differs from Breeze's `SubsidenceForcing`, which advects the
horizontal-mean profile.
"""
struct LargeScaleVerticalAdvection{N, W}
    name :: N
    velocity :: W
end

LargeScaleVerticalAdvection(wls) = LargeScaleVerticalAdvection(nothing, wls)

Adapt.adapt_structure(to, f::LargeScaleVerticalAdvection) =
    LargeScaleVerticalAdvection(f.name, adapt(to, f.velocity))

Base.summary(f::LargeScaleVerticalAdvection) =
    string("LargeScaleVerticalAdvection", isnothing(f.name) ? "" : "($(f.name))")
Base.show(io::IO, f::LargeScaleVerticalAdvection) = print(io, summary(f))

@inline function (f::LargeScaleVerticalAdvection)(i, j, k, grid, clock, fields)
    ϕ = field_by_name(fields, f.name)
    w = profile_value(f.velocity, k, clock.time)
    Nz = size(grid, 3)
    k⁻ = max(k - 1, 1)
    k⁺ = min(k + 1, Nz)
    @inbounds begin
        ϕᵏ = ϕ[i, j, k]
        ϕ⁻ = ϕ[i, j, k⁻]
        ϕ⁺ = ϕ[i, j, k⁺]
    end
    ∂zϕ⁻ = (ϕᵏ - ϕ⁻) / Δzᶜᶜᶠ(i, j, k, grid)      # between centers k-1 and k
    ∂zϕ⁺ = (ϕ⁺ - ϕᵏ) / Δzᶜᶜᶠ(i, j, k + 1, grid)  # between centers k and k+1
    ∂zϕ = ifelse(w ≥ 0, ∂zϕ⁻, ∂zϕ⁺)
    interior = (k > 1) & (k < Nz)
    return ifelse(interior, - w * ∂zϕ, zero(w))
end

function AtmosphereModels.materialize_atmosphere_model_forcing(f::LargeScaleVerticalAdvection,
                                                               field, name, model_field_names, context::NamedTuple)
    startswith(string(name), "ρ") &&
        throw(ArgumentError("LargeScaleVerticalAdvection returns a specific tendency; supply it under the specific key"))
    name ∈ model_field_names ||
        throw(ArgumentError("LargeScaleVerticalAdvection needs the specific field `$name` among the model fields $(model_field_names)"))
    return LargeScaleVerticalAdvection(Val(name), f.velocity)
end

#####
##### Horizontal advective tendencies: tls (K/s) and qls (kg/kg/s)
#####

# The prepared March profiles give temperature tendencies in K/s and vapor
# mass-fraction tendencies in kg/kg/s. Convert heating to energy using the
# local moist heat capacity. The mass-fraction source passes through unchanged.
function large_scale_thermodynamic_forcings(tls, qls; microphysics, thermodynamic_constants, moisture_name,
                                            moisture_basis = :mixing_ratio)
    basis = moisture_basis === :mixing_ratio ? Val(:mixing_ratio) :
            moisture_basis === :mass_fraction ? Val(:mass_fraction) :
            throw(ArgumentError("moisture_basis must be :mixing_ratio or :mass_fraction"))
    energy = LargeScaleEnergyForcing(tls, microphysics, thermodynamic_constants, nothing, Val(moisture_name))
    moisture = LargeScaleMoistureForcing(qls, microphysics, nothing, Val(moisture_name), basis)
    return NamedTuple{(:E, moisture_name)}((energy, moisture))
end

# Vapor mass-fraction rate implied by a SAM vapor mixing-ratio source R with the condensate
# mass fractions held fixed (qᵛ + qᵈ = 1 - qᶜ): dqᵛ/dt = qᵈ² / (1 - qᶜ) R.
@inline function moisture_rates(::Val{:mixing_ratio}, q, R)
    qᵈ = dry_air_mass_fraction(q)
    qᶜ = q.liquid + q.ice
    return (; vapor = qᵈ^2 / (1 - qᶜ) * R)
end
@inline moisture_rates(::Val{:mass_fraction}, q, R) = (; vapor = R)

"""
    LargeScaleEnergyForcing

The heating `cᵖᵐ(q) tls` [W kg⁻¹] of a large-scale temperature tendency `tls(z, t)`, with the
mixture heat capacity of the local moisture state; supplied under the energy key `E`.
"""
struct LargeScaleEnergyForcing{T, M, C, D, N}
    tls :: T
    microphysics :: M
    thermodynamic_constants :: C
    density :: D
    moisture_name :: N
end

Adapt.adapt_structure(to, f::LargeScaleEnergyForcing) =
    LargeScaleEnergyForcing(adapt(to, f.tls), adapt(to, f.microphysics), adapt(to, f.thermodynamic_constants),
                            adapt(to, f.density), f.moisture_name)

Base.summary(f::LargeScaleEnergyForcing) = "LargeScaleEnergyForcing(cᵖᵐ tls)"
Base.show(io::IO, f::LargeScaleEnergyForcing) = print(io, summary(f))

@inline function (f::LargeScaleEnergyForcing)(i, j, k, grid, clock, fields)
    tls = profile_value(f.tls, k, clock.time)
    ρ = @inbounds f.density[i, j, k]
    qᵛᵉ = @inbounds field_by_name(fields, f.moisture_name)[i, j, k]
    q = grid_moisture_fractions(i, j, k, grid, f.microphysics, ρ, qᵛᵉ, fields)
    cᵖᵐ = mixture_heat_capacity(q, f.thermodynamic_constants)
    return cᵖᵐ * tls
end

function AtmosphereModels.materialize_atmosphere_model_forcing(f::LargeScaleEnergyForcing,
                                                               field, name, model_field_names, context::NamedTuple)
    name === :E || throw(ArgumentError("LargeScaleEnergyForcing must be supplied under the energy key `E`, got $name"))
    # The scheme's lookup tables must live on the device, as Breeze does for model.microphysics
    microphysics = on_architecture(architecture(field.grid), f.microphysics)
    return LargeScaleEnergyForcing(f.tls, microphysics, f.thermodynamic_constants, context.total_density, f.moisture_name)
end

struct LargeScaleMoistureForcing{Q, M, D, N, B}
    qls :: Q
    microphysics :: M
    density :: D
    moisture_name :: N
    moisture_basis :: B
end

Adapt.adapt_structure(to, f::LargeScaleMoistureForcing) =
    LargeScaleMoistureForcing(adapt(to, f.qls), adapt(to, f.microphysics), adapt(to, f.density), f.moisture_name, f.moisture_basis)
Base.summary(f::LargeScaleMoistureForcing) = string("LargeScaleMoistureForcing(qls, ", f.moisture_basis, ")")
Base.show(io::IO, f::LargeScaleMoistureForcing) = print(io, summary(f))

@inline function (f::LargeScaleMoistureForcing)(i, j, k, grid, clock, fields)
    R = profile_value(f.qls, k, clock.time)
    ρ = @inbounds f.density[i, j, k]
    qᵛᵉ = @inbounds field_by_name(fields, f.moisture_name)[i, j, k]
    q = grid_moisture_fractions(i, j, k, grid, f.microphysics, ρ, qᵛᵉ, fields)
    return moisture_rates(f.moisture_basis, q, R).vapor
end

function AtmosphereModels.materialize_atmosphere_model_forcing(f::LargeScaleMoistureForcing,
                                                               field, name, model_field_names, context::NamedTuple)
    microphysics = on_architecture(architecture(field.grid), f.microphysics)
    return LargeScaleMoistureForcing(f.qls, microphysics, context.total_density, f.moisture_name, f.moisture_basis)
end

#####
##### SAM upper sponge (damping.f90)
#####

"""
    SAMSponge(; damping_depth_fraction = 0.3, minimum_timescale = 60, maximum_timescale = 1800)

Rayleigh damping over the upper `damping_depth_fraction` of the domain (measured with the
top cell-center height, as SAM does) with a timescale that varies geometrically from
`maximum_timescale` at the sponge base to `minimum_timescale` at the top:

    τ(z) = τmin (τmax / τmin)^((ztop - z) / (ztop - zbase))

`u` and `v` are damped toward their *horizontal means* and `w` toward zero
(`damping.f90`: `dudt -= (u - u0)/τ`, `dwdt -= w/τ`). Supply the same object under `u`,
`v` and `w`.
"""
struct SAMSponge{N, R, A, P}
    name :: N
    rate :: R              # Field{Nothing, Nothing, Center/Face} with 1/τ(z)
    averaged_field :: A    # horizontal mean of the damped field (u, v); nothing for w
    parameters :: P        # (; damping_depth_fraction, minimum_timescale, maximum_timescale)
end

SAMSponge(; damping_depth_fraction = 0.3, minimum_timescale = 60, maximum_timescale = 1800) =
    SAMSponge(nothing, nothing, nothing, (; damping_depth_fraction, minimum_timescale, maximum_timescale))

Adapt.adapt_structure(to, f::SAMSponge) =
    SAMSponge(f.name, adapt(to, f.rate), adapt(to, f.averaged_field), nothing)

Base.summary(f::SAMSponge) = string("SAMSponge", isnothing(f.name) ? "" : "($(f.name))")
Base.show(io::IO, f::SAMSponge) = print(io, summary(f))

"""
    sam_sponge_rates(z_centers, z_query; damping_depth_fraction, minimum_timescale, maximum_timescale)

Inverse damping timescale at heights `z_query` for the SAM sponge defined on the cell
centers `z_centers` (levels with `ztop - z < damping_depth_fraction * ztop` are inside the
sponge; the level just below them carries `1 / maximum_timescale`).
"""
function sam_sponge_rates(z_centers, z_query; damping_depth_fraction = 0.3, minimum_timescale = 60, maximum_timescale = 1800)
    Nz = length(z_centers)
    z_top = z_centers[Nz]
    n_damp = 0
    for k in Nz:-1:1
        if z_top - z_centers[k] < damping_depth_fraction * z_top
            n_damp = Nz - k + 1
        end
    end
    k_base = max(Nz - n_damp, 1)
    z_base = z_centers[k_base]
    rates = zeros(length(z_query))
    for (n, z) in enumerate(z_query)
        if z ≥ z_base
            ξ = clamp((z_top - z) / (z_top - z_base), 0, 1)
            τ = minimum_timescale * (maximum_timescale / minimum_timescale)^ξ
            rates[n] = 1 / τ
        end
    end
    return rates
end

@inline function (f::SAMSponge)(i, j, k, grid, clock, fields)
    ϕ = @inbounds field_by_name(fields, f.name)[i, j, k]
    ϕ̄ = sponge_reference(f.averaged_field, k)
    r = @inbounds f.rate[1, 1, k]
    return - r * (ϕ - ϕ̄)
end

@inline sponge_reference(::Nothing, k) = 0
@inline sponge_reference(ϕ̄, k) = @inbounds ϕ̄[1, 1, k]

function AtmosphereModels.materialize_atmosphere_model_forcing(f::SAMSponge,
                                                               field, name, model_field_names, context::NamedTuple)
    name ∈ (:u, :v, :w) || throw(ArgumentError("SAMSponge acts on `u`, `v`, `w`; got $name"))
    grid = field.grid
    p = f.parameters
    z_centers = Array(znodes(grid, Center()))
    center_rates = sam_sponge_rates(z_centers, z_centers; p.damping_depth_fraction, p.minimum_timescale, p.maximum_timescale)
    if name === :w
        # damping.f90 applies the cell-k rate τ(z(k)) to w(i, j, k), the face below center k;
        # the top face (w = 0) repeats the top cell's rate.
        rate = Field{Nothing, Nothing, Face}(grid)
        rates = vcat(center_rates, center_rates[end])
        averaged_field = nothing
    else
        rate = Field{Nothing, Nothing, Center}(grid)
        rates = center_rates
        averaged_field = Field(Average(context.specific_fields[name], dims = (1, 2)))
    end
    set!(rate, reshape(rates, 1, 1, length(rates)))
    return SAMSponge(Val(name), rate, averaged_field, nothing)
end

AtmosphereModels.compute_forcing!(f::SAMSponge) = compute_sponge_average!(f.averaged_field)
compute_sponge_average!(::Nothing) = nothing
function compute_sponge_average!(ϕ̄)
    compute!(ϕ̄)
    return nothing
end

"""
    compact_forcing(forcing::AbstractDict)

The `NamedTuple` of forcing tuples Breeze's `AtmosphereModel` takes, with absent (`nothing`)
terms dropped and fields without any term left out.
"""
function compact_forcing(forcing::AbstractDict)
    terms = Dict(name => Tuple(f for f in fs if !isnothing(f)) for (name, fs) in forcing)
    return NamedTuple(name => fs for (name, fs) in terms if !isempty(fs))
end
