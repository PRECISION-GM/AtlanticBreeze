# cand-1212-p3full: runtime (traced) P3 parameter leaf of length P3T_N (p3_registry.tsv), ATLANTIC_P3T=true.
#
# One device array of multipliers m = exp.(theta) (theta0 = 0: every parameter at its pinned default) is shared by identity
# by thin wrappers placed in the FREE-TYPED slots of the pinned P3 scheme, so the stock Breeze rate bodies run unchanged and
# every reader of a parameter sees the same value at rate evaluation (mass, number and energy sides of a transfer are
# computed by Breeze from ONE rate, so scaling the coefficient cannot split a transfer):
#   p3.process_rates = TracedProcessRate   getproperty returns  stock field * m[i]  for the registered ProcessRate fields
#   p3.rain tables    = TracedRainTable     W(D) -> s W(D) is exact on the tables: velocity_mass, velocity_number * s and the
#                                           evaporation integral I_WD * sqrt(s)  (s = rain_fall_speed_scale); the evaporation
#                                           wrapper also carries the two rain ventilation coefficients
#   p3.cloud          = TracedCloud         .shape returns the Liu-Daum coefficients * m[i]
# Copied Breeze code: ONLY rain_ventilation_integral and the tabulated rain_evaporation_rate (rain_process_rates.jl), because
# RainVentilation{FT} is concretely typed inside RainDrops. Guarded by the sha256 of the pinned sources below.
# No table-generating parameter is in the leaf except through the exact joint fall-speed scale (see the registry).
import Adapt, SHA, InteractiveUtils
@isdefined(P3_REGISTRY) || include(joinpath(@__DIR__, "p3_registry.jl"))
const PPP = Breeze.Microphysics.PredictedParticleProperties
p3t_enabled() = get(ENV, "ATLANTIC_P3T", "false") == "true"
const P3T_PINNED_SHA = Dict(
    "rain_process_rates.jl" => "c74c64b37a4342e0212e7ae05fd99a86f4d720b0b2076ba89ccf75a64237a5d6",
    "process_rate_parameters.jl" => "ccc7346686bfb20fb0c018467990bca5f71a830429e27ce5a18ceb9a4b17bde2",
    "rain_properties.jl" => "612c62b7ff96d891c92a90436f95950d7b4652846015efd30f86da939325a811",
    "cloud_droplet_properties.jl" => "09cb8a24414b85973bd0f51f9b202a729829c77f352df831e5f51cf256c3fbbb",
    "terminal_velocities.jl" => "9c5627c8688f999834e2e6e798aa5aa4f55cbba46cef43c538cbe00fe42e7e0e",
    "process_rate_helpers.jl" => "05145ead850a129033b6b4b6d042c0079569200b2c824ad21dfc8478515f7188",
    "coupled_saturation_adjustment.jl" => "07d0f050888c9ff75c29a1e8910a76283d4c63b108ac57361de17039cd18051c",
    "rain_quadrature.jl" => "44e5cdf03600ded13260de9d6ffcc4a9d8b23c7b2148cf3ffc67b6bf8ebed7ad", "lookup_table_reader.jl" => "eac358981b19a0a1012496f42c1e5bf05d4ccb40b58fe2ee3765aeccb5c64b7e", "p3_scheme.jl" => "47bae466923b24799479718029da54679055b2f86fab1359bdd678a8374f10c8")
let dir = joinpath(dirname(pathof(Breeze)), "Microphysics", "PredictedParticleProperties")
    for (f, want) in P3T_PINNED_SHA
        got = bytes2hex(open(SHA.sha256, joinpath(dir, f)))
        got == want && continue
        message = "pinned P3 source $f has sha256 $got, the runtime parameter wiring was derived from $want"
        # Engineering runs on other Breeze checkouts only: the wiring is unverified there.
        get(ENV, "ATLANTIC_ALLOW_P3_SOURCE_DRIFT", "false") == "true" || error("FAIL-CLOSED: ", message)
        println("P3_SOURCE_DRIFT ", message)
    end
end
# ---- which registry row lives where ----
const P3T_PR_FIELDS = Tuple(Symbol(r.name) for r in P3_RUNTIME if r.container == "ProcessRate")
all(f -> f in fieldnames(PPP.ProcessRate), P3T_PR_FIELDS) || error("registry names a ProcessRate field that does not exist")
const P3T_I_FALL = p3t_index("rain_fall_speed_scale")
const P3T_I_VENT1 = p3t_index("rain_ventilation_constant_coefficient")
const P3T_I_VENT2 = p3t_index("rain_ventilation_reynolds_coefficient")
const P3T_I_CL1 = p3t_index("cloud_relative_dispersion_number_coefficient")
const P3T_I_CL2 = p3t_index("cloud_relative_dispersion_intercept")
(length(P3T_PR_FIELDS) + 5 + 13 == P3T_N &&   # p3full2: + 3 activation + 10 fall-law rows (p3_phase2.jl)
    all(>(0), (P3T_I_FALL, P3T_I_VENT1, P3T_I_VENT2, P3T_I_CL1, P3T_I_CL2))) ||
    error("registry runtime rows do not match the wiring in p3_traced.jl")

# ---- ProcessRate wrapper ----
struct TracedProcessRate{P, M}
    base :: P
    multipliers :: M
end
@inline Base.getproperty(t::TracedProcessRate, s::Symbol) = p3t_property(t, Val(s))
@inline p3t_property(t::TracedProcessRate, ::Val{S}) where S = getfield(getfield(t, :base), S)
for f in P3T_PR_FIELDS
    i = p3t_index(f)
    @eval @inline p3t_property(t::TracedProcessRate, ::Val{$(QuoteNode(f))}) =
        getfield(getfield(t, :base), $(QuoteNode(f))) * @inbounds(getfield(t, :multipliers)[$i])
end
Base.propertynames(t::TracedProcessRate) = fieldnames(typeof(getfield(t, :base)))
Base.summary(t::TracedProcessRate) = "TracedProcessRate($(length(P3T_PR_FIELDS)) runtime fields)"
Base.show(io::IO, t::TracedProcessRate) = print(io, summary(t))
Adapt.adapt_structure(to, t::TracedProcessRate) = TracedProcessRate(getfield(t, :base), Adapt.adapt(to, getfield(t, :multipliers)))
p3t_move(arch, m) = m isa Array ? Oceananigans.Architectures.on_architecture(arch, m) : m     # a device array is kept BY IDENTITY
Oceananigans.Architectures.on_architecture(arch, t::TracedProcessRate) =
    getfield(t, :multipliers) isa Array ? TracedProcessRate(getfield(t, :base), p3t_move(arch, getfield(t, :multipliers))) : t
# Every pinned method that dispatches on ::ProcessRate gets a forwarding method (the gates depend on the type parameters only).
const P3T_FORWARD_FIRST = (:prognostic_vapor_excess_adjustment, :gate_prognostic_vapor_excess, :tracks_liquid_on_ice,
    :vapor_excess_prognostic_names, :vapor_excess_fields, :grid_vapor_excess, :liquid_fraction_routing_active,
    :final_prognostic_vapor_excess_tendency)
for f in P3T_FORWARD_FIRST
    @eval @inline PPP.$f(t::TracedProcessRate, args...) = PPP.$f(getfield(t, :base), args...)
end
# Newer Breeze (main, Dec 2026) only: the stage's vapor-excess tendency, zero for DiagnosticVaporExcess and
# otherwise reading sink_limiting_timescale, which is not calibrated (p3_registry.tsv).
if isdefined(PPP, :stage_vapor_excess_tendency)
    @eval @inline PPP.stage_vapor_excess_tendency(t::TracedProcessRate, args...) =
        PPP.stage_vapor_excess_tendency(getfield(t, :base), args...)
end
@inline PPP.p3_vapor_excess_tendency_fields(G, t::TracedProcessRate) = PPP.p3_vapor_excess_tendency_fields(G, getfield(t, :base))
@inline PPP.write_vapor_excess_diagnostic!(μ, i, j, k, grid, t::TracedProcessRate, ℳ) =
    PPP.write_vapor_excess_diagnostic!(μ, i, j, k, grid, getfield(t, :base), ℳ)
@inline PPP.add_vapor_excess_tendency!(G, i, j, k, grid, t::TracedProcessRate, result) =
    PPP.add_vapor_excess_tendency!(G, i, j, k, grid, getfield(t, :base), result)
let known = Set((P3T_FORWARD_FIRST..., :p3_vapor_excess_tendency_fields, :write_vapor_excess_diagnostic!, :add_vapor_excess_tendency!, :stage_vapor_excess_tendency,
        :summary, :show, :ProcessRate, :NumericalFloors, :convert)),
    found = Set(m.name for m in InteractiveUtils.methodswith(PPP.ProcessRate, PPP))
    isempty(setdiff(found, known)) || error("FAIL-CLOSED: pinned P3 methods dispatch on ProcessRate without a TracedProcessRate forward: $(collect(setdiff(found, known)))")
end

# ---- rain tables ----
struct TracedRainTable{K, T, M}
    table :: T
    multipliers :: M
end
TracedRainTable{K}(t, m) where K = TracedRainTable{K, typeof(t), typeof(m)}(t, m)
@eval @inline (t::TracedRainTable{:velocity})(x) = t.table(x) * @inbounds(t.multipliers[$P3T_I_FALL])
@eval @inline (t::TracedRainTable{:evaporation})(x) = t.table(x) * sqrt(@inbounds(t.multipliers[$P3T_I_FALL]))
Adapt.adapt_structure(to, t::TracedRainTable{K}) where K = TracedRainTable{K}(Adapt.adapt(to, t.table), Adapt.adapt(to, t.multipliers))
Oceananigans.Architectures.on_architecture(arch, t::TracedRainTable{K}) where K =
    TracedRainTable{K}(Oceananigans.Architectures.on_architecture(arch, t.table), p3t_move(arch, t.multipliers))
Base.summary(t::TracedRainTable{K}) where K = "TracedRainTable{$K}"
# COPY of the pinned rain_ventilation_integral (rain_process_rates.jl, sha above) with the two ventilation coefficients
# multiplied by their leaf entries; the table read goes through the wrapper (I_WD * sqrt(s)); `parameters` is the
# TracedProcessRate, so the slope limiter uses the same leaf.
@eval @inline function PPP.rain_ventilation_integral(table::TracedRainTable, ventilation, qʳ, nʳ, ν, Dᵛ, parameters)
    FT = typeof(qʳ)
    coefficient_floor = FT(parameters.floors.transport_coefficient)
    λʳ = PPP.rain_slope_parameter(qʳ, nʳ, parameters)
    Nʳ₀ = PPP.rain_number_from_slope(qʳ, λʳ, parameters) * λʳ
    ℂᵛᵉⁿᵗ₁ = FT(ventilation.constant_coefficient) * @inbounds(table.multipliers[$P3T_I_VENT1])
    ℂᵛᵉⁿᵗ₂ = FT(ventilation.reynolds_coefficient) * @inbounds(table.multipliers[$P3T_I_VENT2])
    constant_integral = ℂᵛᵉⁿᵗ₁ / λʳ^2
    schmidt_factor = cbrt(ν / max(Dᵛ, coefficient_floor))
    inverse_sqrt_viscosity = 1 / sqrt(max(ν, coefficient_floor))
    integral = constant_integral + ℂᵛᵉⁿᵗ₂ * schmidt_factor *
                                      inverse_sqrt_viscosity * table(log10(λʳ))
    return (; λʳ, Nʳ₀, integral)
end
# COPY of the pinned tabulated rain_evaporation_rate method (it dispatches on ::TabulatedFunction1D).
@inline function PPP.rain_evaporation_rate(table::TracedRainTable, ventilation, qʳ, nʳ, S,
                                           thermodynamic_factor, parameters, ν, Dᵛ, FT)
    integrals = PPP.rain_ventilation_integral(table, ventilation, qʳ, nʳ, ν, Dᵛ, parameters)
    return 2 * FT(π) * integrals.Nʳ₀ * integrals.integral * (S - 1) / thermodynamic_factor
end

# ---- cloud droplets (Liu-Daum relative dispersion) ----
struct TracedCloud{C, M}
    base :: C
    multipliers :: M
end
struct TracedCloudShape{S, M}
    base :: S
    multipliers :: M
end
@inline Base.getproperty(c::TracedCloud, s::Symbol) = p3t_property(c, Val(s))
@inline p3t_property(c::TracedCloud, ::Val{S}) where S = getfield(getfield(c, :base), S)
@inline p3t_property(c::TracedCloud, ::Val{:shape}) = TracedCloudShape(getfield(getfield(c, :base), :shape), getfield(c, :multipliers))
@inline Base.getproperty(c::TracedCloudShape, s::Symbol) = p3t_property(c, Val(s))
@inline p3t_property(c::TracedCloudShape, ::Val{S}) where S = getfield(getfield(c, :base), S)
@eval @inline p3t_property(c::TracedCloudShape, ::Val{:relative_dispersion_number_coefficient}) =
    getfield(getfield(c, :base), :relative_dispersion_number_coefficient) * @inbounds(getfield(c, :multipliers)[$P3T_I_CL1])
@eval @inline p3t_property(c::TracedCloudShape, ::Val{:relative_dispersion_intercept}) =
    getfield(getfield(c, :base), :relative_dispersion_intercept) * @inbounds(getfield(c, :multipliers)[$P3T_I_CL2])
Base.summary(c::TracedCloud) = "TracedCloud"
Base.show(io::IO, c::TracedCloud) = print(io, "TracedCloud(", getfield(c, :base), ")")
Adapt.adapt_structure(to, c::TracedCloud) = TracedCloud(getfield(c, :base), Adapt.adapt(to, getfield(c, :multipliers)))
Oceananigans.Architectures.on_architecture(arch, c::TracedCloud) =
    getfield(c, :multipliers) isa Array ? TracedCloud(getfield(c, :base), p3t_move(arch, getfield(c, :multipliers))) : c

# ---- construction ----
p3t_stock_process_rates(; kw...) = PPP.ProcessRate(Float64; thermodynamic_constants = Breeze.ThermodynamicConstants(Float64),
    vapor_excess = PPP.DiagnosticVaporExcess(), liquid_fraction = PPP.PrognosticLiquidFraction(), kw...)
# Runtime: wrap a STOCK scheme (tables built from the stock parameters) around the shared device array `multipliers`.
function p3t_wrap(mp, multipliers)
    length(multipliers) == P3T_LEAF_N || error("multiplier leaf has length $(length(multipliers)), registry leaf has $P3T_LEAF_N")   # p3full2
    r = mp.rain
    p3f2_check_tables(r)   # p3full2: the stock tables must have the layout the regenerated increments assume
    rain = PPP.RainDrops(r.fall_speed, r.ventilation, TracedRainTable{:vnum}(r.velocity_number, multipliers),      # p3full2 kinds
        TracedRainTable{:vmass}(r.velocity_mass, multipliers), TracedRainTable{:evap}(r.evaporation, multipliers))
    return PPP.PredictedParticlePropertiesMicrophysics(mp.minimum_mass_mixing_ratio, mp.minimum_number_mixing_ratio, mp.ice, rain,
        TracedCloud(mp.cloud, multipliers), TracedProcessRate(mp.process_rates, multipliers), mp.precipitation_boundary_condition,
        mp.negative_moisture_correction, mp.aerosol, mp.warm_rain_scheme)
end
# Constructor-time counterpart (ATLANTIC_P3_MULT="name=mult,..." over registry runtime names): the SAME parameter values built
# into stock Breeze structs, the rain tables REBUILT by Breeze's quadrature from the scaled fall-speed law. The reference
# that the runtime leaf is tested against, parameter by parameter (tests: PHASE P3F).
function p3t_baked_microphysics(spec::AbstractDict, cloud_number, aerosol)
    all(k -> p3t_index(k) > 0, keys(spec)) || error("ATLANTIC_P3_MULT: unknown parameter in $(collect(keys(spec))); runtime names: $(P3T_NAMES)")
    m(name) = Float64(get(spec, name, 1.0))
    stock = p3t_stock_process_rates()
    process_rates = p3t_stock_process_rates(; (f => getfield(stock, f) * m(String(f)) for f in P3T_PR_FIELDS)...)
    s = m("rain_fall_speed_scale")
    rain = PPP.RainDrops(Float64; fall_speed = PPP.RainFallSpeed(Float64; branch_velocity_scales = s .* (4579.5, 49.62, 17.32), plateau_velocity = s * 9.17),
        ventilation = PPP.RainVentilation(Float64; constant_coefficient = 0.78 * m("rain_ventilation_constant_coefficient"),
            reynolds_coefficient = 0.32 * m("rain_ventilation_reynolds_coefficient")))
    shape = PPP.CloudShape(Float64; relative_dispersion_number_coefficient = 5.714e-10 * m("cloud_relative_dispersion_number_coefficient"),
        relative_dispersion_intercept = 0.2714 * m("cloud_relative_dispersion_intercept"))
    cloud = PPP.CloudDroplets(Float64; number_concentration = cloud_number, shape)
    return p3f2_baked_finish(spec, cloud, rain, aerosol, process_rates)   # p3full2: exponents (pivot), activation, fall-speed law
end
# The registry defaults must be the pinned constructor defaults (checked once at load, host only).
let pr = p3t_stock_process_rates(), fs = PPP.RainFallSpeed(Float64), v = PPP.RainVentilation(Float64), sh = PPP.CloudShape(Float64)
    (fs.branch_velocity_scales == (4579.5, 49.62, 17.32) && fs.plateau_velocity == 9.17 && v.constant_coefficient == 0.78 &&
        v.reynolds_coefficient == 0.32 && sh.relative_dispersion_number_coefficient == 5.714e-10 && sh.relative_dispersion_intercept == 0.2714 &&
        pr.minimum_rain_slope == 500.0 && pr.maximum_rain_slope == 100000.0 && pr.accretion_coefficient == 67.0 &&
        pr.minimum_mean_droplet_diameter == 1e-6 && pr.maximum_mean_droplet_diameter == 40e-6) ||
        error("FAIL-CLOSED: pinned Breeze defaults differ from the registry defaults")
end
# ---- access and audit ----
p3t_array(m) = getfield(m.microphysics.process_rates, :multipliers)
const P3T_HOLDER = Union{TracedProcessRate, TracedRainTable, TracedCloud}
# Leaf audit: every wrapper reachable from `m` and the distinct multiplier arrays they hold (must be exactly one).
function p3t_audit(m)
    holders = Any[]; arrays = Any[]; seen = IdDict{Any, Nothing}()
    function walk(o)
        (o isa Module || o isa Type || o isa Symbol || o isa String || o isa Number || o isa Task) && return
        o isa AbstractArray{<:Number} && return
        if !(o isa Tuple || o isa NamedTuple) && !isbits(o)
            haskey(seen, o) && return
            seen[o] = nothing
        end
        if o isa P3T_HOLDER
            push!(holders, o); a = getfield(o, :multipliers)
            any(b -> b === a, arrays) || push!(arrays, a)
        end
        if o isa AbstractArray
            for i in eachindex(o); isassigned(o, i) && walk(o[i]); end
            return
        end
        o isa AbstractDict && return foreach(walk, values(o))
        o isa Tuple && return foreach(walk, o)
        o isa NamedTuple && return foreach(walk, values(o))
        for n in fieldnames(typeof(o))
            isdefined(o, n) && walk(getfield(o, n))
        end
    end
    walk(m)
    return (; holders = length(holders), arrays)
end

include(joinpath(@__DIR__, "p3_phase2.jl"))   # cand-1212-p3full2
