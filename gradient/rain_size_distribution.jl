# Optional changes to P3's rain closure. Both are off by default, which leaves Breeze's scheme untouched.
#
# P3 rain is exponential and evaporation removes drops in proportion to the mass it removes. Mass falls faster than
# number, so below cloud the few remaining drops of drizzle grow without bound in the mean and fall several times
# faster than observed.
#
# ATLANTIC_RAIN_SHAPE = μ (default 0, exponential): gamma rain sizes, N(D) ∝ D^μ exp(-λ D). Larger μ is narrower.
# ATLANTIC_RAIN_EVAPORATION_NUMBER = γ (default 1): evaporation removes number as dn/n = γ dq/q.
#
# Breeze's slope λʳ = (π ρʷ nʳ / qʳ)^(1/3) keeps its meaning as a measure of the mean drop mass, so its bounds, the
# number relaxation, self-collection and breakup are unchanged. The gamma slope is λ = C^(1/3) λʳ with
# C = (μ + 1)(μ + 2)(μ + 3) / 6. The shape enters the fall speeds, the evaporation integrals and the radar operator.
# Not covered: riming and freezing of rain, which stay exponential (this case is warm), and the regenerated tables for
# candidate fall-speed laws in p3_tables.jl and p3_phase2.jl (those multipliers are not controls).
const ATL_RAIN_SHAPE = parse(Float64, get(ENV, "ATLANTIC_RAIN_SHAPE", "0"))
const ATL_RAIN_EVAPORATION_NUMBER = parse(Float64, get(ENV, "ATLANTIC_RAIN_EVAPORATION_NUMBER", "1"))
ATL_RAIN_SHAPE >= 0 || error("ATLANTIC_RAIN_SHAPE=$(ATL_RAIN_SHAPE) is negative")
0 <= ATL_RAIN_EVAPORATION_NUMBER <= 1 || error("ATLANTIC_RAIN_EVAPORATION_NUMBER=$(ATL_RAIN_EVAPORATION_NUMBER) is not between 0 and 1")
ATL_P3 || (ATL_RAIN_SHAPE == 0 && ATL_RAIN_EVAPORATION_NUMBER == 1) ||
    error("ATLANTIC_RAIN_SHAPE and ATLANTIC_RAIN_EVAPORATION_NUMBER apply only to ATLANTIC_MICROPHYSICS=p3")

const gamma_function = parentmodule(PPP.erf).gamma    # SpecialFunctions, which Breeze loads

# λ / λʳ for shape μ.
rain_slope_ratio(μ) = cbrt((μ + 1) * (μ + 2) * (μ + 3) / 6)

"""
    gamma_rain_integrals(log10_slope, μ, fall_speed)

The three integrals Breeze tabulates against log10(λʳ), for gamma rain of shape μ: the mass-weighted and
number-weighted fall speeds (m/s) and the mean over the drops of D √(W D), divided by λʳ because the evaporation rate
multiplies the table by nʳ λʳ. Same quadrature as Breeze's rain_quadrature.jl.
"""
function gamma_rain_integrals(log10_slope, μ, fall_speed)
    mean_mass_slope = exp10(Float64(log10_slope))
    λ = rain_slope_ratio(μ) * mean_mass_slope
    nodes, weights = PPP.chebyshev_gauss_nodes_weights(Float64, 128)
    D = PPP.transform_to_diameter.(nodes, λ)
    drops = weights .* PPP.jacobian_diameter_transform.(nodes, λ) .* (λ .* D) .^ μ .* exp.(-λ .* D)
    W = PPP.rain_fall_speed.(D, 1.0, Ref(fall_speed))
    velocity_mass = sum(W .* D .^ 3 .* drops) / sum(D .^ 3 .* drops)
    velocity_number = sum(W .* drops) / sum(drops)
    # ∫ (λ D)^μ exp(-λ D) dD = Γ(μ + 1) / λ, used exactly as in Breeze.
    evaporation = sum(D .* sqrt.(W .* D) .* drops) * λ / gamma_function(μ + 1) / mean_mass_slope
    return (; velocity_mass, velocity_number, evaporation)
end

"""
    with_rain_shape(microphysics, μ)

The stock P3 scheme with its rain tables and still-air ventilation term integrated over gamma sizes of shape μ.
"""
function with_rain_shape(microphysics, μ)
    rain = microphysics.rain
    fall_speed = convert(PPP.RainFallSpeed{Float64}, rain.fall_speed)

    function gamma_table(stock, name)
        FT = eltype(stock.table)
        integral(log10_slope) = FT(getproperty(gamma_rain_integrals(log10_slope, μ, fall_speed), name))
        return PPP.TabulatedFunction(integral, CPU(), FT; range = stock.range[1], points = length(stock.table))
    end

    # The still-air term is the mean diameter, (μ + 1) / λ, where Breeze has 1 / λʳ.
    ventilation = PPP.RainVentilation(typeof(rain.ventilation.constant_coefficient);
                                      constant_coefficient = rain.ventilation.constant_coefficient * (μ + 1) / rain_slope_ratio(μ),
                                      reynolds_coefficient = rain.ventilation.reynolds_coefficient)
    gamma_rain = PPP.RainDrops(rain.fall_speed, ventilation,
                               gamma_table(rain.velocity_number, :velocity_number),
                               gamma_table(rain.velocity_mass, :velocity_mass),
                               gamma_table(rain.evaporation, :evaporation))

    fields = map(name -> name == :rain ? gamma_rain : getfield(microphysics, name), fieldnames(typeof(microphysics)))
    return PPP.PredictedParticlePropertiesMicrophysics(fields...)
end

# The number loss is scaled where Breeze forms its process rates, so the limiters that follow see the scaled rate.
# Every field is written out in the constructor call, because GPU kernels need it to be inferred.
const SCALED_PROCESS_RATES = [name == :rain_evaporation_number ? :(oftype(rates.$name, γ) * rates.$name) : :(rates.$name)
                              for name in fieldnames(PPP.P3ProcessRates)]
@eval @inline scale_rain_evaporation_number(rates::PPP.P3ProcessRates, γ) = PPP.P3ProcessRates($(SCALED_PROCESS_RATES...))

if ATL_RAIN_EVAPORATION_NUMBER != 1
    @eval @inline function PPP.compute_p3_process_rates(p3::P3TracedScheme, ρ, ℳ, 𝒰, constants, properties, surface_temperature,
                                                        temperature_tendency, pressure_tendency, statistics, liquid_stage)
        rates = invoke(PPP.compute_p3_process_rates, Tuple{Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any},
                       p3, ρ, ℳ, 𝒰, constants, properties, surface_temperature,
                       temperature_tendency, pressure_tendency, statistics, liquid_stage)
        return scale_rain_evaporation_number(rates, $ATL_RAIN_EVAPORATION_NUMBER)
    end
end
