# Checks the optional rain shape and evaporation number loss (rain_size_distribution.jl) without a model compile.
# Run on a compute node, with the options to check in the environment:
#     ATLANTIC_RAIN_SHAPE=2 ATLANTIC_RAIN_EVAPORATION_NUMBER=0.5 julia +1.13.5 -O0 --project=<env> check_rain_size_distribution.jl
using Test, Printf
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
include("case.jl")
include("radar/radar_local_spline.jl")
const RadarOp = RadarOperator
include("radar_batched.jl")

using Breeze.Thermodynamics: LiquidIcePotentialTemperatureState, MoistureMassFractions, ThermodynamicConstants

# Integrate f(D) D^μ exp(-λ D) over D by the trapezoidal rule in ln D, independently of Breeze's quadrature.
function gamma_mean(f, μ, λ)
    D = exp.(range(log(1e-4 / λ), log(80 / λ), length = 40_001))
    number = D .^ (μ + 1) .* exp.(-λ .* D)
    return sum(f.(D) .* number) / sum(number)
end

FT = Float32
stock = P3Microphysics(FT; cloud = L.CloudDroplets(; number_concentration = 75e6),
                       aerosol = L.lasso_aerosol(; setting = :aer1, reference_density = 1.2, maximum_supersaturation = 0.003))
fall_speed = convert(PPP.RainFallSpeed{Float64}, stock.rain.fall_speed)
W(D) = PPP.rain_fall_speed(D, 1.0, fall_speed)

@testset "Rain tables" begin
    @testset "μ = 0 gives Breeze's tables" begin
        exponential = with_rain_shape(stock, 0.0)
        for name in (:velocity_mass, :velocity_number, :evaporation)
            @test getfield(exponential.rain, name).table ≈ getfield(stock.rain, name).table rtol = 2e-6
            @test getfield(exponential.rain, name).range == getfield(stock.rain, name).range
        end
        @test exponential.rain.ventilation == stock.rain.ventilation
    end
    for μ in (0.0, 2.0, 5.0), mean_mass_slope in (2e3, 2e4, 9e4)
        λ = rain_slope_ratio(μ) * mean_mass_slope
        integrals = gamma_rain_integrals(log10(mean_mass_slope), μ, fall_speed)
        @test integrals.velocity_mass ≈ gamma_mean(D -> W(D) * D^3, μ, λ) / gamma_mean(D -> D^3, μ, λ) rtol = 5e-3
        @test integrals.velocity_number ≈ gamma_mean(W, μ, λ) rtol = 5e-3
        @test integrals.evaporation * mean_mass_slope ≈ gamma_mean(D -> D * sqrt(W(D) * D), μ, λ) rtol = 5e-3
        # The mean drop mass is the exponential one at λʳ, and the mean diameter is (μ + 1) / λ.
        @test gamma_mean(D -> D^3, μ, λ) ≈ 6 / mean_mass_slope^3 rtol = 1e-4
        @test gamma_mean(identity, μ, λ) ≈ (μ + 1) / λ rtol = 1e-4
    end
end

@testset "Radar moments" begin
    ρ, T, Lc, Nc, w, σu² = 1.1, 283.0, 2e-4, 7e7, 0.2, 0.05
    Lr = 2e-5
    for μ in (0.0, 2.0), Nr in (2e2, 5e3, 1e5), scattering in (nothing, :mie)
        p = RadarOp.radar_parameters(; scattering, quadrature_points = 96, rain_shape = μ)
        mean_mass_slope = cbrt(π * p.liquid_water_density * Nr / Lr)
        λ = rain_slope_ratio(μ) * mean_mass_slope
        ξ(D) = scattering === nothing ? 1.0 : RadarOp.scattering_ratio(D, p.scattering)
        c = (p.reference_air_density / ρ)^p.density_correction_exponent
        Z = Nr * gamma_mean(D -> D^6 * ξ(D), μ, λ)
        V = c * gamma_mean(D -> D^6 * ξ(D) * W(D), μ, λ) / gamma_mean(D -> D^6 * ξ(D), μ, λ)
        moments = RadarOp.rain_moments(ρ, Lr, Nr, p)
        @test moments[1] ≈ Z rtol = 1e-3
        @test moments[2] ≈ V rtol = 5e-3
        scalar = RadarOp.gate_power_moments(ρ, T, Lc, Nc, Lr, Nr, w, σu², p)
        # Outside a trace the batched operator indexes the spline coefficients as a vector.
        untraced = scattering === nothing ? p : merge(p, (; scattering = merge(p.scattering, (; c = collect(p.scattering.c)))))
        batched = batched_power_moments([ρ], [T], [Lc], [Nc], [Lr], [Nr], [w], [σu²], untraced)
        @test all(isapprox(first(b), s; rtol = 1e-10) for (b, s) in zip(batched, scalar))
    end
    default = RadarOp.radar_parameters(; quadrature_points = 96)
    @test default.rain_reflectivity_factor == 720
    @test (default.gl_x, default.gl_w) == RadarOp.gauss_laguerre(96, 6)
end

@testset "Evaporation number loss" begin
    multipliers = vcat(ones(FT, P3T_N), zeros(FT, 3 * P3F2_NT))
    p3 = p3t_wrap(stock, multipliers)
    constants = ThermodynamicConstants(FT)
    ρ = FT(1.1)
    qʳ = FT(2e-5)
    q = MoistureMassFractions(FT(5e-3), qʳ, FT(0))
    𝒰 = LiquidIcePotentialTemperatureState(FT(286), q, FT(1e5), FT(95000))
    z = zero(FT)
    ℳ = PPP.P3MicrophysicalState(z, z, qʳ, FT(2e4), z, z, z, z, z, z, z, z)
    arguments = (p3, ρ, ℳ, 𝒰, constants, nothing, PPP.temperature(𝒰, constants), z, z, nothing, nothing)
    breeze = invoke(PPP.compute_p3_process_rates, NTuple{11, Any}, arguments...)
    rates = @inferred PPP.compute_p3_process_rates(arguments...)      # GPU kernels need inferred types
    @test isbits(rates)
    @test (@inferred scale_rain_evaporation_number(breeze, 0.5)).rain_evaporation_number == breeze.rain_evaporation_number / 2
    @test breeze.rain_evaporation > 0
    @test rates.rain_evaporation_number == FT(ATL_RAIN_EVAPORATION_NUMBER) * breeze.rain_evaporation_number
    @test all(getfield(rates, name) === getfield(breeze, name)
              for name in fieldnames(PPP.P3ProcessRates) if name != :rain_evaporation_number)
    @test typeof(rates) == typeof(breeze)

    # Evaporation of one volume of rain with the selected shape against the size-resolved ventilation integral.
    shaped = with_rain_shape(stock, ATL_RAIN_SHAPE)
    traced = p3t_wrap(shaped, multipliers)
    ν, Dᵛ = FT(1.5e-5), FT(2.4e-5)
    result = PPP.rain_ventilation_integral(traced.rain.evaporation, traced.rain.ventilation, qʳ, FT(2e4), ν, Dᵛ, traced.process_rates)
    λ = rain_slope_ratio(ATL_RAIN_SHAPE) * result.λʳ
    ventilated(D) = D * (0.78 + 0.32 * cbrt(ν / Dᵛ) * sqrt(W(D) * D / ν))
    @test result.Nʳ₀ * result.integral ≈ 2e4 * gamma_mean(ventilated, ATL_RAIN_SHAPE, λ) rtol = 5e-3
    @printf "shape %.1f, number loss %.2f: Nʳ₀ ∫ = %.4e m/kg (exponential %.4e)\n" ATL_RAIN_SHAPE ATL_RAIN_EVAPORATION_NUMBER result.Nʳ₀ * result.integral 2e4 * gamma_mean(ventilated, 0.0, Float64(result.λʳ))
end
