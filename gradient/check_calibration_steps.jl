# Checks the bounded steps of calibrate.jl on random gradients, without a model compile. Run on a compute node with the
# calibration's options in the environment:
#     ATLANTIC_CALIBRATION_FORCING_SMOOTHING=200 julia +1.13.5 -O0 --project=<env> check_calibration_steps.jl
using Test, Random, Printf
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
include("case.jl")
const P3_ENABLED = findall(p3t_enabled_mask(:warm_rain))
include("calibrate.jl")

# Levels of 25 m, stretched above 2 km.
faces = vcat(0:25:2000, 2000 .+ cumsum(range(30, 200, length = 40)))
z = (faces[1:end-1] .+ faces[2:end]) ./ 2
Nz, Nknots = length(z), 14
Random.seed!(1)
gradient = (; x = 1e6 .* randn(5 * Nz * Nknots), s = randn(Nknots), θ = randn(length(P3_ENABLED)))
gradient.x[1:3Nz] .= 0
start = map(zero, gradient)
roughness(x) = sqrt(sum(abs2, diff(reshape(x, Nz, :); dims = 1)) / sum(abs2, x))

@testset "Calibration steps, smoothing $FORCING_SMOOTHING m, $(count(FITTED_P3)) P3 controls" begin
    unsmoothed = descent_direction("joint", gradient, Nz, Nknots, height_smoothing(z, faces, 0))
    steps = reduce(vcat, [fill(step, Nz * Nknots) for step in FORCING_STEP])
    for (i, step) in enumerate(FORCING_STEP)
        entries = (i - 1) * Nz * Nknots + 1:i * Nz * Nknots
        @test unsmoothed.x[entries] == bounded_direction(gradient.x[entries], step)
    end

    for width in unique((FORCING_SMOOTHING, 200.0))
        S = height_smoothing(z, faces, width)
        @test sum(S; dims = 2) ≈ ones(Nz)
        direction = descent_direction("joint", gradient, Nz, Nknots, S)
        @test all(abs.(direction.x) .<= steps .* (1 + 1e-12))
        @test all(iszero, direction.x[1:3Nz])                          # knots without a gradient stay put
        for i in 1:5                                                    # every forcing field descends on its own
            entries = (i - 1) * Nz * Nknots + 1:i * Nz * Nknots
            @test sum(gradient.x[entries] .* direction.x[entries]) < 0
        end
        @test iszero(direction.θ[.!FITTED_P3])
        @test all(!iszero, direction.θ[FITTED_P3])
        width >= 100 && @test roughness(direction.x) < roughness(unsmoothed.x) / 5
        moved = step_controls(start, direction, LARGEST_SCALE, Nz, Nknots)
        @test sum(sum(g .* c) for (g, c) in zip(gradient, moved)) < 0
        for arm in ("p3", "forcing")
            direction = descent_direction(arm, gradient, Nz, Nknots, S)
            @test iszero(arm == "p3" ? direction.x : direction.θ)
        end
    end
end
