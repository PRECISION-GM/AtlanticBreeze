# Run on a compute node: julia -O0 --startup-file=no check_warm_rain.jl
# Checks the calibration coordinates and parameter reset, without a model compile.
using Test
include("microphysics/p3_registry.jl")

Base.JLOptions().opt_level == 0 || error("run this check with -O0")

@testset "Warm-rain controls with fixed sedimentation" begin
    mask = p3t_enabled_mask(:warm_rain)
    enabled = findall(mask)
    @test count(mask) == 17
    @test p3t_assert_mask(mask)
    @test !mask[P3T_I_JOINT]
    @test !any(mask[P3F2_LAW_IDX])
    @test !mask[p3t_index("fall_speed_density_correction_exponent")]
    @test all(!mask[p3t_index(name)] for name in
              ("activation_timescale", "activated_droplet_radius", "activation_supersaturation_threshold"))
    @test all(!occursin("ice", P3T_NAMES[i]) for i in enabled)
    @test mask[p3t_index("autoconversion_coefficient")]
    @test mask[p3t_index("rain_ventilation_reynolds_coefficient")]

    theta = collect(range(-0.01, 0.01; length = length(enabled)))
    leaf = fill(7.0, P3T_LEAF_N) # A reused model may contain previous candidate values.
    p3t_set_warm_rain!(leaf, theta, enabled)
    @test leaf[enabled] ≈ exp.(theta)
    @test all(==(1), leaf[findall(.!mask)])
    @test all(iszero, leaf[P3T_N + 1:end])

    full_theta = zeros(P3T_N)
    full_theta[enabled] .= theta
    @test p3t_assert_training_step(zeros(P3T_N), full_theta, mask)
    changed_fall_speed = copy(full_theta)
    changed_fall_speed[P3T_I_JOINT] = 0.01
    @test_throws ErrorException p3t_assert_training_step(full_theta, changed_fall_speed, mask)

    p3t_set_warm_rain!(leaf, zero.(theta), enabled)
    @test leaf == vcat(ones(P3T_N), zeros(3 * P3F2_NT))
    @test_throws DimensionMismatch p3t_set_warm_rain!(leaf, theta[1:end-1], enabled)
end

for file in ("atlantic_breeze_gradient_test.jl", "case.jl", "objective.jl", "gradient_checks.jl", "prepare_resolution_states.jl", "microphysics/p3_registry.jl")
    Meta.parseall(read(joinpath(@__DIR__, file), String); filename = file)
    println("PARSE_OK ", file)
end
