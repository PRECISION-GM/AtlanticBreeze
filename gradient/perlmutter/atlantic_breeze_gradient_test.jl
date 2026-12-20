# Compile and measure the mixed-precision loss and its derivatives on one A100.
include("short_window.jl")

function cost_and_gradient(x, s, θ, simulation, initial, frozen)
    mode = Enzyme.set_strong_zero(Enzyme.ReverseWithPrimal)
    result = Enzyme.gradient(mode, cost, x, s, θ, simulation, Enzyme.Const(initial), Enzyme.Const(frozen))
    return result.val, result.derivs[1], result.derivs[2], result.derivs[3]
end

stage("first_cost")
measurements["cost_first_s"] = @elapsed J = compiled_cost(x, s, θ, simulation, initial, frozen)
measurements["J"] = Float64(J)
save_measurements()
@assert isfinite(measurements["J"])
stage("warm_cost")
measurements["cost_warm_s"] = Float64[]
measurements["cost_repeats"] = Float64[]
for i in 1:1
    elapsed = @elapsed repeated_cost = compiled_cost(x, s, θ, simulation, initial, frozen)
    push!(measurements["cost_warm_s"], elapsed)
    push!(measurements["cost_repeats"], Float64(repeated_cost))
    save_measurements()
end
record_peak!("peak_bytes_after_cost")

measurements["forward_repeat_maxabs"] = maximum(abs.(measurements["cost_repeats"] .- measurements["J"]))
save_measurements()
@assert all(isfinite, measurements["cost_repeats"])
stage("compile_gradient")
measurements["gradient_compile_s"] = @elapsed compiled_gradient = @compile compile_options = ATL_COMPILE_OPTIONS cost_and_gradient(x, s, θ, simulation, initial, frozen)
save_measurements()


plan = report_plan(compiled_gradient, "gradient")
measurements["gradient_plan"] = plan
save_measurements()
if get(plan, "temp_size_in_bytes", 0) > measurements["device_capacity_bytes"]
    stage("GRADIENT_TEMP_EXCEEDS_PHYSICAL_MEMORY")
    exit(42)
end
stage("first_gradient")
measurements["gradient_first_s"] = @elapsed (J_gradient, gx, gs, gθ) = compiled_gradient(x, s, θ, simulation, initial, frozen)
save_measurements()
measurements["J_gradient"] = Float64(J_gradient)
measurements["primal_abs_difference"] = abs(measurements["J"] - measurements["J_gradient"])
reference_gradients = map(Array, (gx, gs, gθ))
measurements["finite_gradient"] = all(v -> all(isfinite, v), reference_gradients)
measurements["gradient_norms"] = [sqrt(sum(abs2, Float64.(g))) for g in reference_gradients]
serialize(joinpath(output, "gradient.jls"), (; gradients = reference_gradients,
    z = case.z, knots = Array(case.handles.times), fields = keys(CONTROL_FIELDS), names = measurements["p3_controls"]))
record_peak!("peak_device_bytes")

measurements["gradient_types"] = [string(eltype(g)) for g in reference_gradients]
save_measurements()
@assert measurements["finite_gradient"] && isfinite(measurements["J_gradient"])
stage("warm_gradient")
measurements["gradient_warm_s"] = Float64[]
measurements["gradient_repeat_maxabs"] = Float64[]
measurements["gradient_cost_repeats"] = Float64[]
for i in 1:1
    elapsed = @elapsed repeated = compiled_gradient(x, s, θ, simulation, initial, frozen)
    push!(measurements["gradient_warm_s"], elapsed)
    push!(measurements["gradient_cost_repeats"], Float64(first(repeated)))
    errors = map((g, ref) -> maximum(abs, Array(g) .- ref), Base.tail(repeated), reference_gradients)
    push!(measurements["gradient_repeat_maxabs"], maximum(errors))
    save_measurements()
end
record_peak!("peak_device_bytes")
measurements["complete"] = true
save_measurements()
@printf "J = %.10g (gradient call: %.10g)\n" Float64(J) Float64(J_gradient)
@printf "COMPILE cost=%.1f s gradient=%.1f s\n" measurements["cost_compile_s"] measurements["gradient_compile_s"]
println("RESULT ", abspath(result_file))

if get(ENV, "ATLANTIC_CHECK_GRADIENT", "false") == "true"
    include("gradient_checks.jl")
    check_gradient(compiled_cost, x, s, θ, gx, gs, gθ, case, simulation, initial, frozen)
    measurements["fd_complete"] = true
    save_measurements()
end
