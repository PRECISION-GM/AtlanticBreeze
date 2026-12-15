# Compute-only preflight of r24's shared compile options (the same compile_options.jl gradient.jl includes):
# effective options, Oceananigans path, seeded cost/gradient checks against host references, and (from the
# pipelines.tsv the sbatch counts) the absence of all seven excluded pattern names.
using Reactant, Random
include("compile_options.jl")
print_compile_options()
function costloop(x)
    y = x
    @trace for i in 1:5
        y = y .* 1.01 .+ sin.(y)
    end
    return sum(y .^ 2)
end
Random.seed!(1); xh = rand(16); x = Reactant.to_rarray(xh)
f = @compile compile_options = ATL_COMPILE_OPTIONS costloop(x)
J = Float64(f(x)); Jref = costloop(xh)
println("PREFLIGHT_COST J=", J, " ref=", Jref, " relerr=", abs(J - Jref) / abs(Jref))
g(x) = Reactant.Enzyme.gradient(Reactant.Enzyme.Reverse, costloop, x)
fg = @compile compile_options = ATL_COMPILE_OPTIONS g(x)
# fresh input: the compiled toy writes its loop result back into the argument buffer (x after f(x) != xh), so the
# first version took the gradient at the mutated point (30557: relerr 1.0 in both arms). Debug 30560 confirmed AD = FD.
x2 = Reactant.to_rarray(xh)
gx = Array(fg(x2)[1])
println("PREFLIGHT_INPUT_WRITEBACK changed=", Array(x) != xh)
h = 1e-6; fd = [(costloop(xh .+ h .* (1:16 .== i)) - costloop(xh .- h .* (1:16 .== i))) / 2h for i in 1:16]
println("PREFLIGHT_GRADIENT maxrelerr_vs_central_FD=", maximum(abs.(gx .- fd)) / maximum(abs.(fd)), " finite=", all(isfinite, gx))
