# Shared Reactant compile options for every compile in this runner (gradient.jl entry point and test_small.jl).
#
# Oceananigans' recommended options: ext/OceananigansReactantExt/compile_options.jl,
# CliMA/Oceananigans.jl main (blob 9f4b412efcbdf703ccc1e0b05cb977cea525603e; identical text in Oceananigans 0.119.0).
# Our pinned Oceananigans 0.117.2 (tree 10751f2a) predates that helper, so the list is reproduced verbatim here
# rather than called. It sets raise = true, raise_first = true, sync = true and excludes these six patterns:
const OA_DISABLED_PASSES = ["remove_loop_carried_dependencies_from_while_load_operations",
                            "while_is_copy_simplify",
                            "loop_unswitch",
                            "while_elementwise_reduction_to_reduce",
                            "greedy_while_loop_batch_fission",
                            "zero_extent_tensor_canon"]
# Our addition: while_deadresult. Evidence so far is a replay with Reactant's defaults otherwise (no OA6): %2's 30394
# ran post_op_transpose_reshape on the captured r20 input in 1018.7 s without it vs 14999.86 s in the real compile.
const ATL_EXTRA_EXCLUDED_PASSES = ["while_deadresult"]

# Explicit, logged diagnostic sets. The default keeps all seven exclusions; nothing is dropped unless asked for.
const ATL_PASS_SETS = Dict("oa+deadresult" => vcat(OA_DISABLED_PASSES, ATL_EXTRA_EXCLUDED_PASSES),
                           "oa"            => copy(OA_DISABLED_PASSES),
                           "deadresult"    => copy(ATL_EXTRA_EXCLUDED_PASSES),
                           "none"          => String[])
const ATL_PASS_SET = get(ENV, "ATL_PASS_SET", "oa+deadresult")
haskey(ATL_PASS_SETS, ATL_PASS_SET) || error("ATL_PASS_SET=$(ATL_PASS_SET) is not one of $(sort(collect(keys(ATL_PASS_SETS))))")

# Everything lives inside the CompileOptions: when compile_options is given, Reactant ignores the macro-level
# optimize/raise/sync keywords (OptimizationPasses.jl:499-528, CompileOptions.jl:422).
const ATL_COMPILE_OPTIONS = Reactant.CompileOptions(; optimization_passes = true, raise = true, raise_first = true,
                                                      sync = true, excluded_passes = ATL_PASS_SETS[ATL_PASS_SET])

function print_compile_options(io = stdout)
    o = ATL_COMPILE_OPTIONS
    println(io, "COMPILE_OPTIONS set=", ATL_PASS_SET, " passes=", o.optimization_passes, " raise=", o.raise,
            " raise_first=", o.raise_first, " sync=", o.sync, " excluded=", join(o.excluded_passes, ","))
    ATL_PASS_SET == "oa+deadresult" || println(io, "COMPILE_OPTIONS_DIAGNOSTIC_OVERRIDE ATL_PASS_SET=", ATL_PASS_SET)
    oa = Base.find_package("Oceananigans")
    println(io, "OCEANANIGANS path=", oa === nothing ? "none" : dirname(dirname(oa)),
            " helper_present=", oa !== nothing && isfile(joinpath(dirname(dirname(oa)), "ext", "OceananigansReactantExt", "compile_options.jl")))
    println(io, "JL_OPT_LEVEL=", Base.JLOptions().opt_level)
end
