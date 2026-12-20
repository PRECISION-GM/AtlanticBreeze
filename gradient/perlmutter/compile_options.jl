# Use Oceananigans' options for both the trajectory and its gradient.
import Oceananigans, Reactant

const OA_REACTANT = Base.get_extension(Oceananigans, :OceananigansReactantExt)
const OA_DISABLED_PASSES = OA_REACTANT.reactant_compile_options().excluded_passes

# Also disable the expensive while-dead-result rewrite for this trajectory.
const ATL_EXTRA_EXCLUDED_PASSES = ["while_deadresult"]

# Explicit, logged diagnostic sets. The default keeps all seven exclusions; nothing is dropped unless asked for.
const ATL_PASS_SETS = Dict("oa+deadresult" => vcat(OA_DISABLED_PASSES, ATL_EXTRA_EXCLUDED_PASSES),
                           "oa"            => copy(OA_DISABLED_PASSES),
                           "deadresult"    => copy(ATL_EXTRA_EXCLUDED_PASSES),
                           "none"          => String[])
const ATL_PASS_SET = get(ENV, "ATL_PASS_SET", "oa+deadresult")
haskey(ATL_PASS_SETS, ATL_PASS_SET) || error("ATL_PASS_SET=$(ATL_PASS_SET) is not one of $(sort(collect(keys(ATL_PASS_SETS))))")

const ATL_COMPILE_OPTIONS = OA_REACTANT.reactant_compile_options(;
    optimization_passes = true,
    unroll_threshold = 2,  # Preserve the traced loop over the three SSP RK3 stages.
    excluded_passes = ATL_PASS_SETS[ATL_PASS_SET])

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
