# Reactant compile options for atlantic_breeze_gradient_test.jl.
#
# Default: Oceananigans' recommended options, ext/OceananigansReactantExt/compile_options.jl at
# CliMA/Oceananigans.jl bf8acf7598d740f54fb1c9494a9a6052060927cb (Oceananigans 0.120.0; same list as 0.119.0):
# raise = true, raise_first = true, sync = true, the default :all optimization passes, and these six exclusions.
# When the loaded Oceananigans provides the helper, compile options come from it and must match this list;
# older Oceananigans (the r24 snapshot pins 0.117.2) predates the helper, so the list is reproduced verbatim.
const OA_DISABLED_PASSES = ["remove_loop_carried_dependencies_from_while_load_operations",
                            "while_is_copy_simplify",
                            "loop_unswitch",
                            "while_elementwise_reduction_to_reduce",
                            "greedy_while_loop_batch_fission",
                            "zero_extent_tensor_canon"]
# r24 addition, now opt-in: while_deadresult. Evidence so far is a replay with Reactant's defaults otherwise (no OA6):
# %2's 30394 ran post_op_transpose_reshape on the captured r20 input in 1018.7 s without it vs 14999.86 s in the real compile.
const ATL_EXTRA_EXCLUDED_PASSES = ["while_deadresult"]

# Explicit, logged diagnostic sets. "oa" is exactly Oceananigans' helper; r24 timings used "oa+deadresult".
const ATL_PASS_SETS = Dict("oa"            => copy(OA_DISABLED_PASSES),
                           "oa+deadresult" => vcat(OA_DISABLED_PASSES, ATL_EXTRA_EXCLUDED_PASSES),
                           "deadresult"    => copy(ATL_EXTRA_EXCLUDED_PASSES),
                           "none"          => String[])
# Excluded in every set, on top of the chosen one.
const ATL_ALWAYS_EXCLUDED_PASSES = ["transpose_broadcast_in_dim_to_broadcast_in_dim",
                                    "select_comp_iota_to_dus"]
const ATL_PASS_SET = get(ENV, "ATL_PASS_SET", "oa")
haskey(ATL_PASS_SETS, ATL_PASS_SET) || error("ATL_PASS_SET=$(ATL_PASS_SET) is not one of $(sort(collect(keys(ATL_PASS_SETS))))")

const OCEANANIGANS_REACTANT_EXT = let Oceananigans = get(Base.loaded_modules, Base.PkgId(Base.UUID("9e8cae18-63c1-5223-a75c-80ca9d6e9a09"), "Oceananigans"), nothing)
    Oceananigans === nothing ? nothing : Base.get_extension(Oceananigans, :OceananigansReactantExt)
end
const OA_HELPER_PRESENT = OCEANANIGANS_REACTANT_EXT !== nothing && isdefined(OCEANANIGANS_REACTANT_EXT, :reactant_compile_options)

# ATL_DISABLE_PASS_GROUPS: comma-separated Reactant pass groups to switch off for a diagnostic compile, each the
# middle of a CompileOptions flag disable_<group>_passes (e.g. "pad_optimization,concat_to_batch,loop_raising,
# licm_optimization"). Empty by default.
const ATL_DISABLED_PASS_GROUPS = filter(!isempty, strip.(split(get(ENV, "ATL_DISABLE_PASS_GROUPS", ""), ",")))
const ATL_GROUP_FLAGS = let flags = map(g -> Symbol("disable_", g, "_passes"), ATL_DISABLED_PASS_GROUPS)
    for flag in flags
        flag in fieldnames(Reactant.CompileOptions) || error("ATL_DISABLE_PASS_GROUPS: $flag is not a Reactant.CompileOptions field")
    end
    NamedTuple{Tuple(flags)}(ntuple(_ -> true, length(flags)))
end

# ATL_STRIP=none keeps Julia file and line locations through to XLA, so HLO and buffer-assignment dumps can be
# traced back to model code. Reactant strips them by default (strip = :all).
const ATL_STRIP = Symbol(get(ENV, "ATL_STRIP", "all"))
ATL_STRIP in (:all, :none) || error("ATL_STRIP=$(ATL_STRIP) is not all or none")
const ATL_STRIP_FLAGS = ATL_STRIP === :all ? (;) : (; strip = ATL_STRIP)

# Everything lives inside the CompileOptions: when compile_options is given, Reactant ignores the macro-level
# optimize/raise/sync keywords (OptimizationPasses.jl:499-528, CompileOptions.jl:422).
const ATL_COMPILE_OPTIONS = if OA_HELPER_PRESENT
    OCEANANIGANS_REACTANT_EXT.disabled_passes == OA_DISABLED_PASSES ||
        error("Oceananigans' disabled_passes differ from the reproduced bf8acf7 list: $(OCEANANIGANS_REACTANT_EXT.disabled_passes)")
    OCEANANIGANS_REACTANT_EXT.reactant_compile_options(; excluded_passes = vcat(ATL_PASS_SETS[ATL_PASS_SET], ATL_ALWAYS_EXCLUDED_PASSES),
                                                       ATL_GROUP_FLAGS..., ATL_STRIP_FLAGS...)
else
    Reactant.CompileOptions(; optimization_passes = true, raise = true, raise_first = true,
                              sync = true, excluded_passes = vcat(ATL_PASS_SETS[ATL_PASS_SET], ATL_ALWAYS_EXCLUDED_PASSES),
                              ATL_GROUP_FLAGS..., ATL_STRIP_FLAGS...)
end

function print_compile_options(io = stdout)
    o = ATL_COMPILE_OPTIONS
    println(io, "COMPILE_OPTIONS set=", ATL_PASS_SET, " passes=", o.optimization_passes, " raise=", o.raise,
            " raise_first=", o.raise_first, " sync=", o.sync, " excluded=", join(o.excluded_passes, ","))
    ATL_PASS_SET == "oa" || println(io, "COMPILE_OPTIONS_DIAGNOSTIC_OVERRIDE ATL_PASS_SET=", ATL_PASS_SET)
    isempty(ATL_GROUP_FLAGS) || println(io, "COMPILE_OPTIONS_DISABLED_GROUPS ",
                                        join((string(f, "=", getfield(o, f)) for f in keys(ATL_GROUP_FLAGS)), " "))
    ATL_STRIP === :all || println(io, "COMPILE_OPTIONS_STRIP ", o.strip)
    oa = Base.find_package("Oceananigans")
    println(io, "OCEANANIGANS path=", oa === nothing ? "none" : dirname(dirname(oa)), " helper_used=", OA_HELPER_PRESENT)
    println(io, "REACTANT version=", pkgversion(Reactant), " while_unroll_threshold=", Reactant.Compiler.WHILE_UNROLL_THRESHOLD[])
    println(io, "JL_OPT_LEVEL=", Base.JLOptions().opt_level)
end
