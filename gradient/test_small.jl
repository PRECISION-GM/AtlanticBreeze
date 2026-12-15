# Bounded first compile test of gradient.jl at small nx and a shortened window (engineering probe,
# not the calibration objective's 90-minute window), starting from the spun-up n8 window state. Checks: finite, nonzero gx/gs/gθ; compiled cost J
# equals the gradient call's J; central finite differences on a few coordinates of each block.
#
#   julia +1.12.7 -O0 --project=<env> test_small.jl <input> <nx> <minutes> <checkpoint budget>

include("gradient.jl")
using Printf, CUDA
using Dates
# Flush after every stage print and stamp it (the log is block-buffered when redirected).
stage_mark(tag) = (println("STAGE_TIME ", tag, " ", Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS"), "Z"); flush(stdout); flush(stderr))

const WINDOW_STATE_N8 = get(ENV, "ATLANTIC_WINDOW_STATE_N8", "/shared/greg_aeolus_earth/compile-src/cand-1212-p3full/ic/window_state_n8_74f0fa9.jls")
const WINDOW_STATE_N8_SHA256 = "846a3d9b8aaced86be096bae00f1db46b942f4401168816905681bbeb8c52f2d"

function print_allocator(label)
    stats = try
        Reactant.XLA.allocatorstats()
    catch
        nothing
    end
    stats === nothing ? println("MEMORY $label allocator stats unavailable") :
        @printf "MEMORY %s in_use_GiB=%.3f peak_GiB=%.3f (process peak so far)\n" label stats.bytes_in_use / 2^30 stats.peak_bytes_in_use / 2^30
        stage_mark("MEMORY")
end

# r24: compile options come from compile_options.jl (included by gradient.jl), shared with the real entry point.


function test_small(input, nx, minutes, budget)
    println("JL_OPT_LEVEL=", Base.JLOptions().opt_level)
    stage_mark("JL_OPT_LEVEL")
    Base.JLOptions().opt_level == 0 || error("this test must run at -O0")
    println("COMPILE_ENV ", join(("$k=$(get(ENV, k, "unset"))" for k in ("REACTANT_TINY_CACHE", "REACTANT_TINY_HOST", "REACTANT_TINY_STATS", "REACTANT_DEDUPE_RAISED", "XLA_FLAGS", "XLA_REACTANT_GPU_PREALLOCATE")), " "))
    stage_mark("COMPILE_ENV")
    print_compile_options()
    case = build_case_on_device(input; nx, state_file = WINDOW_STATE_N8, state_sha256 = WINDOW_STATE_N8_SHA256, window = 60.0 * minutes)
    ρ = reshape(Array(interior(case.model.dynamics.reference_state.density, 1, 1, :)), 1, 1, :)
    qcl = Array(interior(case.model.microphysical_fields.ρqᶜˡ)) ./ ρ
    @printf "STATE t0=%.1f cloudy_cells=%d (ρqᶜˡ/ρ > 1e-5)\n" case.t0 count(>(1e-5), qcl)
    stage_mark("STATE")
    increments0 = maximum(abs, rain_table_increments(ones(10), rain_table_quadrature(; device = identity)))
    @printf "TABLE increments_at_theta0_maxabs=%.3g\n" increments0
    stage_mark("TABLE")
    increments0 == 0 || error("rain-table increments are not zero at θ = 0")
    Δt = case.config["dt"]
    # Probe objective: windows of 5 minutes with no spin-up exclusion, so a short run has support in
    # every block. Same operators and loss code as the calibration objective; not the calibration windows.
    spec = SpecV21(; width_h = min(5, minutes / 2) / 60)
    objective = freeze_objective(case; Δt, spec)
    simulation = Simulation(case.model; Δt, stop_time = case.t0 + case.window + last(RADAR_OFFSETS), verbose = false,
                            automatic_differentiation = AutomaticDifferentiation(checkpointing = budget == 0 ? false : Reactant.Binomial(budget)))
    @printf "COMPILED_STEPS stop_iteration=%s stop_time=%s (window + radar tail)\n" string(simulation.stop_iteration) string(simulation.stop_time)
    stage_mark("COMPILED_STEPS")
    simulation.callbacks[:case] = Callback(CaseState(case.handles, objective.constants, objective.records), IterationInterval(1))
    initial = map(f -> copy(parent(f)), prognostic_fields(case.model))
    Nz = length(case.z)
    Nt = size(parent(case.handles.series.T), 4)
    frozen = (; references = case.references, targets = objective.targets, radar_targets = objective.radar_targets,
                shape = (Nz, Nt), interior_z = 6:Nz + 5, Δt, t0 = case.t0, p3_enabled = P3_ENABLED,
                fall_law = collect(P3F2_LAW_IDX), rain_quadrature = rain_table_quadrature())
    x = Reactant.to_rarray(zeros(length(CONTROL_FIELDS) * Nz * Nt))
    s = Reactant.to_rarray(zeros(length(case.handles.sst)))
    θ = Reactant.to_rarray(zeros(length(P3_ENABLED)))
    @printf "HEADER nx=%d minutes=%d record_steps=%d budget=%d controls x=%d s=%d θ=%d\n" nx minutes round(Int, 60minutes / Δt) budget length(x) length(s) length(θ)
    stage_mark("HEADER")

    stage_mark("COMPILE_START cost")
    t = @elapsed compiled_cost = @compile compile_options = ATL_COMPILE_OPTIONS cost(x, s, θ, simulation, initial, frozen)
    @printf "COMPILE cost_s=%.1f\n" t
    stage_mark("COMPILE")
    print_allocator("after cost compile")
    # The checkpoint attributes are read from the MLIR modules Reactant dumps during the real gradient compile
    # (no separate @code_hlo trace). Dumps go to node-local scratch; only the first module carrying them is kept.
    dumpdir = get(ENV, "MLIR_DUMP_DIR", mktempdir())
    mkpath(dumpdir)
    Reactant.MLIR.IR.DUMP_MLIR_DIR[] = dumpdir
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
    stage_mark("COMPILE_START gradient")
    t = @elapsed compiled_gradient = @compile compile_options = ATL_COMPILE_OPTIONS cost_and_gradient(x, s, θ, simulation, initial, frozen)
    @printf "COMPILE gradient_s=%.1f (with MLIR dumps)\n" t
    stage_mark("COMPILE")
    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = false
    dumps = sort(filter(f -> endswith(f, ".mlir"), readdir(dumpdir; join = true)))   # module_NNN_ counter order
    @printf "MLIR_DUMPS count=%d total_MB=%.1f (written during the gradient compile; inflates gradient_s)\n" length(dumps) sum(filesize, dumps; init = 0) / 2^20
    carrier = findfirst(f -> occursin("enzyme.enable_checkpointing", read(f, String)), dumps)
    if carrier === nothing
        @printf "CHECKPOINT_ATTR enable_checkpointing=0 binomial=0 (none of %d dumped modules)\n" length(dumps)
    else
        text = read(dumps[carrier], String)
        @printf "CHECKPOINT_ATTR enable_checkpointing=%d binomial=%d module=%s (%d of %d dumped modules)\n" count("enzyme.enable_checkpointing", text) count("binomial_checkpointing", text) basename(dumps[carrier]) carrier length(dumps)
        haskey(ENV, "RESULT_DIR") && cp(dumps[carrier], joinpath(ENV["RESULT_DIR"], "checkpoint-module-" * basename(dumps[carrier])); force = true)
    end
    stage_mark("CHECKPOINT_ATTR")

    J = Float64(compiled_cost(x, s, θ, simulation, initial, frozen))
    print_allocator("after cost call")
    records = map(Array, simulation.callbacks[:case].func.records)               # final readback (I/O)
    @printf "STEPS executed=%d expected=%d (window + %d s radar tail, at Δt = %g)\n" Int(simulation.model.clock.iteration) round(Int, (case.window + last(RADAR_OFFSETS)) / Δt) last(RADAR_OFFSETS) Δt
    stage_mark("STEPS")
    _, blocks = trajectory_loss(records, objective.targets, map(t -> map(Array, t), objective.radar_targets))
    println("BLOCKS ", join(("$k=$(round(Float64(v), sigdigits = 6))" for (k, v) in pairs(blocks)), " "))
    stage_mark("BLOCKS")
    @printf "SUPPORT records=%d radar_cells V=%d W=%d Z=%d\n" length(records.L) sum(Array(objective.radar_targets.masks.V)) sum(Array(objective.radar_targets.masks.W)) sum(Array(objective.radar_targets.masks.Z_dB))
    stage_mark("SUPPORT")
    t = @elapsed (J₂, gx, gs, gθ) = compiled_gradient(x, s, θ, simulation, initial, frozen)
    J₂ = Float64(J₂)
    print_allocator("after gradient call")
    # Warm calls (inputs and simulation already on the device) inside CUDA profiler ranges, so nsys
    # (--capture-range=cudaProfilerApi) records only the transfers during these calls.
    CUDA.@profile external = true compiled_gradient(x, s, θ, simulation, initial, frozen)
    println("PROFILED_RANGE 1 = warm cost_and_gradient")
    stage_mark("PROFILED_RANGE")
    CUDA.@profile external = true compiled_cost(x, s, θ, simulation, initial, frozen)
    println("PROFILED_RANGE 2 = warm cost (control)")
    stage_mark("PROFILED_RANGE")
    gx, gs, gθ = Array(gx), Array(gs), Array(gθ)
    finite = all(isfinite, gx) && all(isfinite, gs) && all(isfinite, gθ)
    nonzero = any(!iszero, gx) && any(!iszero, gs) && any(!iszero, gθ)
    @printf "GRADIENT run_s=%.1f J=%.12g J_gradient=%.12g equal=%s |gx|=%.4g |gs|=%.4g |gθ|=%.4g finite=%s nonzero=%s\n" t J J₂ (J == J₂) sqrt(sum(abs2, gx)) sqrt(sum(abs2, gs)) sqrt(sum(abs2, gθ)) finite nonzero
    stage_mark("GRADIENT")

    # Central differences inside the window: forcing T and q at a boundary-layer level (~500 m) at the
    # forcing knot after t0 (the window lies between it and the previous knot), that SST knot, and P3
    # autoconversion. 0/0 is reported as uninformative, not as agreement.
    times = Array(case.handles.times)
    knot = findfirst(>(case.t0), times)
    level = argmin(abs.(case.z .- 500))
    i_T = (knot - 1) * Nz + level
    i_q = Nz * Nt + i_T
    function fd(which, i, ε)
        xp, sp, θp = Array(x), Array(s), Array(θ)
        xm, sm, θm = copy(xp), copy(sp), copy(θp)
        target_p, target_m = which === :x ? (xp, xm) : which === :s ? (sp, sm) : (θp, θm)
        target_p[i] += ε
        target_m[i] -= ε
        Jp = compiled_cost(Reactant.to_rarray(xp), Reactant.to_rarray(sp), Reactant.to_rarray(θp), simulation, initial, frozen)
        Jm = compiled_cost(Reactant.to_rarray(xm), Reactant.to_rarray(sm), Reactant.to_rarray(θm), simulation, initial, frozen)
        return (Float64(Jp) - Float64(Jm)) / 2ε
    end
    checks = ((:x, i_T, gx, (1e-6, 1e-7)),                       # T forcing (K/s)
              (:x, i_q, gx, (1e-9, 1e-10)),                      # q forcing (kg/kg/s)
              (:s, knot, gs, (0.05, 0.0125)),                    # SST knot (K)
              (:θ, findfirst(==(p3t_index("autoconversion_coefficient")), P3_ENABLED), gθ, (0.01, 0.003)))
    for (which, i, g, εs) in checks
        for ε in εs
            d = fd(which, i, ε)
            note = g[i] == 0 && d == 0 ? " UNINFORMATIVE (0/0)" : ""
            @printf "FD %s[%d] ε=%.3g AD=%.6g FD=%.6g rel=%.3g%s\n" which i ε g[i] d abs(g[i] - d) / max(abs(d), eps()) note
            stage_mark("FD")
        end
    end
    @printf "SUMMARY finite=%s nonzero=%s J_equal=%s\n" finite nonzero (J == J₂)
    return nothing
end

test_small(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4] == "none" ? 0 : parse(Int, ARGS[4]))
