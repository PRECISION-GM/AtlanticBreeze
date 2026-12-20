# Query XLA's buffer plan after compilation, before any first-call allocation.
# The allocator's observed peak is recorded separately in the driver.
function buffer_plan(thunk)
    api = Reactant.MLIR.API
    executable = thunk.exec
    stats = Ref{api.JLCompiledMemoryStats}()
    GC.@preserve executable begin
        if executable isa Reactant.XLA.IFRT.LoadedExecutable
            api.ifrt_loaded_executable_get_compiled_memory_stats(executable.exec, stats)
        elseif executable isa Reactant.XLA.PJRT.LoadedExecutable
            api.PjRtLoadedExecutableGetCompiledMemoryStats(executable.exec, stats)
        else
            error("Unknown executable type $(typeof(executable))")
        end
    end
    plan = stats[]
    return Dict(string(k) => getfield(plan, k) for k in fieldnames(typeof(plan)))
end

function report_plan(thunk, label)
    try
        plan = buffer_plan(thunk)
        println("BUFFER_PLAN ", label, " ", plan)
        flush(stdout)
        return plan
    catch err
        # Optional instrumentation must not prevent executing the actual test.
        println("BUFFER_PLAN_UNAVAILABLE ", label, " ", sprint(showerror, err))
        return Dict("error" => sprint(showerror, err))
    end
end
