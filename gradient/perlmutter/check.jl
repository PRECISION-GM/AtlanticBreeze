# Lightweight checks with no model initialization or GPU allocation.
using Serialization, TOML, DelimitedFiles
@assert VERSION == v"1.13.5" && Base.JLOptions().opt_level == 0
include("microphysics/p3_registry.jl")
const P3_ENABLED = findall(p3t_enabled_mask(:warm_rain))
include("optimizer.jl")
@assert length(P3_ENABLED) == 17

bad_expr(e) = e isa Expr && (e.head in (:error, :incomplete) || any(bad_expr, e.args))
for (root, _, files) in walkdir(@__DIR__), file in files
    endswith(file, ".jl") || continue
    path = joinpath(root, file)
    @assert !bad_expr(Meta.parseall(read(path, String))) path
end

function test_proposals()
    gradient = (ones(Float32, 10850), ones(Float32, 14), ones(Float32, 17))
    gradient[1][2] = 0
    step = gradient_step(gradient)
    @assert iszero(step.profiles[2])
    for arm in arm_names
        u = proposal(step, arm, 1)
        @assert sum(sum(Float64.(d) .* Float64.(v))
                    for (d, v) in zip(gradient, (vec(u.profiles), u.sst, u.p3))) < 0
    end
    mktempdir() do dir
        test_loss(label, u) = label == "baseline" ? 10.0 : endswith(label, "_1") ? 10.1 : 9.9
        r = line_search(test_loss, step, dir)
        @assert all(a -> r[string(a)]["accepted"] && r[string(a)]["alpha"] == -1.0, arm_names)
        save_controls(dir, proposal(step, :joint, 1))
    end
end

test_proposals()
println("Syntax and synthetic optimizer checks passed.")
