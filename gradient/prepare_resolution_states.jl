# Compute-node setup for a fixed-domain compile benchmark, not a resolution-convergence study.
# Average the same cloudy 128² state over horizontal blocks; retain every vertical level.
using Serialization, Statistics, SHA, TOML

VERSION == v"1.13.5" || error("Use Julia 1.13.5")
Base.JLOptions().opt_level == 0 || error("Use -O0")
source = ARGS[1]
expected_sha = ARGS[2]
directory = ARGS[3]
bytes2hex(open(SHA.sha256, source)) == expected_sha || error("source state checksum differs")
saved = deserialize(source)
mkpath(directory)
states = Dict{String, Any}()

# Fraction of each of the nx coarse cells covered by each of the 128 fine cells, for nx that do not divide 128.
# Rows sum to one, so horizontal means are conserved.
function overlap_weights(nx)
    ratio = 128 / nx
    return [max(0, min(i * ratio, j) - max((i - 1) * ratio, j - 1)) / ratio for i in 1:nx, j in 1:128]
end

function overlap_average(field, nx)
    weights = overlap_weights(nx)
    return stack(weights * field[:, :, k] * weights' for k in axes(field, 3))
end

for nx in (16, 32, 48, 56, 64, 128)
    fields = Dict{String, Array{Float64, 3}}()
    divides = 128 % nx == 0
    ratio = div(128, nx)
    for (name, field) in pairs(saved.fields)
        size(field, 1) == size(field, 2) == 128 || error("unexpected horizontal shape for $name")
        all(isfinite, field) || error("nonfinite input field $name")
        if !divides
            fields[String(name)] = overlap_average(field, nx)
            # Relative to the mean magnitude, since the mean of ρw is zero to rounding.
            mean_error = abs(mean(fields[String(name)]) - mean(field))
            mean_error <= 1e-10 * mean(abs, field) || error("mean of $name not conserved")
            continue
        end
        averaged = mean(reshape(field, ratio, nx, ratio, nx, size(field, 3)); dims = (1, 3))
        fields[String(name)] = dropdims(averaged; dims = (1, 3))
    end
    path = nx == 128 ? abspath(source) : joinpath(abspath(directory), "cloudy_n$(nx).jls")
    nx == 128 || serialize(path, (; time = saved.time, fields))
    states[string(nx)] = Dict("path" => path, "sha256" => bytes2hex(open(SHA.sha256, path)),
        "dx_m" => 12800.0 / nx, "source_sha256" => expected_sha,
        "method" => nx == 128 ? "original cloudy state" :
                    divides ? "horizontal block average, vertical grid unchanged" :
                    "horizontal overlap-weighted average, vertical grid unchanged")
    println("STATE_READY nx=", nx, " dx=", 12800 / nx, " sha256=", states[string(nx)]["sha256"])
end

open(joinpath(directory, "states.toml"), "w") do io
    TOML.print(io, states; sorted = true)
end
