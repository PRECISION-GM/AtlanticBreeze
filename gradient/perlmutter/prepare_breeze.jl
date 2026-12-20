# Give each run its own copy of Breeze for RK3 checkpointing.
# Run this on a compute node with the checked-in project active.
using Pkg, SHA
@assert VERSION == v"1.13.5" && Base.JLOptions().opt_level == 0
@assert realpath(Base.active_project()) == realpath(joinpath(@__DIR__, "Project.toml"))
Pkg.instantiate(; allow_autoprecomp = false)

destination = only(ARGS)
breeze = joinpath(destination, "Breeze")
source = dirname(dirname(Base.find_package("Breeze")))
cp(source, breeze)
stage_file = joinpath(breeze, "ext", "BreezeReactantExt", "Timesteppers.jl")
digest(path) = bytes2hex(open(SHA.sha256, path))
@assert digest(stage_file) == "2cda5443974b638280fae5e48f7a8f231bdfabe63d17ad25e38a91b3bcb85711"
stages = read(stage_file, String)
stages = replace(stages, "using Reactant: TracedRNumber," => "using Reactant: Binomial, TracedRNumber,")
loop = "@trace mincut=true checkpointing=false track_numbers=false for stage in 1:3"
@assert count(loop, stages) == 2
# Only the first of the two traced RK3 loops is used by this configuration.
patched = replace(stages, loop => replace(loop, "checkpointing=false" => "checkpointing=Binomial(2)"); count = 1)
chmod(stage_file, 0o644)
write(stage_file, patched)
@assert digest(stage_file) == "8cd2c2bcaefa9a02b7d3140a3e280a6123203fa78b6c7ab012882d6ef9c60bd6"

# Retain the locked dependencies. Only Breeze resolves to the run-local source.
environment = mkdir(joinpath(destination, "environment"))
for name in ("Project.toml", "Manifest.toml")
    cp(joinpath(@__DIR__, name), joinpath(environment, name))
end
Pkg.activate(environment)
Pkg.develop(; path = breeze, preserve = Pkg.PRESERVE_ALL)
@assert realpath(dirname(dirname(Base.find_package("Breeze")))) == realpath(breeze)
