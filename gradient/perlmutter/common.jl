# Both experiments use the same anelastic model, microphysics, and observation operator.
VERSION == v"1.13.5" || error("Use Julia 1.13.5 for this driver")
Base.JLOptions().opt_level == 0 || error("Use -O0 for Reactant")
const OBSOP = joinpath(@__DIR__, "..", "observations")
const RADAR_V3 = joinpath(@__DIR__, "..", "radar")
const P3FULL2_SCRIPTS = joinpath(@__DIR__, "microphysics")
const OBS_FILE = get(ENV, "ATLANTIC_OBS_FILE", joinpath(input, "20160304_obs.cdf"))
const RADAR_TARGETS = get(ENV, "ATLANTIC_RADAR_TARGETS", joinpath(input, "targets_radar.jls"))
const RADAR_TABLE = get(ENV, "ATLANTIC_RADAR_TABLE", joinpath(input, "table.jls"))

using Enzyme, Reactant, Printf, Dates, TOML
using Oceananigans.Simulations: AutomaticDifferentiation
using Oceananigans.Fields: interior
using Oceananigans: prognostic_fields
include("case.jl")
include("../objective.jl")
include("compile_options.jl")
Reactant.set_default_backend("gpu")
println("BACKEND ", Reactant.XLA.default_backend())

# Calibrate warm-rain formation, collection, breakup, evaporation, and size distributions.
# Fall-speed, ice, and aerosol-activation parameters remain at their baseline values.
# The stock rain tables are constructed once; no table regeneration enters the gradient.
const P3_ENABLED = findall(p3t_enabled_mask(:warm_rain))
p3t_assert_mask(p3t_enabled_mask(:warm_rain))

@assert ATL_COMPILE_OPTIONS.sync
@assert realpath(pkgdir(Breeze)) == realpath(ENV["ATL_BREEZE"])

function stage(name)
    println("STAGE ", name, " ", Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS"), "Z")
    flush(stdout)
end
