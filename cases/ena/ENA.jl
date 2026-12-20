# March 2016 case operators shared by the forward and gradient drivers.
# Adapted from Breeze.jl's experimental LASSO example. See NOTICE and LICENSE.
module ENA

using Breeze
using Oceananigans
using Random: MersenneTwister
using Oceananigans: FieldTimeSeries
using Breeze.Microphysics.PredictedParticleProperties: CloudDroplets, AerosolActivation,
                                                       AerosolMode, activated_number

include("forcing.jl")
include("ocean_fluxes.jl")
include("microphysics.jl")

# The input profiles use increasing heights or times, with constant endpoint values.
function interpolate_profile(x, y, ξ)
    ξ ≤ first(x) && return first(y)
    ξ ≥ last(x) && return last(y)
    i = searchsortedlast(x, ξ)
    w = (ξ - x[i]) / (x[i+1] - x[i])
    return (1 - w) * y[i] + w * y[i+1]
end

function sounding_profiles(initial)
    z, p, θ, qᵗ, u, v = eachcol(initial[:, 1:6])
    surface_pressure = p[1] * exp(9.80665 * z[1] / (287.05 * θ[1] * (p[1] / 1e5)^0.2857))
    return (; z, θ, qᵗ, u, v, surface_pressure)
end

function sounding_reference_state(grid, profiles, constants)
    return ReferenceState(grid, constants;
                          base_pressure = profiles.surface_pressure,
                          potential_temperature = z -> interpolate_profile(profiles.z, profiles.θ, z),
                          vapor_mass_fraction = z -> interpolate_profile(profiles.z, profiles.qᵗ, z))
end

# The sounding provides dry potential temperature and total water mass fraction.
# Start condensate-free. SAM uses the same random draw for T and q at each cell.
function initial_fields(grid, profiles, pressure)
    Nx, Ny, Nz = size(grid)
    column(x) = reshape(x, 1, 1, Nz)
    rng = MersenneTwister(3042016)
    perturbation = zeros(Nx, Ny, Nz)
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        r = 2 * rand(rng) - 1
        perturbation[i, j, k] = profiles.z[k] ≤ 600 ? r : 0.0
    end
    temperature = profiles.θ .* (pressure ./ 1e5) .^ 0.2857
    T = column(temperature) .+ 0.1 .* perturbation
    qᵛ = max.(0, column(profiles.qᵗ) .+ 0.025e-3 .* perturbation)
    u = repeat(column(profiles.u), Nx, Ny, 1)
    v = repeat(column(profiles.v), Nx, Ny, 1)
    return (; T, qᵛ, u, v)
end

end # module ENA
