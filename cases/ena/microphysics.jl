# Adapted for the March ENA interval from the LASSO example. See NOTICE and LICENSE.
# LASSO mode concentrations (cm⁻³) are converted to per-kg numbers using
# the density at the first level. Apply the 0.3% supersaturation cap to
# the initial mode populations, then evolve aerosol prognostically.
function lasso_aerosol(; setting = :aer1, reference_density, maximum_supersaturation = nothing,
                         aerosol_density = 1790, molecular_weight_aerosol = 0.115, vant_hoff_factor = 3,
                         mass_fraction_soluble = 1)
    modes = lasso_aerosol_modes(; setting, reference_density, maximum_supersaturation,
                                aerosol_density, molecular_weight_aerosol, vant_hoff_factor, mass_fraction_soluble)
    return AerosolActivation(modes...; prognostic = true)
end

function lasso_aerosol_modes(; setting, reference_density, maximum_supersaturation, chemistry...)
    N₁, N₂ = setting === :aer1 ? (138.0, 140.5) :
             setting === :aer2 ? (276.0, 281.0) :
             setting === :aer3 ? (552.0, 562.0) :
             throw(ArgumentError("unknown LASSO aerosol setting $setting (aer1, aer2, aer3)"))
    geometry = ((; mean_radius = 0.018e-6, geometric_std = 1.53), (; mean_radius = 0.066e-6, geometric_std = 1.78))
    fractions = isnothing(maximum_supersaturation) ? (1.0, 1.0) :
        Tuple(activated_fraction(g.mean_radius, g.geometric_std, maximum_supersaturation; chemistry...) for g in geometry)
    n₁ = fractions[1] * 1e6 * N₁ / reference_density
    n₂ = fractions[2] * 1e6 * N₂ / reference_density
    return (AerosolMode(; number_mixing_ratio = n₁, geometry[1]..., chemistry...),
            AerosolMode(; number_mixing_ratio = n₂, geometry[2]..., chemistry...))
end

function activated_fraction(mean_radius, geometric_std, S; T = 285.0, aerosol_density = 1790, molecular_weight_aerosol = 0.115,
                            vant_hoff_factor = 3, mass_fraction_soluble = 1, osmotic_potential = 1)
    mode = AerosolMode(Float64; number_mixing_ratio = 1.0, mean_radius, geometric_std, aerosol_density,
                       molecular_weight_aerosol, vant_hoff_factor, mass_fraction_soluble, osmotic_potential)
    return activated_number(mode, AerosolActivation(mode), Float64(T), Float64(S))
end


specific_prognostic_names(microphysics) =
    Tuple(Symbol(string(ρname)[nextind(string(ρname), 1):end])
          for ρname in Breeze.AtmosphereModels.prognostic_field_names(microphysics))

# Plain WENO for energy, bounded WENO for water mass, positivity for moments.
function scalar_advection_schemes(order, microphysics, moisture_name)
    weno = WENO(; order)
    bounded = WENO(; order, bounds = (0, 1))
    positive = WENO(; order, bounds = (0.0, Inf))
    moisture = Symbol("ρ", moisture_name)
    names = (:ρθ, moisture, Breeze.AtmosphereModels.prognostic_field_names(microphysics)...)
    schemes = map(names) do name
        name === :ρθ && return weno
        (name === moisture || startswith(string(name), "ρq")) ? bounded : positive
    end
    return NamedTuple{names}(schemes)
end
