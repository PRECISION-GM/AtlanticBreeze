# ATLANTIC_STAGE_ROUNDING=stochastic: stochastic rounding of the Float32 stage updates, in a form Enzyme can reverse.
#
# Breeze's default stage update rounds to nearest and drops slow tendencies: at Δt = 1 s even one ulp of ρθ per step
# (about 3e-5 K/s) is almost entirely lost. Breeze's own StochasticRounding returns nextfloat(s) or prevfloat(s) where it
# rounds away from the nearest value s = a + b; Enzyme has no adjoint for the integer-to-float bit cast behind those. Here
# the result is s plus a one-ulp correction, so the derivative is that of a + b whichever way the sum is rounded.
using Breeze.RoundingTreatments: RoundingTreatments, AbstractRoundingTreatment, random_bits
using Reactant: Reactant

struct DifferentiableStochasticRounding <: AbstractRoundingTreatment
    seed :: UInt32
end

rounding_bits(x::Integer) = x % UInt32
rounding_bits(x::Reactant.TracedRNumber) = Reactant.Ops.convert(Reactant.TracedRNumber{UInt32}, x)

RoundingTreatments.rounding_key(r::DifferentiableStochasticRounding, iteration, stage, field) =
    (r.seed, rounding_bits(iteration), (stage % UInt32) << 16 | (field % UInt32 & 0xffff))

# The traced step counter reaches the kernel as a device reference.
@inline device_value(x::UInt32) = x
@inline device_value(x) = x[]

# The rounding error of a + b is computed in Float64, where it survives any reassociation by the compiler. The unit in the
# last place comes from the exponent bits of s through an integer, so it carries no derivative.
@inline function RoundingTreatments.rounded_add(::DifferentiableStochasticRounding, a::Float32, b::Float32, i, j, k,
                                                (seed, iteration, stage_and_field))
    s = a + b
    e = (Float64(a) + Float64(b)) - Float64(s)
    exponent = Int32((reinterpret(UInt32, s) >> 23) & 0xff) - Int32(150)
    ulp = exp(Float32(exponent) * 0.6931472f0)                                          # 2^exponent to 1e-5, exact once added
    bits = random_bits(i, j, k, (seed, device_value(iteration), stage_and_field))
    ξ = (bits >> 8) * 5.9604645f-8                                                      # uniform in [0, 1)
    correction = ifelse(Float64(ξ * ulp) < abs(e), ifelse(e > 0, ulp, -ulp), 0f0)
    return s + correction
end
