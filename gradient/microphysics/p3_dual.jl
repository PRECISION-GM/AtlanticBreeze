# cand-1212-p3full2: minimal forward-mode dual number (stdlib only; host side, never traced or run on a device).
# Used for (a) the exact Jacobian of the regenerated rain tables with respect to the fall-speed law parameters and
# (b) the direct partials of the radar operator with respect to the parameters it shares with the model.
# Powers use the continuous limits: the exponent-derivative term x^p log(x) is dropped when the exponent carries no
# derivative (so 0^p with a constant p is exact), and is 0 at x = 0 for p > 0 (limit of x^p log x); the base-derivative
# term p x^(p-1) dx is dropped when the base carries no derivative.
struct P3Dual{N} <: Real
    v :: Float64
    d :: NTuple{N, Float64}
end
P3Dual{N}(x::Real) where N = P3Dual{N}(Float64(x), ntuple(_ -> 0.0, N))
P3Dual{N}(x::P3Dual{N}) where N = x
p3dual_seed(x::Real, i::Int, N::Int) = P3Dual{N}(Float64(x), ntuple(j -> j == i ? 1.0 : 0.0, N))
p3dual_value(x::P3Dual) = x.v
p3dual_value(x::Real) = Float64(x)
p3dual_partials(x::P3Dual) = collect(x.d)
Base.convert(::Type{P3Dual{N}}, x::P3Dual{N}) where N = x
Base.convert(::Type{P3Dual{N}}, x::Real) where N = P3Dual{N}(x)
Base.promote_rule(::Type{P3Dual{N}}, ::Type{<:Real}) where N = P3Dual{N}
Base.promote_rule(::Type{P3Dual{N}}, ::Type{P3Dual{N}}) where N = P3Dual{N}
Base.promote_rule(::Type{P3Dual{N}}, ::Type{Bool}) where N = P3Dual{N}
Base.promote_rule(::Type{P3Dual{N}}, ::Type{<:AbstractIrrational}) where N = P3Dual{N}
Base.zero(::Type{P3Dual{N}}) where N = P3Dual{N}(0.0)
Base.one(::Type{P3Dual{N}}) where N = P3Dual{N}(1.0)
Base.zero(x::P3Dual{N}) where N = P3Dual{N}(0.0)
Base.one(x::P3Dual{N}) where N = P3Dual{N}(1.0)
Base.float(x::P3Dual) = x
Base.isfinite(x::P3Dual) = isfinite(x.v) && all(isfinite, x.d)
Base.isnan(x::P3Dual) = isnan(x.v) || any(isnan, x.d)
Base.:(==)(x::P3Dual{N}, y::P3Dual{N}) where N = x.v == y.v
Base.isless(x::P3Dual{N}, y::P3Dual{N}) where N = isless(x.v, y.v)
Base.:<(x::P3Dual{N}, y::P3Dual{N}) where N = x.v < y.v
Base.:<=(x::P3Dual{N}, y::P3Dual{N}) where N = x.v <= y.v
Base.floor(::Type{T}, x::P3Dual) where T <: Integer = floor(T, x.v)
Base.:+(x::P3Dual{N}, y::P3Dual{N}) where N = P3Dual{N}(x.v + y.v, x.d .+ y.d)
Base.:-(x::P3Dual{N}, y::P3Dual{N}) where N = P3Dual{N}(x.v - y.v, x.d .- y.d)
Base.:-(x::P3Dual{N}) where N = P3Dual{N}(-x.v, .-x.d)
Base.:+(x::P3Dual) = x
Base.:*(x::P3Dual{N}, y::P3Dual{N}) where N = P3Dual{N}(x.v * y.v, x.v .* y.d .+ y.v .* x.d)
Base.:*(b::Bool, y::P3Dual{N}) where N = b ? y : zero(y)
Base.:*(y::P3Dual{N}, b::Bool) where N = b ? y : zero(y)
Base.:/(x::P3Dual{N}, y::P3Dual{N}) where N = P3Dual{N}(x.v / y.v, (x.d .- (x.v / y.v) .* y.d) ./ y.v)
Base.inv(x::P3Dual{N}) where N = one(x) / x
Base.abs(x::P3Dual{N}) where N = x.v >= 0 ? x : -x
Base.abs2(x::P3Dual) = x * x
Base.sqrt(x::P3Dual{N}) where N = (s = sqrt(x.v); P3Dual{N}(s, all(iszero, x.d) ? x.d : x.d ./ (2s)))
Base.cbrt(x::P3Dual{N}) where N = (c = cbrt(x.v); P3Dual{N}(c, all(iszero, x.d) ? x.d : x.d ./ (3 * c * c)))
Base.exp(x::P3Dual{N}) where N = (e = exp(x.v); P3Dual{N}(e, e .* x.d))
Base.log(x::P3Dual{N}) where N = P3Dual{N}(log(x.v), x.d ./ x.v)
Base.log1p(x::P3Dual{N}) where N = P3Dual{N}(log1p(x.v), x.d ./ (1 + x.v))
function Base.:^(x::P3Dual{N}, p::P3Dual{N}) where N
    v = x.v^p.v
    d = ntuple(_ -> 0.0, N)
    all(iszero, x.d) || (d = d .+ (p.v * x.v^(p.v - 1)) .* x.d)
    if !all(iszero, p.d)
        l = x.v > 0 ? v * log(x.v) : (x.v == 0 && p.v > 0) ? 0.0 : NaN      # limit of x^p log x at x = 0, p > 0
        d = d .+ l .* p.d
    end
    return P3Dual{N}(v, d)
end
function Base.:^(x::P3Dual{N}, p::Integer) where N
    v = x.v^p
    return P3Dual{N}(v, all(iszero, x.d) ? x.d : (p * x.v^(p - 1)) .* x.d)
end
Base.literal_pow(::typeof(^), x::P3Dual, ::Val{p}) where p = x^p
Base.show(io::IO, x::P3Dual) = print(io, "P3Dual(", x.v, ", ", x.d, ")")
