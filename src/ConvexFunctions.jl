"""
    ConvexFunctions

Define a abstract type ConvexFunction and its subclasses.
"""
module ConvexFunctions

export ConvexFunction, QuadraticTechnology, GenericConvexFunction
export derivative, tangent

"""
    ConvexFunction

Define a abstract type for function f. We use this type to call the value of
the function as f(x), and the derivative of the function at point x
as derivative(f, x).
"""
abstract type ConvexFunction end

# Initialize function evaluation within the abstract type.
function (f::ConvexFunction)(x::Float64)
    throw(error(
        "The method () is not implemented "*
        "for the type $(typeof(f))"
    ))
end

# Initialize derivative evaluation within the abstract type.
function derivative(f::ConvexFunction, x::Float64)
    throw(error(
        "The method .derivative(x) is not implemented "*
        "for the type $(typeof(f))"
    ))
end

"""
    tangent(f::ConvexFunction, x::Float64, var::T) where T

Compute the value of the tangent line constructed around point x
and evaluate the tangent line at point var.
"""
@inline function tangent(f::ConvexFunction, x::Float64, var::T) where T
    f(x) + derivative(f, x) * (var - x)
end

"""
    QuadraticTechnology <: ConvexFunction

A parametric class of functions having the form
f(x) = (w₁ x^{1/ρ} + w₂x^{2/ρ}) / 2 parametrized by w₁, w₂, and ρ.
"""
struct QuadraticTechnology <: ConvexFunction
    w₁::Float64
    w₂::Float64
    ρ::Float64
end

@inline function (f::QuadraticTechnology)(x::Float64)
    if x > 1e-13
        -(f.w₁ * x^(1 / f.ρ) + f.w₂ * x^(2 / f.ρ)) / 2
    else
        zero(x)
    end
end

@inline function derivative(f::QuadraticTechnology, x::Float64)
    if x > 1e-13
        -(f.w₁ * x^(1 / f.ρ - 1) + 2 * f.w₂ * x^(2 / f.ρ - 1)) / (2 * f.ρ)
    else
        -Inf
    end
end

"""
    GenericConvexFunction <: ConvexFunction

A couple of callable objects -- f(x), that evaluates the function, and ∂f that
evaluates its derivative.
"""
struct GenericConvexFunction <: ConvexFunction
    f
    ∂f
end

@inline function (f::GenericConvexFunction)(x::Float64)
    f.f(x)
end

@inline function derivative(f::GenericConvexFunction, x::Float64)
    f.∂f(x)
end
end
