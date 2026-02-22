"""
    ApproximationNodes

Contains functions and class that we use to construct the approximation points
of the convex function over an appropriate interval.

"""
module ApproximationNodes
using ..ConvexFunctions

export next_point
export ApproximationNode, initialize_node
export isproper, update_node!

"""
    max_error(f::ConvexFunction, x₀::Float64, x₁::Float64)

This function provides the maximum error between a generic convex function f
    and its approximation by tangent lines at point x₀ and x₁ on the interval
    [x₀, x₁] or [x₁, x₀] whichever applies given the two points.

## Input

- `f` -- a generic one-dimensional convex function
- `x₀` -- a first boundary of the interval
- `x₁` -- a second boundary of the interval

## Output

The maximum error.

## Notes

First, we compute the slope of the tangent lines at the points x₀ and x₁ using
the derivative function. The maximum error is attained by the intersection of
these two tangent lines. We construct the two tangent lines, find the point of
intersection, and then evaluate the true function and its tangent approximations
at the point of intersection to calculate the maximum approximation error.

"""
function max_error(f::ConvexFunction, x₀::Float64, x₁::Float64)
    ∂f_x₀ = derivative(f, x₀)
    ∂f_x₁ = derivative(f, x₁)
    # if slopes are identical, then the function is linear, so the error is 0
    if (isinf(∂f_x₀) && isinf(∂f_x₁)) || abs(∂f_x₁ - ∂f_x₀) < 1e-14
        return 0
    # if tangent line at x₀ is infinite then the maximum error is attained at x₀
    elseif isinf(∂f_x₀)
        return f(x₀) - f(x₁) - ∂f_x₁ * (x₀ - x₁)
    # if tangent line at x₁ is infinite then the maximum error is attained at x₁
    elseif isinf(∂f_x₁)
        return f(x₁) - f(x₀) - ∂f_x₀ * (x₁ - x₀)
    else
        # calculate the point of intersection for the tangent lines xₘ, return
        # the difference between true function and tangent approximation.
        xₘ = (f(x₀) - x₀ * ∂f_x₀ - f(x₁) + x₁ * ∂f_x₁) / (∂f_x₁ - ∂f_x₀)
        return f(xₘ) - f(x₁) - ∂f_x₁ * (xₘ - x₁)
    end
end

"""
    next_point(
        f::ConvexFunction, x₀::Float64, ε::Float64;
        direction::Symbol=:right, bound::Union{Float64, Nothing}=nothing
    )

# Description

For a generic one-dimensional convex function and an initial point x₀, this
function returns the next approximation point such that the approxiation error
for the true function by tangent lines is at most ε, and exactly equal to ε for
one point between x₀ and the next approximation point.

The function works both for leftward and rightward search for the next point of
approximation.

# Input

- `f` -- a generic one-dimensional convex function
- `x₀` -- initial point
- `ε` -- a permissible approximation error
- `direction` -- (optional, default: `:right`) a symbolic variable that indicate
    whether the next approximation point is to the left or to the right of the
    initial point x₀. It can take 2 values: `:left` and `:right`.
- `bound` -- (optional, default: `nothing`) the bound on the interval over which
    the next approximation point is chosen. This is a lower bound if direction
    is `:left` and an upper bound if direction is `:right`.

# Output

The location of the next approximation point.

# Assumption

The initial point x₀ lies above the bound if the direction is `:left` and below
the upper bound if the direction is `:right`.

# Algorithm

The algorithm follows a binary search scheme. We use that the approximation
error increases in the distance from the initial point to the new point. To
initialize the binary search, we first find a δ large enough such that using
x₀+δ, the maximum approximation error exceeds our tolerance ε. Having found
this point `maximum_δ`, we use classical binary to find δ such that the maximum
error between x₀ and x₀+δ is exaclty equal to ε.

"""
function next_point(
            f::ConvexFunction, x₀::Float64, ε::Float64;
            direction::Symbol=:right,
            bound::Union{Float64, Nothing}=nothing
        )
    # if a finite bound is provided, and the maximum error at the bound is below
    # the tolerance, use the bound as the next approximation point.
    if !isnothing(bound) && !isinf(bound) && max_error(f, x₀, bound) ≤ ε
        return bound
    end
    sign = (direction == :right ? 1 : -1)
    maximum_δ = isnothing(bound) ? Inf : abs(bound - x₀)
    maximum_δ = min(maximum_δ, 10.0)
    δ_min = 0.0

    # using an increasing seach, find a value for δ_max such that
    # max_error(x₀, x₀ + sign * δ_max) ≥ ε
    δ_max = min(1.0, maximum_δ)
    while δ_max < maximum_δ && max_error(f, x₀, x₀ + sign * δ_max) < ε
        δ_max = min(2.0 * δ_max, maximum_δ)
    end

    # binary seach block
    while abs(δ_max - δ_min) / (abs(δ_max) + 1) > 1e-12
        δ = (δ_min + δ_max) / 2
        if max_error(f, x₀, x₀ + sign * δ) < ε
            δ_min = δ
        else
            δ_max = δ
        end
    end
    return x₀ + sign * (δ_min + δ_max) / 2.0
end

"""
    ApproximationNode

ApproximationNode is a toolkit for convex function approximation. Each
instance of the structure contains a convex function and an interval, and a list
of points within the interval where we approximate the convex function using
tangent lines.

### Variabless

- `f` -- a generic one-dimensional convex function
- `lb`-- the lower bound of the interval where we approximate the function
- `ub`-- the upper bound of the interval where we approximate the function
- `domain_lb`-- the lower bound of the domain where the function `f` is defined
- `domain_ub`-- the upper bound of the domain where the function `f` is defined
- `points` -- a vector of points within the interval [lb, ub] where
    we approximate the function using tangent lines
- `max_num_points` -- the maximum number of points where we approximate
    the function using tangent lines

"""
mutable struct ApproximationNode
    f::ConvexFunction
    lb::Float64
    ub::Float64
    domain_lb::Float64
    domain_ub::Float64
    points::Vector{Float64}
    max_num_points::Int64
end


"""
    initialize_node(
        f::ConvexFunction, lb::Float64, ub::Float64, ε::Float64;
        domain_lb::Union{Float64, Nothing}=nothing,
        domain_ub::Union{Float64, Nothing}=nothing,
        max_num_points::Union{Int64, Nothing}=nothing,
    )

Construct an initial set of approximation points for the convex function f on
the interval [lb,ub] with approximation tolerance ε.

Uses next_point so that number of points needed to approximate the function f at
tolerance ε. The number of points needed may exceed max_num_points.

# Input
- `f` -- a generic one-dimensional convex function
- `lb`-- the lower bound of the interval where we approximate the function
- `ub`-- the upper bound of the interval where we approximate the function
- `ε` -- the approximation tolerance
- `domain_lb`-- (optional, default: `nothing`) the lower bound of the domain
    where the function `f` is defined. The value `nothing` will be converted
    to -∞.
- `domain_ub`-- (optional, default: `nothing`) the upper bound of the domain
    where the function `f` is defined. The value `nothing` will be converted
    to +∞.
- `max_num_points` -- (optional,  default: `nothing`) the maximum number of
    approximation points that would be constructed in the updating steps
    (using `update_node!' below).
"""
function initialize_node(
            f::ConvexFunction,
            lb::Float64, ub::Float64, ε::Float64;
            domain_lb::Union{Float64, Nothing}=nothing,
            domain_ub::Union{Float64, Nothing}=nothing,
            max_num_points::Union{Int64, Nothing}=nothing,
        )
    

    # If max_num_points is not provided, initialize it as vector length.
    if isnothing(max_num_points)
        # First, construct vector of approximation points solely using tolerance ε.
        points = Float64[lb]
        while points[end] !== ub
            new_point = next_point(
                f, points[end], ε, direction=:right, bound=ub
            )
            push!(points, new_point)
        end
        max_num_points = length(points)
    else
        points = collect(LinRange(lb, ub, max_num_points))
    end

    # If domain_lb and/or domain_ub are not provided, initialize them.
    if isnothing(domain_lb)
        domain_lb = -Inf
    end
    if isnothing(domain_ub)
        domain_ub = Inf
    end

    # Remove elements x where the derivative of the function is infinite.
    # This eliminates vertical tangent lines.
    points = filter(points) do x
        !isinf(derivative(f, x))
    end
    return ApproximationNode(
        f, lb, ub, domain_lb, domain_ub, points, max_num_points
    )
end

"""
    isproper(node::ApproximationNode, value::Float64)

Check whether a candidate point `x` is a proper, meaning that it strictly lies
within the interval [lb,ub] of the `node`.

### Description

Take the lower bound on the interval of approximation `node.lb` and test if it
is proper. To avoid problems of machine precision, we check if the value `x` is
at least as great as the mean between the first and second approximation point.
This is a tighter criterion on the point being proper.

Similarly, take the upper bound on the interval of approximation `node.ub` and
verify that it is smaller than the mean of the final two approximation points.

"""
function isproper(node::ApproximationNode, x::Float64)
    if length(node.points) < 2
        t = 0.1 * (node.ub - node.lb)
        return node.lb + t ≤ x ≤ node.ub - t
    end

    if ((node.lb !== node.domain_lb)
            && (node.points[begin] + node.points[begin + 1]) / 2 > x)
        return false
    end

    if ((node.ub !== node.domain_ub)
            && (node.points[end] + node.points[end - 1]) / 2 < x)
        return false
    end
    return true
end

"""
    update_node!(node::ApproximationNode, median::Float64, ε::Float64)

Modify the list of approximation points within `node` by approximating the
neighborhood of point `median` with tolerance `ε`, using at most
`node.max_num_points` points.

This function uses next_point (add a link) to sequentially construct
max_num_points / 2 points on the left from the median, and max_num_points / 2
points on the right.

# Input

- `node` -- an instance of `ApproximationNode` class that will be modified
- `median` -- the central point of the approximation
- `ε` -- the tolerance level of approximation

# Output

The modified node
"""
function update_node!(node::ApproximationNode, median::Float64, ε::Float64)
    node.points = Float64[median]
    # First, construct the list of approximation points to left of median.
    while ((node.points[end] !== node.domain_lb)
            && length(node.points) < div(node.max_num_points + 1, 2))
        new_point = next_point(
            node.f, node.points[end], ε,
            direction=:left, bound=node.domain_lb
        )
        push!(node.points, new_point)
    end
    reverse!(node.points)

    # Second, construct the list of approximation points to right of median.
    while ((node.points[end] !== node.domain_ub)
            && length(node.points) < node.max_num_points)
        new_point = next_point(
            node.f, node.points[end], ε,
            direction=:right, bound=node.domain_ub
        )
        push!(node.points, new_point)
    end

    # Update interval bounds.
    node.lb = node.points[begin]
    node.ub = node.points[end]
    node.points = filter(node.points) do x
        !isinf(derivative(node.f, x))
    end
    node
end
end

# TODO:
# remove last_median; store lasdt solution somewhere else
# domain_lb, ub: replace nothing with +- ∞
# update max_num_points description
# remove dublicate output in update_node!
