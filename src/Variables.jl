"""
    Variables

Contains functions and class that we use to construct the variables
that we use in the linearized version of the nonlinear problem.
"""
module VariablesModule

using ..ApproximationNodes
using ..ConvexFunctions
using JuMP

export Variables, NonlinearVariables, LinearVariables
export set_values!, rollback_values!, define_vars!
export clamp_values!, update_approximations!, update_max_points_num!
export count_nonproper_nodes

"""
    Variables

An abstract class that contains current values for the variables, previos values
for them, and additional information.

# Required fields

- `values` -- an array of current values for the variable
- `previous_values` -- an array of previous values for the variable
- `has_values` -- an indicator that shows if `values` was already initialized
- `is_rollbackable` -- an indicator that shows if `previous_values`
    can be rolled back
"""
abstract type Variables end


"""
    NonlinearVariables{D} <: Variables

Contains information for the nonlinear variables in our linear program.
The nonlinear variables are associated with convex functions and hence these
variables are approximated by the nodes in the `approximations` array.

# Fields

- `values` -- an array of current values for the variable
- `previous_values` -- an array of previous values for the variable
- `has_values` -- an indicator that shows if `values` was already initialized
- `is_rollbackable` -- an indicator that shows if `previous_values`
    can be rolled back
- `approximations` -- the array of the approximation nodes corresponding to
    each value in `values`
"""
mutable struct NonlinearVariables{D} <: Variables
    values::Array{Float64, D}
    previous_values::Array{Float64, D}
    has_values::Bool
    is_rollbackable::Bool

    approximations::Array{ApproximationNode, D}
end

"""
    NonlinearVariables(node::ApproximationNode, dims::NTuple{D, Int}) where D

Initialize an instance of `NonlinearVariables` by creating an array of
the size `dims` of copies of `node` that approximate `values`. We create a copy
of `node` for each value within the space of `dims`.

Initially, `values` are  not initialized (`has_values = false`),
and the instance cannot be rolled back (`is_rollbackable = false`).

# Input

- `node` -- an `ApproximationNode` we copy
- `dims` -- the dimension of the initialized variable
"""
function NonlinearVariables(node::ApproximationNode, dims::NTuple{D, Int}) where D
    values = zeros(dims)
    previous_values = zeros(dims)
    approximations = [
        deepcopy(node) for i in CartesianIndices(dims)
    ]
    NonlinearVariables(values, previous_values, false, false, approximations)
end

"""
    LinearVariables{D} <: Variables

Contains information for the linear variables in our linear program.
The linear variables are not approximated. We only restrict their domains.

# Fields

- `values` -- an array of current values for the variable
- `previous_values` -- an array of previous values for the variable
- `has_values` -- an indicator that shows if `values` was already initialized
- `is_rollbackable` -- an indicator that shows if `previous_values`
    can be rolled back
- `domain_lb` -- an array representing lower bounds of domains for `values`
- `domain_ub` -- an array representing upper bounds of domains for `values`
"""
mutable struct LinearVariables{D} <: Variables
    values::Array{Float64, D}
    previous_values::Array{Float64, D}
    has_values::Bool
    is_rollbackable::Bool

    domain_lb::Array{Float64, D}
    domain_ub::Array{Float64, D}
end


"""
    LinearVariables(
        dims::NTuple{D, Int};
        domain_lb::Float64=-Inf, domain_ub::Float64=Inf
    ) where D

Initialize an instance of `LinearVariables` by creating an empty (zeros) array
of the size `dims` of `values` and `previous_values`. Copy `domain_lb` and
`domain_ub` values into the respective arrays.

# Input

- `dims` -- the dimension of the initialized variable
- `domain_lb` -- a uniform lower bound for domains of `values`
- `domain_ub` -- a uniform upper bound for domains of `values`
"""
function LinearVariables(
            dims::NTuple{D, Int};
            domain_lb::Float64=-Inf, domain_ub::Float64=Inf
        ) where D
    values = zeros(dims)
    previous_values = zeros(dims)
    domain_lb = fill(domain_lb, dims)
    domain_ub = fill(domain_ub, dims)
    LinearVariables(values, previous_values, false, false, domain_lb, domain_ub)
end

"""
    clamp_values!(vars::LinearVariables{D}) where D

For each index i,
set `vars.values[i] = vars.domain_lb[i]` if `vars.values[i] < vars.domain_lb[i]`,
set `vars.values[i] = vars.domain_ub[i]` if `vars.values[i] > vars.domain_ub[i]`.
Otherwise, do nothing.
"""
function clamp_values!(vars::LinearVariables{D}) where D
    vars.values = clamp.(vars.values, vars.domain_lb, vars.domain_ub)
end

"""
    clamp_values!(vars::NonlinearVariables{D}) where D

For each index i,
if `vars.values[i] < vars.approximations[i].lb`
set `vars.values[i] = vars.approximations[i].lb`;
if `vars.values[i] > vars.approximations[i].ub`
set `vars.values[i] = vars.approximations[i].ub`;
otherwise, do nothing.
"""
function clamp_values!(vars::NonlinearVariables{D}) where D
    for i in eachindex(vars.values)
        vars.values[i] = clamp(
            vars.values[i],
            vars.approximations[i].lb, vars.approximations[i].ub
        )
    end
end

"""
    set_values!(
        vars::Variables, values::Array{Float64, D};
        do_clamp=false
    ) where D

Set `values` for `vars` while simultaneously recording the current `vars.values`
to `vars.previous_values`. If `do_clamp` is true, winsorize/clamp/clip values.
"""
function set_values!(
        vars::Variables, values::Array{Float64, D}; do_clamp=false) where D
    vars.previous_values = vars.values
    vars.values = copy(values)
    vars.is_rollbackable = vars.has_values
    vars.has_values = true

    if do_clamp
        clamp_values!(vars)
    end
end

"""
    rollback_values!(vars::Variables)

Roll back `values` from `previous_values`. Raise an exception if
`is_rollbackable` is false.
"""
function rollback_values!(vars::Variables)
    @assert vars.is_rollbackable
    vars.values = vars.previous_values
    vars.is_rollbackable = false
end

"""
    update_approximations!(vars::NonlinearVariables{D}, ε::Float64) where D

For each index i, update an ApproximationNode `vars.approximations[i]` in the
neighborhood of the value `vars.values[i]` with the tolerance `ε`.

This method is now defined for the class `NonlinearVariables` and updates for
all indices i rather than one.

# Input

- `vars` -- an instance of `NonlinearVariables{D}` to update approximations
- `ε` -- the tolerance level
"""
function update_approximations!(vars::NonlinearVariables{D}, ε::Float64) where D
    @Threads.threads for i in eachindex(vars.values)
        update_node!(vars.approximations[i], vars.values[i], ε)
    end
end

"""
    update_max_points_num!(vars::NonlinearVariables{D},
        multiplier::Float64; update_proper::Bool=false) where D

Mutliply the maximum number of approximation points (`max_num_points`) by
a factor `muliplier`. If `update_proper` is false, this update is applied
only for nonproper nodes.

# Input

- `vars` -- an instance of `NonlinearVariables{D}` to update the maximum number
    of approximation points
- `multiplier` -- a multiplicative factor
- `update_proper` -- (optional, default: `false`) an indicator showing
    if it will update nonproper nodes
"""
function update_max_points_num!(vars::NonlinearVariables{D},
        multiplier::Float64; update_proper::Bool=false) where D
    for i in eachindex(vars.approximations)
        if update_proper || !isproper(vars.approximations[i], vars.values[i])
            vars.approximations[i].max_num_points = round(
                Int64, vars.approximations[i].max_num_points * multiplier
            )
        end
    end
end

"""
    count_nonproper_nodes(vars::NonlinearVariables{D}) where D

Count the number of nonproper nodes within the array of nonlinear variables.
"""
function count_nonproper_nodes(vars::NonlinearVariables{D}) where D
    num_nonproper_nodes::Int64 = 0
    for i in eachindex(vars.values)
        if !isproper(vars.approximations[i], vars.values[i])
            num_nonproper_nodes += 1
        end
    end
    return num_nonproper_nodes
end


function create_variable_array(model::Model, dims::NTuple{D, Int}, base_name::String) where D
    vars = Array{VariableRef}(undef, dims)
    for i in CartesianIndices(dims)
        i_repr = join(Tuple(i), ", ")
        var_name = "$base_name[$i_repr]"
        vars[i] = @variable(model, base_name=var_name)
    end
    return vars
end

"""
    define_vars!(
        model::Model, vars::NonlinearVariables{D}, vars_name::String
    ) where D

Define and add variables to linear program in `model`.

We add two type of variables:
- linear variables for which we only need to add their upper and lower bounds
- convex variables for which we add constraints so that the variable exceeds
    a family of tangent lines at approximation points. This is an implementation
    of the Legendre transformation.

# Input

- `model` -- an optimization problem
- `vars` --  an instance of `NonlinearVariables{D}`
- `vars_name` -- a base name of the variables in the linear programming problem

# Output

- `vars_linear` -- linear components of the approximation of the corresponding
    nonlinear variable
- `vars_convex` -- approximation of the convex function `f(vars)` where the
    function is defined in the approximation nodes.
"""
function define_vars!(
        model::Model, vars::NonlinearVariables{D}, vars_name::String) where D
    idx = CartesianIndices(vars.values)
    # define vars_linear
    vars_linear = create_variable_array(model, size(vars.values), vars_name)
    for i in idx
        if !isinf(vars.approximations[i].lb)
            set_lower_bound(vars_linear[i], vars.approximations[i].lb)
        end
        if !isinf(vars.approximations[i].ub)
            set_upper_bound(vars_linear[i], vars.approximations[i].ub)
        end
    end
    # define variables for approximation of f(vars_linear)
    vars_convex = create_variable_array(model, size(vars.values), vars_name*"_nonlinear")
    # constrain variables such that they exceed the tangent lines
    @constraint(
        model, [i ∈ idx, x ∈ vars.approximations[i].points],
        vars_convex[i] ≥ tangent(vars.approximations[i].f, x, vars_linear[i])
    )
    return vars_linear, vars_convex
end

"""
    define_vars!(
        model::Model, vars::LinearVariables{D}, vars_name::String
    ) where D

Define and add variables to linear program in `model`.

We add linear variables for which we add their upper and lower bounds

# Input

- `model` -- an optimization problem
- `vars` --  an instance of `LinearVariables{D}`
- `vars_name` -- a base name of the variables in the linear programming problem

# Output

- `vars_linear` -- linear components of the approximation of the corresponding
    nonlinear variable
"""
function define_vars!(
        model, vars::LinearVariables{D}, vars_name::String) where D
    idx = CartesianIndices(vars.values)
    vars_linear = create_variable_array(model, size(vars.values), vars_name)
    for i in idx
        if !isinf(vars.domain_lb[i])
            set_lower_bound(vars_linear[i], vars.domain_lb[i])
        end
        if !isinf(vars.domain_ub[i])
            set_upper_bound(vars_linear[i], vars.domain_ub[i])
        end
    end
    return vars_linear
end

end
