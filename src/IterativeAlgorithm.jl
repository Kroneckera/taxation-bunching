module IterativeAlgorithms

export TaxationModel
export convex_IC_inputs, optimize_model!
export get_y

export OptimizationStep
export iterate!


using ..ApproximationNodes
using ..ConvexFunctions
using ..VariablesModule

using JuMP
using SharedArrays

# We initialize taxation model. All specific problem formulations
# are subclasses of this type
"""
    TaxationModel

Define a general abstract class of TaxationModel. For each subclass, we implement
two functions:

- `convex_IC_inputs` that returns the inputs to verify the IC.
- `optimize_model!` that creates a linear programming problem corresponding to
    the taxation model and solves it.

The list of fields for TaxationModel typically includes:

- type space
- mass distribution for type space
- instances of `LinearVariables` and `NonlinearVariables` types corresponding to
    linear and nonlinear variables of the linear program.
- the list of incentive constraints that will be added to the linear program

"""
abstract type TaxationModel end

# Each subclass contains these two functions
# convex_IC_inputs returns u, ∇u, x that are required as inputs to check
# whether IC constraints are satisfied using convexity constraints
"""
    convex_IC_inputs(tax_model::TaxationModel)

Return a tuple (u, ∇u, x), where u is array corresponding to the convex indirect
utility function, ∇u is a gradient, and an underlying type x.

If u is a d-dimensional array, then ∇u and x are (d+1)-dimensional arrays. For
example if d=2, then u could be an array of size N×M, ∇u and x would be arrays
of size 2×N×M.

"""
function convex_IC_inputs end
function get_y end

# Creates and solves the linear programming problem
"""
    optimize_model!(
        tax_model::ZMaxResourcesModel{D},
        optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
    )

Create a linear programming problem and solve it, using `optimizer`. Check if
the status of the primal solution belongs to `valid_statuses`. If
the status is admissible, initialize all the values of `LinearVariables`'s and
`NonlinearVariables`'s and return the `status`. Otherwise, return `status`.

# Input

- `tax_model` -- a pre-initialized instance of the `TaxationModel` subclass
- `optimizer` -- a linear programming solver that optimizes the model.
    Examples of solvers are `Mosek.optimizer` and `Gurobi.optimizer`.
- `valid_statuses` -- a list of admissible statuses

# Output

The status of the primal solution produced by the solver.
"""
function optimize_model! end

# Provide inputs for each optimization step
"""
    OptimizationStep

This structure contains inputs for every optimization step that the solver
conducts.

# Variabless

- `ε` -- tolerance for the approximation of convex functions
- `multiplier` -- factor by which number of approximation points is increased
    in attempt to fix an error in optimization step
- `update_IC` -- indicator for updating the list of IC
- `threshold_new_IC` -- a violation threshold to determine whether IC should be
    added to the list
- `threshold_old_IC` -- a slackness threshold to determine whether IC should be
    removed from the list
"""
struct OptimizationStep
    ε::Float64
    multiplier::Float64
    update_IC::Bool
    threshold_new_IC::Float64
    threshold_old_IC::Float64
end

"""
    update_IC!(
        IC::Array{Vector{Int64}, N},
        u::Array{Float64, N}, ∇u::Array{Float64, M}, x::Array{Float64, M},
        threshold_new_IC::Float64, threshold_old_IC::Float64
    ) where {N, M}

Update the list of IC to be included in the linear program.

For each pair of indices (i, j), we compute the difference
```δ = u[i] - u[j] - ⟨x[i] - x[j], ∇u[j]⟩```
We add the incentive constraint (i, j) to the list `IC` if `δ < -threshold_new`.
Otherwise, if (i, j) is in the list `IC`, we remove it if `δ > threshold_old`.

# Input

- `IC` -- the current list of included incentive constraints
- `u` -- the indirect utility
- `∇u` -- the gradient of the indirect utility
- `x` -- the array of points in type space
- `threshold_new_IC` -- a violation threshold to determine whether IC should be
    added to the list
- `threshold_old_IC`-- a slackness threshold to determine whether IC should be
    removed from the list
"""
function update_IC!(
            IC::Array{Vector{CartesianIndex{D}}, D},
            u::Array{Float64, D}, ∇u::Array{Float64, D₂}, x::Array{Float64, D₂},
            threshold_new_IC::Float64, threshold_old_IC::Float64
        ) where {D, D₂}
    added_IC_num = SharedArray(zeros(Int64, size(u)...))
    total_IC_num = SharedArray(zeros(Int64, size(u)...))
    lk = ReentrantLock()

    # Parallelize the checking of the ICs. Local variables all thread-specific.
    @Threads.threads for i ∈ CartesianIndices(u)
        local item_id::Int64 = 1
        local local_IC = CartesianIndex{D}[]
        for j ∈ CartesianIndices(u)
            # Check if IC is already in linear program. To avoid set operations,
            # we have for each IC a numeric value, which is sorted in ascending
            # order. We go through the list in ascending order to check if an IC
            # is already included.
            local j_in_IC::Bool = false
            if item_id ≤ length(IC[i]) && IC[i][item_id] == j
                j_in_IC = true
                item_id += 1
            end
            local lhs::Float64 = u[i] - u[j]
            local rhs::Float64 = sum(
                (x[k, i] - x[k, j]) * ∇u[k, j]
                for k = 1:D
            )
            local diff::Float64 = lhs - rhs

            # If the IC is numerically violated, and not already in set, add it.
            if diff < -threshold_new_IC && !j_in_IC
                added_IC_num[i] += 1
                total_IC_num[i] += 1
                push!(local_IC, j)
            # If the IC is not nmerically violated, unless the IC is very slack.
            # diff / thres
            elseif j_in_IC && diff < threshold_old_IC
                total_IC_num[i] += 1
                push!(local_IC, j)
            end
        end

        # Parallelized threats write in common file. Locker ensures ordering of
        # writing by different threads.
        lock(lk) do
            IC[i] = copy(local_IC)
        end
    end

    return sum(added_IC_num), sum(total_IC_num)
end

"""
    get_fields_with_type(item::T, type) where T

Obtain all fields within `item` of the given `type` and return a vector of
these fields' values.
"""
function get_fields_with_type(item::T, type) where T
    result = []
    for (field_name, field_type) in zip(fieldnames(T), fieldtypes(T))
        # if field_type <: type
        if typeof(getfield(item, field_name)) <: type
            push!(result, getfield(item, field_name))
        end
    end
    return result
end

"""
    iterate!(
        tax_model::TaxationModel, schedule::Vector{OptimizationStep},
        optimizer, valid_statuses::Vector{MOI.ResultStatusCode},
        callback=nothing
    )

Optimize the taxation model using the iterative scheme.

# Input

- `tax_model` -- a pre-initialized instance of the `TaxationModel` subclass
- `schedule` -- a vector of `OptimizationStep` instances, each of them
    describes the parameters of the corresponding iterative step.
- `optimizer` -- a linear programming solver that optimizes the model.
    Examples of solvers are `Mosek.optimizer` and `Gurobi.optimizer`.
- `valid_statuses` -- a list of admissible statuses
- `callback` -- function that will be called back in the end of each step.
- `max_attempts_per_step` -- optional cap on solver attempts per schedule step.
- `allow_nonproper_stop` -- if true and the cap is reached, proceed with the
    current iterate even if some nodes remain nonproper.
"""
function iterate!(
            tax_model::TaxationModel, schedule::Vector{OptimizationStep},
            optimizer; valid_statuses::Vector{MOI.ResultStatusCode},
            callback=nothing,
            max_attempts_per_step::Union{Nothing, Int}=nothing,
            allow_nonproper_stop::Bool=false,
        )
    if !isnothing(max_attempts_per_step)
        max_attempts_per_step > 0 || error("max_attempts_per_step must be positive when provided.")
    end
    for i in Iterators.countfrom(1)
        step = schedule[min(i, length(schedule))]
        if i > 1
            for field in get_fields_with_type(tax_model, NonlinearVariables)
                update_approximations!(field, step.ε)
            end
        end

        success = false
        added_IC_num::Int64 = 0
        total_IC_num::Int64 = 0
        if :IC in fieldnames(typeof(tax_model))
            total_IC_num = sum(map(length, tax_model.IC))
        end
        num_nonproper_nodes::Int64 = 0
        status = nothing
        attempts_this_step::Int64 = 0
        while !success
            attempts_this_step += 1
            status = optimize_model!(tax_model, optimizer, valid_statuses)
            # When the status is inadmissible, try to fix it by going back to
            # previous values and increasing number of approximation points.
            if !(status in valid_statuses)
                if !isnothing(callback)
                    callback(tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num)
                end
                for field in get_fields_with_type(tax_model, NonlinearVariables)
                    rollback_values!(field)
                    update_max_points_num!(
                        field, step.multiplier, update_proper=true
                    )
                end
                for field in get_fields_with_type(tax_model, LinearVariables)
                    rollback_values!(field)
                end
                continue
            end

            num_nonproper_nodes = 0
            # Check that candidate solution is proper. Count nonproper nodes.
            for field in get_fields_with_type(tax_model, NonlinearVariables)
                num_nonproper_nodes += count_nonproper_nodes(field)
            end
            # If the solution is not proper. Try to fix by either increasing the
            # number of points, or by increasing the approximation precision.
            if num_nonproper_nodes > 0
                if !isnothing(callback)
                    callback(tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num)
                end
                if !isnothing(max_attempts_per_step) && attempts_this_step >= max_attempts_per_step
                    message = "Reached max_attempts_per_step=$(max_attempts_per_step) on schedule step $(min(i, length(schedule))) with $(num_nonproper_nodes) nonproper nodes."
                    if allow_nonproper_stop
                        @warn message * " Proceeding with current iterate."
                        success = true
                        break
                    else
                        error(message * " Set allow_nonproper_stop=true to continue with an approximate iterate.")
                    end
                end
                for field in get_fields_with_type(tax_model, NonlinearVariables)
                    update_max_points_num!(
                        field, step.multiplier, update_proper=false
                    )
                    update_approximations!(field, step.ε)
                end
            # When the solution is proper, we break the cycle.
            else
                success = true
            end
        end
        # Update the set of incentive constraints.
        if step.update_IC
            u, ∇u, x = convex_IC_inputs(tax_model)
            added_IC_num, total_IC_num = update_IC!(
                tax_model.IC, u, ∇u, x,
                step.threshold_new_IC, step.threshold_old_IC
            )
        end
        if !isnothing(callback)
            callback(tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num)
        end
        if i ≥ length(schedule) && added_IC_num == 0
            break
        end
    end
end
end
