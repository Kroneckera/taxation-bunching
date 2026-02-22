
module IndirectModels

export Indirect1DModel, IndirectModel
export get_indirect_model, get_indirect_1d_model, solve_indirect_model

using ..VariablesModule
using ..IterativeAlgorithms
using ..Utilities
using ..ApproximationNodes
using ..ConvexFunctions

using JuMP
using LinearAlgebra
using Random


@kwdef mutable struct Indirect1DModel <: TaxationModel
    p::Array{Float64, 1}
    pi::Array{Float64, 1}
    U̲::Union{Array{Float64, 1}, Nothing}=nothing
    U::Union{Float64, Nothing}=nothing

    c::LinearVariables{1}
    y::NonlinearVariables{1}

    c̲::Union{Float64, Nothing}=nothing

    N::Union{Nothing, Int}=nothing
    ρ::Union{Nothing, Float64}=nothing
end


function IterativeAlgorithms.optimize_model!(
        tax_model::Indirect1DModel,
        optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
    )
    model = Model(optimizer)

    c = define_vars!(model, tax_model.c, "c")
    y, y_nonlinear = define_vars!(model, tax_model.y, "y")
    u = c - tax_model.p .* y

    for i = 1:tax_model.N-1
        @constraint(model, u[i+1] - u[i] ≥ (tax_model.p[i] - tax_model.p[i+1]) * y[i])
        @constraint(model, u[i] - u[i + 1] ≥ (tax_model.p[i + 1] - tax_model.p[i]) * y[i+1])
        @constraint(model, y[i] ≥ y[i+1])
    end

    # add the consumption constraints
    if !isnothing(tax_model.c̲)
        @constraint(model, c .≥ tax_model.c̲)
    end

    # add participation constraints
    if !isnothing(tax_model.U̲)
        @constraint(model, u .≥ tax_model.U̲)
    end

    # add promise keeping constraints
    if !isnothing(tax_model.U)
        @constraint(model, sum(u .* tax_model.pi) ≥ tax_model.U)
    end

    obj = sum((c + y_nonlinear) .* tax_model.pi)
    @objective(model, Min, obj)

    optimize!(model)

    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, value.(c), do_clamp=false)
        set_values!(tax_model.y, value.(y), do_clamp=false)
    end

    return status
end

function IterativeAlgorithms.convex_IC_inputs(tax_model::Indirect1DModel)
    return nothing
end

@kwdef mutable struct IndirectModel <: TaxationModel
    α::Array{Float64, 3}
    pi::Array{Float64, 2}
    U̲::Union{Array{Float64, 2}, Nothing}=nothing
    U::Union{Float64, Nothing}=nothing

    c::Union{Array{Float64, 2}, Nothing}=nothing
    y::Union{Array{Float64, 2}, Nothing}=nothing

    c̲::Union{Float64, Nothing}=nothing

    N::Union{Nothing, Int}=nothing
    ρ::Union{Nothing, Float64}=nothing

    y_prior_ub::Float64=500.0
end


function get_indirect_model(
        ρ::Real, αc::AbstractVector{<:Real},
        αm::AbstractVector{<:Real}, Pi::AbstractArray{<:Real, 2};
        U̲::Union{AbstractArray{<:Real, 2}, Real, Nothing}=nothing,
        U::Union{Real, Nothing}=nothing,
        y_prior_ub::Real=500.0,
        c̲::Union{Float64, Nothing}=nothing,
    )
    return IndirectModel(
        α=get_coordinate_array(αc, αm), pi=Pi,
        U̲=U̲, U=U, c̲=c̲, N=size(Pi, 1), ρ=ρ,
        y_prior_ub=y_prior_ub
    )
end

function get_indirect_1d_model(model::IndirectModel)
    Pi = vec(model.pi)

    ζ = 2 / model.ρ
    p = model.α[1, :, :] .^ (2 / (1 - ζ)) .+ model.α[2, :, :] .^ (2 / (1 - ζ))
    p = p .^ (1 - 1/ζ) .* (2^(1/ζ) * ζ/4)
    p = vec(p)

    idx = sortperm(p)
    p = p[idx]
    Pi = Pi[idx]

    if isnothing(model.c̲)
        c = LinearVariables(size(p))
    else
        c = LinearVariables(size(p), domain_lb=model.c̲)
    end
    y_func = GenericConvexFunction(
        x -> -x^ζ,
        x -> -ζ * x^(ζ - 1),
    )
    y_node = initialize_node(
        y_func, 1e-8, model.y_prior_ub, 0.1;
        domain_lb=1e-8, max_num_points=10
    )
    y = NonlinearVariables(y_node, size(p))

    U̲ = isnothing(model.U̲) ? nothing : vec(model.U̲)[idx]
    model_1d = Indirect1DModel(
        p, Pi, U̲, model.U,
        c, y, model.c̲, length(p), model.ρ
    )

    return model_1d, idx
end

function solve_indirect_model(
        model::IndirectModel, optimizer
    )
    model_1d, idx = get_indirect_1d_model(model)
    iter_schedule = get_default_schedule(
        final_error=1e-8, rate=0.25, IC_update_threshold=-1e-4, new_IC_threshold=-1e-4
    )
    iterate!(
        model_1d, iter_schedule, optimizer,
        valid_statuses=[MOI.FEASIBLE_POINT],
        callback=get_default_callback()
    )
    model.y = zeros(size(model.pi))
    model.c = zeros(size(model.pi))
    
    model.y[idx] = (model_1d.y.values) .^ (2 / model.ρ)
    model.c[idx] = model_1d.c.values
end

end