
module BaselineModels
export BaselineModel, BaselineModel1D, BaselineModelPSD

using ..VariablesModule
using ..IterativeAlgorithms
using ..Utilities
using ..ApproximationNodes

using JuMP
using LinearAlgebra

@kwdef mutable struct BaselineModel <: TaxationModel
    p::Array{Float64, 3}
    pi::Array{Float64, 2}
    U̲::Union{Array{Float64, 2}, Nothing}
    U::Union{Float64, Nothing}
    weights::Union{Nothing, Array{Float64, 2}}=nothing

    c::LinearVariables{2}
    xc::NonlinearVariables{2}
    xm::NonlinearVariables{2}

    IC::Array{Vector{CartesianIndex{2}}, 2}
end


function BaselineModel(
        pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
        pi::AbstractArray{<:Real, 2};
        x_node::Union{Nothing, ApproximationNode}=nothing,
        xc_node::Union{Nothing, ApproximationNode}=nothing,
        xm_node::Union{Nothing, ApproximationNode}=nothing,
        IC::Array{Vector{CartesianIndex{2}}, 2},
        U̲::Union{AbstractArray{<:Real, 2}, Real, Nothing}=nothing, U::Union{Real, Nothing}=nothing,
        c_lower_bound::Union{Real, Nothing}=nothing,
        weights::Union{Nothing, AbstractArray{<:Real, 2}}=nothing,
        )
    if isnothing(xc_node)
        xc_node = x_node
    end
    if isnothing(xm_node)
        xm_node = x_node
    end
    dims = size(pi)
    @assert length(pc) == dims[1] && length(pm) == dims[2]

    p = get_coordinate_array(pc, pm)
    if isnothing(c_lower_bound)
        c = LinearVariables(dims)
    else
        c = LinearVariables(dims, domain_lb=c_lower_bound)
    end
    if typeof(U̲) <: Real
        U̲ = fill(U̲, dims)
    end
    xc = NonlinearVariables(xc_node, dims)
    xm = NonlinearVariables(xm_node, dims)
    return BaselineModel(
        p=p, pi=pi, U̲=U̲, U=U, c=c, xc=xc, xm=xm, IC=IC,
        weights=weights
    )
end

function IterativeAlgorithms.convex_IC_inputs(tax_model::BaselineModel)
    u = (tax_model.c.values 
        - tax_model.p[1, :, :] .* tax_model.xc.values
        - tax_model.p[2, :, :] .* tax_model.xm.values)
    ∇u = zeros(size(tax_model.p)...)
    ∇u[1, :, :] = -tax_model.xc.values
    ∇u[2, :, :] = -tax_model.xm.values
    return u, ∇u, tax_model.p
end

function IterativeAlgorithms.optimize_model!(
            tax_model::BaselineModel,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)
    idx = CartesianIndices(tax_model.pi)

    c = define_vars!(model, tax_model.c, "c")
    xc, xc_nonlinear = define_vars!(model, tax_model.xc, "xc")
    xm, xm_nonlinear = define_vars!(model, tax_model.xm, "xm")
    u = c - tax_model.p[1, :, :] .* xc - tax_model.p[2, :, :] .* xm
    @constraint(
        model, [i ∈ idx, j ∈ tax_model.IC[i]],
        u[i] ≥ c[j] - tax_model.p[1, i] * xc[j] - tax_model.p[2, i] * xm[j] 
    )
    if !isnothing(tax_model.U̲)
        @constraint(model, u .≥ tax_model.U̲)
    end
    weights = isnothing(tax_model.weights) ? ones(size(tax_model.pi)) : tax_model.weights
    if !isnothing(tax_model.U)
        @constraint(model, sum(u .* tax_model.pi .* weights) ≥ tax_model.U)
    end

    obj = sum((c + xc_nonlinear + xm_nonlinear) .* tax_model.pi)
    @objective(model, Min, obj)
    optimize!(model)
    
    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, value.(c), do_clamp=false)
        set_values!(tax_model.xc, value.(xc), do_clamp=false)
        set_values!(tax_model.xm, value.(xm), do_clamp=false)
    end

    return status
end


@kwdef mutable struct BaselineModel1D <: TaxationModel
    p::Vector{Float64}
    pi::Vector{Float64}
    U̲::Union{Vector{Float64}, Nothing}
    U::Union{Float64, Nothing}
    weights::Union{Vector{Float64}, Nothing}=nothing

    c::LinearVariables{1}
    y::NonlinearVariables{1}

    IC::Vector{Vector{Int}}
end

function BaselineModel1D(
        ρ::Real, αc::AbstractVector{<:Real}, αm::AbstractVector{<:Real},
        pi::AbstractArray{<:Real, 2};
        y_node::ApproximationNode,
        U̲::Union{AbstractArray{<:Real, 2}, Real, Nothing}=nothing,
        U::Union{Real, Nothing}=nothing,
        weights::Union{Nothing, AbstractArray{<:Real, 2}}=nothing,
        )
    dims = size(pi)
    @assert length(αc) == dims[1] && length(αm) == dims[2]

    α = get_coordinate_array(αc, αm)
    κ  = 1/(2*ρ)
    p = (α[1, :, :] .^ (2ρ / (ρ - 2)) + α[2, :, :] .^ (2ρ / (ρ - 2))) .^ (1 - ρ / 2)
    p *= 2^(ρ / 2 + 1)
    dims = (length(pi), )
    c = LinearVariables(dims)

    if typeof(U̲) <: Real
        U̲ = fill(U̲, dims)
    end
    y = NonlinearVariables(y_node, dims)
    IC = [Int[] for _ in eachindex(vec(p))]
    ids = sortperm(vec(p))
    for i in eachindex(ids)
        if i > 1
            push!(IC[ids[i]], ids[i - 1])
        end
        if i > 2
            push!(IC[ids[i]], ids[i - 2])
        end
        if i < length(ids)
            push!(IC[ids[i]], ids[i + 1])
        end
        if i < length(ids) - 1
            push!(IC[ids[i]], ids[i + 2])
        end
    end

    return BaselineModel1D(
        p=vec(p), pi=vec(pi), U̲=U̲, U=U, c=c, y=y, IC=IC,
        weights=(isnothing(weights) ? nothing : vec(weights))
    )
end

function IterativeAlgorithms.convex_IC_inputs(tax_model::BaselineModel1D)
    return nothing
end

function IterativeAlgorithms.optimize_model!(
            tax_model::BaselineModel1D,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)
    idx = CartesianIndices(tax_model.pi)

    c = define_vars!(model, tax_model.c, "c")
    y, y_nonlinear = define_vars!(model, tax_model.y, "y")
    u = c - tax_model.p .* y
    @constraint(
        model, [i ∈ idx, j ∈ tax_model.IC[i]],
        u[i] ≥ u[j] + y[j] * (tax_model.p[j] - tax_model.p[i])
    )
    if !isnothing(tax_model.U̲)
        @constraint(model, u .≥ tax_model.U̲)
    end
    weights = isnothing(tax_model.weights) ? ones(size(tax_model.pi)) : tax_model.weights
    if !isnothing(tax_model.U)
        @constraint(model, sum(u .* tax_model.pi .* weights) ≥ tax_model.U)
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

@kwdef mutable struct BaselineModelPSD <: TaxationModel
    p::Array{Float64, 3}
    pi::Array{Float64, 2}
    U̲::Union{Array{Float64, 2}, Nothing}
    U::Union{Float64, Nothing}
    weights::Union{Nothing, Array{Float64, 2}}=nothing

    c::LinearVariables{2}
    xc::NonlinearVariables{2}
    xm::NonlinearVariables{2}

    δc::Float64
    δm::Float64
    IC::Vector{Vector{Int}}=[Int[]]
end

function diff_operator(X::AbstractArray{T, N}, dim::Int) where {T, N}
    # Create an array of zeros with the same size as X
    Δ = zeros(AffExpr, size(X))

    # Define indices for all dimensions as Colon() initially
    indices = ntuple(d -> Colon(), N)

    # Calculate the forward difference for the first slice along the specified dimension
    front_indices = Base.setindex(indices, 1, dim)
    middle_indices = Base.setindex(indices, 2, dim)
    Δ[front_indices...] = X[middle_indices...] - X[front_indices...]

    # Calculate the backward difference for the last slice along the specified dimension
    back_indices = Base.setindex(indices, size(X, dim), dim)
    penultimate_indices = Base.setindex(indices, size(X, dim) - 1, dim)
    Δ[back_indices...] = X[back_indices...] - X[penultimate_indices...]

    # Calculate the central differences for the middle slices along the specified dimension
    for i in 2:size(X, dim) - 1
        prev_indices = Base.setindex(indices, i - 1, dim)
        next_indices = Base.setindex(indices, i + 1, dim)
        current_indices = Base.setindex(indices, i, dim)
        Δ[current_indices...] = (X[next_indices...] - X[prev_indices...]) / 2
    end

    return Δ
end


function BaselineModelPSD(
        pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
        pi::AbstractArray{<:Real, 2};
        x_node::Union{Nothing, ApproximationNode}=nothing,
        xc_node::Union{Nothing, ApproximationNode}=nothing,
        xm_node::Union{Nothing, ApproximationNode}=nothing,
        U̲::Union{AbstractArray{<:Real, 2}, Real, Nothing}=nothing, U::Union{Real, Nothing}=nothing,
        c_lower_bound::Union{Real, Nothing}=nothing,
        weights::Union{Nothing, AbstractArray{<:Real, 2}}=nothing,
        )
    if isnothing(xc_node)
        xc_node = x_node
    end
    if isnothing(xm_node)
        xm_node = x_node
    end
    dims = size(pi)
    @assert length(pc) == dims[1] && length(pm) == dims[2]

    p = get_coordinate_array(pc, pm)
    if isnothing(c_lower_bound)
        c = LinearVariables(dims)
    else
        c = LinearVariables(dims, domain_lb=c_lower_bound)
    end
    if typeof(U̲) <: Real
        U̲ = fill(U̲, dims)
    end
    xc = NonlinearVariables(xc_node, dims)
    xm = NonlinearVariables(xm_node, dims)
    return BaselineModelPSD(
        p=p, pi=pi, U̲=U̲, U=U, c=c, xc=xc, xm=xm,
        weights=weights, δc=pc[2]-pc[1], δm=pm[2]-pm[1]
    )
end


function IterativeAlgorithms.optimize_model!(
            tax_model::BaselineModelPSD,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)
    idx = CartesianIndices(tax_model.pi)

    c = define_vars!(model, tax_model.c, "c")
    xc, xc_nonlinear = define_vars!(model, tax_model.xc, "xc")
    xm, xm_nonlinear = define_vars!(model, tax_model.xm, "xm")
    u = c - tax_model.p[1, :, :] .* xc - tax_model.p[2, :, :] .* xm
    @constraint(
        model, diff_operator(u, 1) .== -tax_model.δc * xc 
    )
    @constraint(
        model, diff_operator(u, 2) .== -tax_model.δm * xm
    )
    xcc = -diff_operator(xc, 1) / tax_model.δc
    xmm = -diff_operator(xm, 2) / tax_model.δm
    xcm = -diff_operator(xc, 2) / tax_model.δm
    @constraint(model, xcc .≥ 0)
    @constraint(model, xmm .≥ 0)
    @constraint(
        model, [i ∈ eachindex(xcm)],
        [xcc[i]/2; xmm[i]; [xcm[i]]] in RotatedSecondOrderCone()
    )
    if !isnothing(tax_model.U̲)
        @constraint(model, u .≥ tax_model.U̲)
    end
    weights = isnothing(tax_model.weights) ? ones(size(tax_model.pi)) : tax_model.weights
    if !isnothing(tax_model.U)
        @constraint(model, sum(u .* tax_model.pi .* weights) ≥ tax_model.U)
    end

    obj = sum((c + xc_nonlinear + xm_nonlinear) .* tax_model.pi)
    @objective(model, Min, obj)
    @show "Added all the constraints!"
    optimize!(model)
    
    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, value.(c), do_clamp=false)
        set_values!(tax_model.xc, value.(xc), do_clamp=false)
        set_values!(tax_model.xm, value.(xm), do_clamp=false)
    end

    return status
end



end
