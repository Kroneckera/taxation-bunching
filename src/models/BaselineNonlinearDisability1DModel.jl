
module BaselineNonlinear1DModels
export BaselineNonlinear1DModel, BaselineNonlinear1DModelData
export get_baseline_nonlinear_1D_model
export assign_z_negative_by_p!

using ..VariablesModule
using ..IterativeAlgorithms
using ..Utilities
using ..ApproximationNodes
using ..ConvexFunctions
using ..Utilities


using JuMP
using LinearAlgebra
using Random
using Interpolations



@kwdef mutable struct BaselineNonlinear1DModel <: TaxationModel
    p::Array{Float64, 1}
    pi::Array{Float64, 1}
    pi_sum::Float64=1.0  # Sum of pi for normalization (pi may be unnormalized for stability)
    U̲::Union{Array{Float64, 1}, Nothing}=nothing
    U::Union{Float64, Nothing}=nothing
    weights::Union{Nothing, Array{Float64, 1}}=nothing
    z::Union{Nothing, Array{Float64, 1}}=nothing
    z_vals::Union{Nothing, Array{Float64, 1}}=nothing
    z_dist::Union{Nothing, Array{Float64, 1}}=nothing

    c::NonlinearVariables{1}
    x::NonlinearVariables{1}

    c₀::Union{NonlinearVariables{1}, Nothing}=nothing
    c̲::Union{Float64, Nothing}=nothing
    num_disabled::Union{Nothing, Float64}=nothing

    N::Union{Nothing, Int}=nothing
    ζ::Union{Nothing, Float64}=nothing
    γ::Union{Nothing, Float64}=nothing
end


function BaselineNonlinear1DModel(
        p::AbstractVector{<:Real},
        pi::AbstractVector{<:Real};
        c_node::ApproximationNode,
        x_node::Union{Nothing, ApproximationNode}=nothing,
        U̲::Union{AbstractArray{<:Real, 1}, Real, Nothing}=nothing,
        U::Union{Real, Nothing}=nothing,
        weights::Union{Nothing, AbstractArray{<:Real, 1}}=nothing,
        z_vals::Union{Nothing, Array{Float64, 1}}=nothing,
        z_dist::Union{Nothing, Array{Float64, 1}}=nothing,
        num_disabled::Union{Nothing, Float64}=nothing,
        c̲::Union{Float64, Nothing}=nothing,
        psd::Bool=true,
        N::Union{Nothing, Int}=nothing,
        ζ::Union{Nothing, Float64}=nothing,
        γ::Union{Nothing, Float64}=nothing
        )
    N = isnothing(N) ? length(p) : N
    dims = (N, )
    c = NonlinearVariables(c_node, dims)
    if isnothing(num_disabled)
        c₀ = nothing
    else
        c₀ = NonlinearVariables(c_node, (1,))
    end
    x = NonlinearVariables(x_node, dims)

    if typeof(U̲) <: Real
        U̲ = fill(U̲, dims)
    end

    if !isnothing(z_vals)
        isnothing(z_dist) && error("z_dist must be provided when z_vals is provided.")
        length(z_vals) == length(z_dist) || error("z_vals and z_dist must have equal length.")
        ids = sortperm(z_vals)
        z_vals = Float64.(z_vals[ids])
        z_dist = Float64.(z_dist[ids])
        z_sum = sum(z_dist)
        z_sum > 0 || error("z_dist must have positive mass.")
        z_dist ./= z_sum
        z = ones(dims)
    else
        z = nothing
    end

    # Store sum of pi for normalization (pi kept unnormalized for numerical stability)
    pi_sum = sum(pi)

    return BaselineNonlinear1DModel(
        p=p, pi=pi, pi_sum=pi_sum, U̲=U̲, U=U, c=c, x=x,
        weights=weights,
        z_vals=z_vals, z_dist=z_dist, z=z,
        num_disabled=num_disabled,
        c̲=c̲, c₀=c₀,
        N=N, ζ=ζ, γ=γ
    )
end

"""
Assign a fixed z profile for 1D runs by negative sorting in p:
high z mass is assigned to low p mass.
"""
function assign_z_negative_by_p!(tax_model::BaselineNonlinear1DModel)
    if isnothing(tax_model.z_vals) || isnothing(tax_model.z_dist)
        tax_model.z = nothing
        return tax_model
    end

    pi_sum = sum(tax_model.pi)
    pi_sum > 0 || error("pi must have positive total mass to assign z.")

    z_vals = tax_model.z_vals
    z_dist_sorted = tax_model.z_dist ./ sum(tax_model.z_dist)
    local_z_dist = copy(z_dist_sorted)

    assigned_z = zeros(size(tax_model.pi))
    p_ids = sortperm(tax_model.p)  # negative sorting in p: low p gets high z
    z_idx = length(z_vals)         # start from highest z quantile
    eps = 1e-14

    for i in p_ids
        local_m = tax_model.pi[i] / pi_sum
        if local_m <= eps
            assigned_z[i] = z_vals[clamp(z_idx, 1, length(z_vals))]
            continue
        end

        remaining = local_m
        z_acc = 0.0

        while remaining > eps && z_idx >= 1
            take = min(local_z_dist[z_idx], remaining)
            if take > eps
                z_acc += z_vals[z_idx] * take
                local_z_dist[z_idx] -= take
                remaining -= take
            end

            if local_z_dist[z_idx] <= eps
                z_idx -= 1
            elseif take <= eps
                break
            end
        end

        if remaining > eps
            z_acc += z_vals[max(z_idx, 1)] * remaining
        end

        assigned_z[i] = z_acc / local_m
    end

    tax_model.z = assigned_z
    tax_model.z_vals = z_vals
    tax_model.z_dist = z_dist_sorted
    return tax_model
end


function IterativeAlgorithms.optimize_model!(
            tax_model::BaselineNonlinear1DModel,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)

    c, c_nonlinear = define_vars!(model, tax_model.c, "c")
    x, x_nonlinear = define_vars!(model, tax_model.x, "x")
    u = c - tax_model.p .* x
    for i in eachindex(c)
        if i ≠ 1
            @constraint(model, u[i] ≥ c[i-1] - tax_model.p[i] * x[i-1])
        end
        if i ≠ length(c)
            @constraint(model, u[i] ≥ c[i+1] - tax_model.p[i] * x[i+1])
        end
    end



    # add the consumption constraints
    if !isnothing(tax_model.c̲)
        @constraint(model, c .≥ tax_model.c̲)
    end

    # add participation constraints
    if !isnothing(tax_model.U̲)
        @constraint(model, u .≥ tax_model.U̲)
    end

    # the case of disabled people presented
    is_disabled = !isnothing(tax_model.num_disabled)
    # if the disabled parameter is not nothing, then the disabled parameter is used
    d = is_disabled ? tax_model.num_disabled : 0.0

    # add IC constraints for the disabled people
    if is_disabled && !(d ≈ 0.0)
        # c₀ corresponds to the consumption of the disabled people
        c₀, c₀_nonlinear = define_vars!(model, tax_model.c₀, "c₀")
        c₀ = c₀[1]
        c₀_nonlinear = c₀_nonlinear[1]
        @constraint(model, u .≥ c₀)
        if !isnothing(tax_model.c̲)
            @constraint(model, c₀ ≥ tax_model.c̲)
        end
    else
        c₀ = 0.0
        c₀_nonlinear = 0.0
        if is_disabled && !isnothing(tax_model.c̲)
            @constraint(model, u .≥ tax_model.c̲)
        end
    end

    weights = isnothing(tax_model.weights) ? ones(size(tax_model.pi)) : tax_model.weights

    # add promise keeping constraints
    # Note: pi may be unnormalized for numerical stability, so we scale by pi_sum
    # Constraint: E[u] >= U  =>  sum(u .* pi) / pi_sum >= U  =>  sum(u .* pi) >= U * pi_sum
    if !isnothing(tax_model.U)
        lhs = sum(u .* tax_model.pi .* weights)
        rhs = tax_model.U * tax_model.pi_sum
        @constraint(model, (1-d) * lhs + d * c₀ * tax_model.pi_sum ≥ rhs)
    end

    # define the objective function
    if isnothing(tax_model.z)
        obj = sum((c_nonlinear + x_nonlinear) .* tax_model.pi)
    else
        obj = sum((c_nonlinear + tax_model.z .* x_nonlinear) .* tax_model.pi)
    end
    @objective(model, Min, (1-d) * obj + d * c₀_nonlinear)

    optimize!(model)
    
    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, value.(c), do_clamp=true)
        set_values!(tax_model.x, value.(x), do_clamp=true)
        if is_disabled && !(d ≈ 0.0)
            set_values!(tax_model.c₀, [value.(c₀)], do_clamp=true)
        end
    end

    return status
end

function IterativeAlgorithms.convex_IC_inputs(tax_model::BaselineNonlinear1DModel)
    return nothing
end



@kwdef mutable struct BaselineNonlinear1DModelData
    p::Array{Float64, 1}
    pi::Array{Float64, 1}
    U̲::Union{Array{Float64, 1}, Nothing}=nothing
    U::Union{Float64, Nothing}=nothing
    weights::Union{Nothing, Array{Float64, 1}}=nothing
    z::Union{Nothing, Array{Float64, 1}}=nothing

    c::Array{Float64, 1}
    x::Array{Float64, 1}

    c₀::Union{Float64, Nothing}=nothing
    c̲::Union{Float64, Nothing}=nothing
    num_disabled::Union{Nothing, Float64}=nothing


    N::Union{Nothing, Int}=nothing
    ζ::Union{Nothing, Float64}=nothing
    γ::Union{Nothing, Float64}=nothing
end

function BaselineNonlinear1DModelData(
        tax_model::BaselineNonlinear1DModel;
        ζ::Union{Nothing, Float64}=nothing,
        γ::Union{Nothing, Float64}=nothing,
        N::Union{Nothing, Int}=nothing
        )
    c₀ = isnothing(tax_model.c₀) ? nothing : tax_model.c₀.values[1]
    ζ = isnothing(ζ) ? tax_model.ζ : ζ
    γ = isnothing(γ) ? tax_model.γ : γ
    N = isnothing(N) ? tax_model.N : N
    
    return BaselineNonlinear1DModelData(
        p=tax_model.p, pi=tax_model.pi, U̲=tax_model.U̲, U=tax_model.U,
        weights=tax_model.weights, z=tax_model.z,
        c=tax_model.c.values, x=tax_model.x.values,
        c₀=c₀, c̲=tax_model.c̲,
        num_disabled=tax_model.num_disabled, ζ=ζ, γ=γ, N=N
    )
end

function IterativeAlgorithms.get_y(tax_model::BaselineNonlinear1DModel)
    return tax_model.x.values .^ tax_model.ζ
end

function get_baseline_nonlinear_1D_model(
    x_func::ConvexFunction, c_func::ConvexFunction,
    p::AbstractVector{<:Real}, pi::AbstractVector{<:Real};
    U̲::Union{Real, Nothing}=nothing,
    U::Union{Real, Nothing}=nothing,
    weights::Union{Nothing, AbstractVector{<:Real}}=nothing,
    x_prior_ub::Real=500.0, c_prior_ub::Real=500.0,
    num_disabled::Union{Nothing, Real}=nothing,
    c̲::Union{Float64, Nothing}=nothing,
    z_vals::Union{Nothing, AbstractVector{<:Real}}=nothing,
    z_dist::Union{Nothing, AbstractVector{<:Real}}=nothing,
    N::Union{Nothing, Int}=nothing,
    ζ::Union{Nothing, Float64}=nothing,
    γ::Union{Nothing, Float64}=nothing
)
    p_vec = Float64.(p)
    pi_vec = Float64.(pi)
    length(p_vec) == length(pi_vec) || error("p and pi must have the same length.")

    x_node = initialize_node(
        x_func, 1e-8, Float64(x_prior_ub), 0.1;
        domain_lb=1e-8, max_num_points=30
    )
    if isnothing(c̲)
        c_node = initialize_node(
            c_func, -10.0, Float64(c_prior_ub), 0.1;
            max_num_points=10
        )
    else
        c_node = initialize_node(
            c_func, c̲, Float64(c_prior_ub), 0.1;
            max_num_points=10, domain_lb=c̲
        )
    end

    return BaselineNonlinear1DModel(
        p_vec, pi_vec;
        c_node=c_node,
        x_node=x_node,
        U̲=U̲,
        U=U,
        weights=isnothing(weights) ? nothing : Float64.(weights),
        z_vals=isnothing(z_vals) ? nothing : Float64.(z_vals),
        z_dist=isnothing(z_dist) ? nothing : Float64.(z_dist),
        num_disabled=isnothing(num_disabled) ? nothing : Float64(num_disabled),
        c̲=c̲,
        N=isnothing(N) ? length(p_vec) : N,
        ζ=ζ,
        γ=γ,
    )
end

function get_baseline_nonlinear_1D_model(
    M::Int, ζ::Real, γ::Real,
    pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
    Pi::AbstractArray{<:Real, 2};
    U̲::Union{Real, Nothing}=nothing,
    U::Union{Real, Nothing}=nothing,
    weights::Nothing=nothing,
    x_prior_ub::Real=500.0, c_prior_ub::Real=500.0,
    num_disabled::Union{Nothing, Real}=nothing,
    c̲::Union{Float64, Nothing}=nothing,
    z_vals::Union{Nothing, Array{Float64, 1}}=nothing,
    z_dist::Union{Nothing, Array{Float64, 1}}=nothing,
    pi_bandwidth::Real=6e-4
    )

    x_func = GenericConvexFunction(
        x -> -x^ζ,
        x -> -ζ * x^(ζ - 1),
    )
    x_node = initialize_node(x_func, 1e-8, x_prior_ub, 0.1; domain_lb=1e-8, max_num_points=30)
    if γ < 0.999
        c_func = GenericConvexFunction(
            x -> (1-γ)^inv(1-γ)*x^inv(1-γ),
            x -> (1-γ)^inv(1-γ)*x^(inv(1-γ) - 1) * inv(1-γ),
        )
    elseif γ ≈ 1
        c_func = GenericConvexFunction(
            x -> exp(x),
            x -> exp(x),
        )
    end
    if isnothing(c̲)
        c_node = initialize_node(
            c_func, -10.0, c_prior_ub, 0.1;
            max_num_points=10)
    else
        c_node = initialize_node(
            c_func, c̲, c_prior_ub, 0.1;
            max_num_points=10, domain_lb=c̲)
    end

    ρ = 2/ζ
    κ = 1 / (2ρ)
    ac = (pc / κ) .^ (-1/ρ)
    am = (pm / κ) .^ (-1/ρ)
    t = 2ρ / (ρ - 2)
    p = (ac .^ t .+ am' .^ t) .^ (1 - ρ/2)
    p = vec(2^(ρ/2) * κ * p)

    grid = collect(LinRange(minimum(p), maximum(p), M))
    pi_1d =  multivariate_kde(vec(p)', vec(Pi), (pi_bandwidth, ), (grid, ))
    return BaselineNonlinear1DModel(
        grid, pi_1d, c_node=c_node, x_node=x_node,
        U̲=U̲, U=U, weights=nothing, num_disabled=num_disabled,
        c̲=c̲, z_vals=z_vals, z_dist=z_dist, N=M, ζ=ζ, γ=γ
    )
end

end
