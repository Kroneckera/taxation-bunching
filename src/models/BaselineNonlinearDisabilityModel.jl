
module BaselineNonlinearModels
export BaselineNonlinearModel, BaselineNonlinearModelData
export get_baseline_nonlinear_model

using ..VariablesModule
using ..IterativeAlgorithms
using ..Utilities
using ..ApproximationNodes
using ..ConvexFunctions

using JuMP
using LinearAlgebra
using Random



@kwdef mutable struct BaselineNonlinearModel <: TaxationModel
    p::Array{Float64, 3}
    pi::Array{Float64, 2}
    U̲::Union{Array{Float64, 2}, Nothing}=nothing
    U::Union{Float64, Nothing}=nothing
    weights::Union{Nothing, Array{Float64, 2}}=nothing
    z::Union{Nothing, Array{Float64, 2}}=nothing
    z_vals::Union{Nothing, Array{Float64, 1}}=nothing
    z_dist::Union{Nothing, Array{Float64, 1}}=nothing

    c::NonlinearVariables{2}
    xc::NonlinearVariables{2}
    xm::NonlinearVariables{2}

    δc::Union{Float64, Nothing}=nothing
    δm::Union{Float64, Nothing}=nothing

    c₀::Union{NonlinearVariables{1}, Nothing}=nothing
    c̲::Union{Float64, Nothing}=nothing
    num_disabled::Union{Nothing, Float64}=nothing

    IC::Array{Vector{CartesianIndex{2}}, 2}
    psd::Bool=true

    N::Union{Nothing, Int}=nothing
    ζ::Union{Nothing, Float64}=nothing
    γ::Union{Nothing, Float64}=nothing
end


function BaselineNonlinearModel(
        pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
        pi::AbstractArray{<:Real, 2};
        IC::Union{Nothing, Array{Vector{CartesianIndex{2}}, 2}}=nothing,
        c_node::ApproximationNode,
        x_node::Union{Nothing, ApproximationNode}=nothing,
        xc_node::Union{Nothing, ApproximationNode}=nothing,
        xm_node::Union{Nothing, ApproximationNode}=nothing,
        U̲::Union{AbstractArray{<:Real, 2}, Real, Nothing}=nothing,
        U::Union{Real, Nothing}=nothing,
        weights::Union{Nothing, AbstractArray{<:Real, 2}}=nothing,
        z_vals::Union{Nothing, Array{Float64, 1}}=nothing,
        z_dist::Union{Nothing, Array{Float64, 1}}=nothing,
        num_disabled::Union{Nothing, Float64}=nothing,
        c̲::Union{Float64, Nothing}=nothing,
        psd::Bool=true,
        N::Union{Nothing, Int}=nothing,
        ζ::Union{Nothing, Float64}=nothing,
        γ::Union{Nothing, Float64}=nothing
        )
    if isnothing(xc_node)
        xc_node = x_node
    end
    if isnothing(xm_node)
        xm_node = x_node
    end
    if isnothing(IC)
        IC = fill(zeros(CartesianIndex{2}, 0), size(pi))
    end
    dims = size(pi)
    @assert length(pc) == dims[1] && length(pm) == dims[2]

    p = get_coordinate_array(pc, pm)
    c = NonlinearVariables(c_node, dims)
    if isnothing(num_disabled)
        c₀ = nothing
    else
        c₀ = NonlinearVariables(c_node, (1,))
    end
    xc = NonlinearVariables(xc_node, dims)
    xm = NonlinearVariables(xm_node, dims)

    if typeof(U̲) <: Real
        U̲ = fill(U̲, dims)
    end

    if !isnothing(z_vals)
        z = zeros(dims)
        ids = sortperm(z_vals)
        z_vals = z_vals[ids]
        z_dist = z_dist[ids]
        z_idx = 1

        local_z_dist = deepcopy(z_dist)
        Y = [-sum(item) for item in Iterators.product([1:k for k in dims]...)]
        ids = sortperm(vec(Y))
        Pi_sum = sum(pi)
        for i in ids
            local_m = pi[i] / Pi_sum
            while local_z_dist[z_idx] < local_m && z_idx < length(z_dist)
                z[i] += z_vals[z_idx] * local_z_dist[z_idx]
                local_m -= local_z_dist[z_idx]
                z_idx += 1
            end
            z[i] += z_vals[z_idx] * local_m
            z[i] /= (pi[i] / Pi_sum)
            local_z_dist[z_idx] -= local_m
        end
    else
        z = nothing
    end

    return BaselineNonlinearModel(
        p=p, pi=pi, U̲=U̲, U=U, c=c, xc=xc, xm=xm,
        weights=weights, δc=pc[2]-pc[1], δm=pm[2]-pm[1],
        z_vals=z_vals, z_dist=z_dist, z=z,
        num_disabled=num_disabled,
        c̲=c̲, c₀=c₀, psd=psd, IC=IC,
        N=N, ζ=ζ, γ=γ
    )
end


function IterativeAlgorithms.optimize_model!(
            tax_model::BaselineNonlinearModel,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)
    idx = CartesianIndices(tax_model.pi)

    c, c_nonlinear = define_vars!(model, tax_model.c, "c")
    xc, xc_nonlinear = define_vars!(model, tax_model.xc, "xc")
    xm, xm_nonlinear = define_vars!(model, tax_model.xm, "xm")
    u = c - tax_model.p[1, :, :] .* xc - tax_model.p[2, :, :] .* xm
    if tax_model.psd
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
    else
        @constraint(
            model, [i ∈ idx, j ∈ tax_model.IC[i]],
            u[i] ≥ c[j] - tax_model.p[1, i] * xc[j] - tax_model.p[2, i] * xm[j] 
        )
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
    if !isnothing(tax_model.U)
        lhs = sum(u .* tax_model.pi .* weights)
        @constraint(model, (1-d) * lhs + d * c₀ ≥ tax_model.U)
    end

    # define the objective function
    if isnothing(tax_model.z)
        obj = sum((c_nonlinear + xc_nonlinear + xm_nonlinear) .* tax_model.pi)
    else
        obj = sum((c_nonlinear + tax_model.z .* (xc_nonlinear + xm_nonlinear)) .* tax_model.pi)
    end
    @objective(model, Min, (1-d) * obj + d * c₀_nonlinear)

    optimize!(model)
    
    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, value.(c), do_clamp=false)
        set_values!(tax_model.xc, value.(xc), do_clamp=false)
        set_values!(tax_model.xm, value.(xm), do_clamp=false)
        if is_disabled && !(d ≈ 0.0)
            set_values!(tax_model.c₀, [value.(c₀)], do_clamp=false)
        end
    end

    return status
end

function IterativeAlgorithms.convex_IC_inputs(tax_model::BaselineNonlinearModel)
    u = (tax_model.c.values 
        - tax_model.p[1, :, :] .* tax_model.xc.values
        - tax_model.p[2, :, :] .* tax_model.xm.values)
    ∇u = zeros(size(tax_model.p)...)
    ∇u[1, :, :] = -tax_model.xc.values
    ∇u[2, :, :] = -tax_model.xm.values
    return u, ∇u, tax_model.p
end

function get_baseline_nonlinear_model(
    ζ::Real, γ::Real,
    pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
    Pi::AbstractArray{<:Real, 2};
    psd::Bool=true, U̲::Union{AbstractArray{<:Real, 2}, Real, Nothing}=nothing,
    U::Union{Real, Nothing}=nothing,
    weights::Union{Nothing, AbstractArray{<:Real, 2}}=nothing,
    x_prior_ub::Real=1.0, c_prior_ub::Real=10.0,
    x_lower_bound::Real=1e-7,
    num_disabled::Union{Nothing, Real}=nothing,
    c̲::Union{Float64, Nothing}=nothing,
    z_vals::Union{Nothing, Array{Float64, 1}}=nothing,
    z_dist::Union{Nothing, Array{Float64, 1}}=nothing,
    )

    x_func = GenericConvexFunction(
        x -> -x^ζ / 2,
        x -> -ζ * x^(ζ - 1) / 2,
    )
    x_node = initialize_node(x_func, x_lower_bound, x_prior_ub, 0.1; domain_lb=x_lower_bound, max_num_points=10)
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

    if psd
        return BaselineNonlinearModel(
            pc, pm, Pi, c_node=c_node, x_node=x_node,
            U̲=U̲, U=U, weights=weights, c̲=c̲, num_disabled=num_disabled, psd=psd,
            z_vals=z_vals, z_dist=z_dist, N=size(Pi, 1), ζ=ζ, γ=γ
        )
    else
        IC = get_irreducible_IC_constraints(size(Pi))
        return BaselineNonlinearModel(
            pc, pm, Pi, c_node=c_node, x_node=x_node,
            IC=IC, U̲=U̲, U=U, weights=weights, psd=psd, num_disabled=num_disabled,
            c̲=c̲, z_vals=z_vals, z_dist=z_dist, N=size(Pi, 1), ζ=ζ, γ=γ
        )
    end
end

function IterativeAlgorithms.get_y(tax_model::BaselineNonlinearModel)
    return (tax_model.xc.values .^ tax_model.ζ + tax_model.xm.values .^ tax_model.ζ) / 2
end

@kwdef mutable struct BaselineNonlinearModelData
    p::Array{Float64, 3}
    pi::Array{Float64, 2}
    U̲::Union{Array{Float64, 2}, Nothing}=nothing
    U::Union{Float64, Nothing}=nothing
    weights::Union{Nothing, Array{Float64, 2}}=nothing
    z::Union{Nothing, Array{Float64, 2}}=nothing

    c::Array{Float64, 2}
    xc::Array{Float64, 2}
    xm::Array{Float64, 2}

    δc::Union{Float64, Nothing}=nothing
    δm::Union{Float64, Nothing}=nothing

    c₀::Union{Float64, Nothing}=nothing
    c̲::Union{Float64, Nothing}=nothing
    num_disabled::Union{Nothing, Float64}=nothing

    psd::Bool=true

    N::Union{Nothing, Int}=nothing
    ζ::Union{Nothing, Float64}=nothing
    γ::Union{Nothing, Float64}=nothing
end

function BaselineNonlinearModelData(
        tax_model::BaselineNonlinearModel;
        ζ::Union{Nothing, Float64}=nothing,
        γ::Union{Nothing, Float64}=nothing,
        N::Union{Nothing, Int}=nothing
        )
    c₀ = isnothing(tax_model.c₀) ? nothing : tax_model.c₀.values[1]
    ζ = isnothing(ζ) ? tax_model.ζ : ζ
    γ = isnothing(γ) ? tax_model.γ : γ
    N = isnothing(N) ? tax_model.N : N
    
    return BaselineNonlinearModelData(
        p=tax_model.p, pi=tax_model.pi, U̲=tax_model.U̲, U=tax_model.U,
        weights=tax_model.weights, z=tax_model.z,
        c=tax_model.c.values, xc=tax_model.xc.values, xm=tax_model.xm.values,
        δc=tax_model.δc, δm=tax_model.δm, c₀=c₀, c̲=tax_model.c̲,
        num_disabled=tax_model.num_disabled, psd=tax_model.psd, ζ=ζ, γ=γ, N=N
    )
end

end
