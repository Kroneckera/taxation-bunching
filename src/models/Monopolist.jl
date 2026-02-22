
module MonopolistModels
export Monopolist

using ..VariablesModule
using ..IterativeAlgorithms
using ..Utilities
using ..ApproximationNodes

using JuMP
using LinearAlgebra

@kwdef mutable struct Monopolist <: TaxationModel
    p::Array{Float64, 3}
    pi::Array{Float64, 2}

    ux::NonlinearVariables{2}
    uy::NonlinearVariables{2}

    δc::Float64
    δm::Float64
    λ::Float64
    IC=[Int[]]
end

function Monopolist(
        pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
        pi::AbstractArray{<:Real, 2};
        λ::Real=10.0,
        u_node::Union{Nothing, ApproximationNode}=nothing,
        # IC::Array{Vector{CartesianIndex{2}}, 2},
        )
    dims = size(pi)
    @assert length(pc) == dims[1] && length(pm) == dims[2]

    p = get_coordinate_array(pc, pm)
    ux = NonlinearVariables(u_node, dims)
    uy = NonlinearVariables(u_node, dims)
    return Monopolist(
        p=p, pi=pi, ux=ux, uy=uy, δc=pc[2]-pc[1], δm=pm[2]-pm[1]
    )
end

function IterativeAlgorithms.convex_IC_inputs(tax_model::Monopolist)
    return nothing
end

function IterativeAlgorithms.optimize_model!(
            tax_model::Monopolist,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)
    idx = CartesianIndices(tax_model.pi)

    ux, ux_nonlinear = define_vars!(model, tax_model.ux, "xc")
    uy, uy_nonlinear = define_vars!(model, tax_model.uy, "xm")
    
    uxx = diff_operator(ux, 1) / tax_model.δc
    uxy = diff_operator(ux, 2) / tax_model.δm
    uyx = diff_operator(uy, 1) / tax_model.δc
    uyy = diff_operator(uy, 2) / tax_model.δm
    @constraint(model, uxy .== uyx)
    @constraint(model, uxx .≥ 0)
    @constraint(model, uyy .≥ 0)
    @constraint(
        model, [i ∈ eachindex(uxx)],
        [uxx[i]/2; uyy[i]; [uxy[i]]] in RotatedSecondOrderCone()
    )
    @constraint(model, sum(ux .* tax_model.pi) == 1/2)
    @constraint(model, sum(uy .* tax_model.pi) == 1/2)
    coef = 1 ./ max.(tax_model.p[1, :, :], tax_model.p[2, :, :]) .- 1
    obj = sum((coef .* (tax_model.p[1, :, :] .* ux + tax_model.p[2, :, :] .* uy) + ux_nonlinear + uy_nonlinear) .* tax_model.pi)
    @objective(model, Min, obj)
    optimize!(model)
    
    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.ux, value.(ux), do_clamp=false)
        set_values!(tax_model.uy, value.(uy), do_clamp=false)
    end

    return status
end

end