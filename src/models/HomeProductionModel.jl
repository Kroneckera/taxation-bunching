
module Sect4Models
export Sect4Model

using ..VariablesModule
using ..IterativeAlgorithms
using ..Utilities
using ..ApproximationNodes

using JuMP
using LinearAlgebra

@kwdef mutable struct Sect4Model <: TaxationModel
    p::Array{Float64, 3}
    pi::Array{Float64, 2}
    ρ::Float64

    c::LinearVariables{2}
    yc_obj::NonlinearVariables{2}
    ym_obj::NonlinearVariables{2}
    yc_constr::NonlinearVariables{2}
    ym_constr::NonlinearVariables{2}

    IC::Array{Vector{CartesianIndex{2}}, 2}
    U::Union{Float64, Nothing}=nothing
end

function init_sect4_model_from_alpha(
            αc::AbstractVector{<:Real}, αm::AbstractVector{<:Real},
            ρ::Real, pi::AbstractArray{<:Real, 2};
            IC::Array{Vector{CartesianIndex{2}}, 2},
            U::Union{Real, Nothing}=nothing,
            c_lower_bound::Union{Real, Nothing}=0.0,
        )
    dims = size(pi)
    @assert length(αc) == dims[1] && length(αm) == dims[2]

    κ = 2/ρ
    pc = κ ./ (αc .^ ρ)
    pm = κ ./ (αm .^ ρ)
    p = get_coordinate_array(pc, pm)
    if isnothing(c_lower_bound)
        c = LinearVariables(dims)
    else
        c = LinearVariables(dims, domain_lb=c_lower_bound)
    end
    yc_obj = NonlinearVariables(x_node, dims)
    ym_obj = NonlinearVariables(x_node, dims)
    yc_constr = NonlinearVariables(x_node, dims)
    ym_constr = NonlinearVariables(x_node, dims)
    return Sect4Model(
        p=p, pi=pi, ρ=ρ,
        c=c, yc_obj=yc_obj, ym_obj=ym_obj,
        yc_constr=yc_constr, ym_constr=ym_constr,
        IC=IC, U=U
    )
end


function IterativeAlgorithms.convex_IC_inputs(tax_model::Sect4Model)
    u = (tax_model.c.values 
        - tax_model.p[1, :, :] .* tax_model.xc.values
        - tax_model.p[2, :, :] .* tax_model.xm.values)
    ∇u = zeros(size(tax_model.p)...)
    ∇u[1, :, :] = -tax_model.xc.values
    ∇u[2, :, :] = -tax_model.xm.values
    return u, ∇u, tax_model.p
end

function IterativeAlgorithms.optimize_model!(
            tax_model::Sect4Model,
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        )
    model = Model(optimizer)
    idx = CartesianIndices(tax_model.pi)

    c = define_vars!(model, tax_model.c, "c")
    yc, yc_obj_nonlinear = define_vars!(model, tax_model.yc_obj, "yc_obj")
    ym, ym_obj_nonlinear = define_vars!(model, tax_model.ym_obj, "ym_obj")
    yc_constr, yc_constr_nonlinear = define_vars!(model, tax_model.yc_constr, "yc_constr")
    ym_constr, ym_constr_nonlinear = define_vars!(model, tax_model.ym_constr, "ym_constr")
    @constraint(model, yc .== yc_constr)
    @constraint(model, ym .== ym_constr)
    u = c - tax_model.p[1, :, :] .* yc - tax_model.p[2, :, :] .* ym
    @constraint(
        model, [i ∈ idx, j ∈ tax_model.IC[i]],
        u[i] ≥ c[j] - tax_model.p[1, i] * yc[j] - tax_model.p[2, i] * ym[j] 
    )
    if !isnothing(tax_model.U)
        @constraint(model, sum(u .* tax_model.pi) ≥ tax_model.U)
    end

    κ = 2 / tax_model.ρ
    αc = (κ / tax_model.p[1, :, :]) .^ (1 / tax_model.ρ)
    αm = (κ / tax_model.p[2, :, :]) .^ (1 / tax_model.ρ)
    @constraint(model, yc_constr_nonlinear ./ αc + ym_constr_nonlinear ./ αm .≤ 1)

    obj = sum((c + yc_obj_nonlinear + ym_obj_nonlinear) .* tax_model.pi)
    @objective(model, Min, obj)
    optimize!(model)
    
    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, value.(c), do_clamp=false)
        set_values!(tax_model.yc_obj, value.(yc), do_clamp=false)
        set_values!(tax_model.ym_obj, value.(ym), do_clamp=false)
        set_values!(tax_model.yc_constr, value.(yc_constr), do_clamp=false)
        set_values!(tax_model.ym_constr, value.(ym_constr), do_clamp=false)
    end

    return status
end

end
