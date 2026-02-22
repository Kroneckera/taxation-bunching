module MaxResourcesWithAssignmentModule

export MaxResourcesWithAssignment
export convex_IC_inputs, optimize!, update_assignment!

using ..VariablesModule
using ..IterativeAlgorithms

using JuMP
using LinearAlgebra

mutable struct MaxResourcesWithAssignment{D} <: TaxationModel
    p₁::Array{Float64, D}
    p₂::Array{Float64, D}
    m::Array{Float64, D}
    z::Array{Float64, D}

    u::LinearVariables{D}

    c::LinearVariables{D}
    y₁::NonlinearVariables{D}
    y₂::NonlinearVariables{D}

    IC::Array{Vector{Int64}, D}

    firm_values::Vector{Float64}
    firm_density::Vector{Float64}
    ρ::Float64
    U_PK::Float64
end

function IterativeAlgorithms.convex_IC_inputs(
        tax_model::MaxResourcesWithAssignment{D}) where D
    ∇u = zeros(2, size(tax_model.m)...)
    ∇u[1, (Colon() for _ = 1:D)...] = -tax_model.y₁.values
    ∇u[2, (Colon() for _ = 1:D)...] = -tax_model.y₂.values

    x = zeros(2, size(tax_model.m)...)
    x[1, (Colon() for _ = 1:D)...] = tax_model.p₁
    x[2, (Colon() for _ = 1:D)...] = tax_model.p₂

    return tax_model.u.values, ∇u, x
end

function IterativeAlgorithms.optimize_model!(
            tax_model::MaxResourcesWithAssignment{D},
            optimizer, valid_statuses::Vector{MOI.ResultStatusCode}
        ) where D
    model = Model(optimizer)
    idx = LinearIndices(tax_model.m)

    u = define_vars!(model, tax_model.u, "u")
    c = define_vars!(model, tax_model.c, "c")
    y₁, y₁_nonlinear = define_vars!(model, tax_model.y₁, "y₁")
    y₂, y₂_nonlinear = define_vars!(model, tax_model.y₂, "y₂")

    @constraint(
        model, [i ∈ idx],
        u[i] == c[i] - tax_model.p₁[i] * y₁[i] - tax_model.p₂[i] * y₂[i]
    )
    @constraint(
        model, [i ∈ idx, j ∈ tax_model.IC[i]],
        u[i] - u[j]
            ≥ (tax_model.p₁[j] - tax_model.p₁[i]) * y₁[j]
            + (tax_model.p₂[j] - tax_model.p₂[i]) * y₂[j]
    )
    @constraint(
        model, sum(tax_model.m[i] * u[i] for i ∈ idx) ≥ tax_model.U_PK
    )

    obj = sum(
        (tax_model.m[i]
            * (c[i] + tax_model.z[i]*(y₁_nonlinear[i] + y₂_nonlinear[i])))
        for i in idx
    )

    set_objective_sense(model, MOI.MIN_SENSE)
    set_objective_function(model, obj)

    optimize!(model)
    solution_summary(model)

    status = primal_status(model)
    if status ∈ valid_statuses
        set_values!(tax_model.c, [value(c[i]) for i ∈ idx], do_clamp=true)
        set_values!(tax_model.y₁, [value(y₁[i]) for i ∈ idx], do_clamp=true)
        set_values!(tax_model.y₂, [value(y₂[i]) for i ∈ idx], do_clamp=true)
        set_values!(tax_model.u, [value(u[i]) for i ∈ idx], do_clamp=true)
    end
    @show minimum(tax_model.u.values)
    return status
end

function update_assignment!(tax_model::MaxResourcesWithAssignment{D}) where D
    new_z = zeros(size(tax_model.z))
    z_measure = tax_model.firm_density ./ sum(tax_model.firm_density)

    idx = sortperm(reshape(
        tax_model.y₁ .^ (2 / tax_model.ρ) + tax_model.y₂ .^ (2 / tax_model.ρ),
        length(tax_model.m)
    ))
    z_idx = 1

    for i in idx
        point_measure = tax_model.m[i]
        while (z_measure[z_idx] < point_measure
                && z_idx < length(tax_model.z_mass))
            new_z[i] += tax_model.firm_values[z_idx] * z_measure[z_idx]
            point_measure -= z_measure[z_idx]
            z_idx += 1
        end
        new_z[i] += tax_model.firm_values[z_idx] * point_measure
        new_z[i] /= tax_model.m[i]
        z_measure[z_idx] -= point_measure
    end
    @show norm(tax_model.z - new_z)
    tax_model.z = new_z
end

end
