module Experiments

using JLD2
using JuMP
using HiGHS
using ..BaselineNonlinearModels
using ..Utilities
using ..IterativeAlgorithms
using ..VariablesModule
using ..ApproximationNodes
using ..ConvexFunctions
export run_experiment, get_experiment_results
export run_data_experiment, get_data_experiment_results


function build_optimizer(solver::Symbol; log_file::String="gurobi.log")
    if solver == :gurobi
        try
            @eval import Gurobi
        catch
            error(
                "solver=:gurobi selected, but Gurobi.jl is not available in this Julia environment.\n" *
                "Install optional solver support with:\n" *
                "  julia --project=. -e 'using Pkg; Pkg.add(\"Gurobi\")'\n" *
                "Then ensure the Gurobi solver is installed/licensed (GUROBI_HOME / GRB_LICENSE_FILE)."
            )
        end
        return optimizer_with_attributes(Gurobi.Optimizer,
            "OutputFlag" => 0,
            "LogFile" => log_file,
            "Crossover" => 0,
            "Method" => 2,
            "FeasibilityTol" => 1e-9,
            "OptimalityTol" => 1e-9,
        )
    elseif solver == :highs
        return optimizer_with_attributes(HiGHS.Optimizer,
            "output_flag" => false,
        )
    else
        error("Unknown solver=$(solver). Use :gurobi or :highs.")
    end
end

function run_experiment(
    ; N::Int, p_lb::Float64, p_ub::Float64,
    ζ::Float64, γ::Float64, λ::Float64=0.0,
    U̲::Union{Nothing, Float64}=nothing,
    U::Union{Nothing, Float64}=nothing,
    Δ::Union{Nothing, Float64}=nothing,
    num_disabled::Union{Nothing, Float64}=nothing,
    psd::Bool=true, c̲::Union{Nothing, Float64}=nothing,
    solver::Symbol=:gurobi
)
    if psd && solver == :highs
        error("solver=:highs does not support psd=true in Experiments.run_experiment.")
    end

    pc = LinRange(p_lb, p_ub, N)
    pm = LinRange(p_lb, p_ub, N)
    p̄ = sum(pc) / N
    Pi = ones(N, N) / N^2


    weights = exp.(λ/2 * ((pc .- p̄) .+ (pm .- p̄)'))
    if isnothing(Δ)
        z_vals = nothing
        z_dist = nothing
    else
        z_vals = collect(LinRange(1-Δ, 1+Δ, N^2))
        z_dist = ones(N^2) / N^2
    end
    tax_model = get_baseline_nonlinear_model(
        ζ, γ, pc, pm, Pi;
        weights=weights, U̲=U̲, c_prior_ub=10.0,
        psd=psd, U=U, z_vals=z_vals, z_dist=z_dist,
        num_disabled=num_disabled, c̲=c̲
    )
    if psd
        iter_schedule = get_default_schedule(
            final_error=1e-8, rate=0.25, IC_update_threshold=-1e-4, new_IC_threshold=-1e-4
        )
    else
        iter_schedule = get_default_schedule(
            final_error=1e-8, rate=0.25, IC_update_threshold=1e-4, new_IC_threshold=1e-4
        )
    end
    optimizer = build_optimizer(solver)
    iterate!(
        tax_model, iter_schedule, optimizer,
        valid_statuses=[MOI.FEASIBLE_POINT],
        callback=z_update_callback()
    )
    return tax_model
end


function get_experiment_results(;
        from_file::Bool=true, dirname="../compressed_results", kwargs...
    )
    filename = "$(dirname)/$(hash(kwargs)).jld2"
    if from_file && isfile(filename)
        return load_object(filename)
    else
        result = BaselineNonlinearModelData(
            run_experiment(; kwargs...),
            N=kwargs[:N],
            ζ=kwargs[:ζ],
            γ=kwargs[:γ]
        )
        save_object(filename, result)
        return result
    end
end


function run_data_experiment(
    data; N::Int, ζ::Float64, γ::Float64, λ::Float64=0.0,
    U̲::Union{Nothing, Float64}=nothing,
    U::Union{Nothing, Float64}=nothing,
    num_disabled::Union{Nothing, Float64}=nothing,
    psd::Bool=true, c̲::Union{Nothing, Float64}=nothing,
    pi_uniform_size::Real=0.0,
    z_uniform_size::Real=0.0,
    solver::Symbol=:gurobi, kwargs...
)
    if psd && solver == :highs
        error("solver=:highs does not support psd=true in Experiments.run_data_experiment.")
    end

    pc = data["pc"]
    pm = data["pm"]
    p̄ = sum(pc) / N
    Pi = (1 - pi_uniform_size) * data["Pi"] .+ pi_uniform_size / N^2
    z_vals = data["z_vals"]
    z_dist = (1 - z_uniform_size) * data["z_dist"] .+ z_uniform_size / length(z_vals) 

    weights = exp.(λ/2 * ((pc .- p̄) .+ (pm .- p̄)'))
    tax_model = get_baseline_nonlinear_model(
        ζ, γ, pc, pm, Pi;
        weights=weights, U̲=U̲, c_prior_ub=10.0,
        psd=psd, U=U, z_vals=z_vals, z_dist=z_dist,
        num_disabled=num_disabled, c̲=c̲
    )
    if psd
        iter_schedule = get_default_schedule(
            final_error=2e-8, rate=0.2, IC_update_threshold=-1e-4, new_IC_threshold=-1e-4
        )
    else
        iter_schedule = get_default_schedule(
            final_error=2e-8, rate=0.2, IC_update_threshold=1e-4, new_IC_threshold=1e-4
        )
    end
    optimizer = build_optimizer(solver)
    iterate!(
        tax_model, iter_schedule, optimizer,
        valid_statuses=[MOI.FEASIBLE_POINT],
        callback=z_update_callback()
    )
    return tax_model
end

function get_data_experiment_results(;
        from_file::Bool=true, dirname="../compressed_data_results", data=nothing, kwargs...
    )
    filename = "$(dirname)/$(hash(kwargs)).jld2"
    if from_file && isfile(filename)
        return load_object(filename)
    else
        result = nothing
        try
            result = BaselineNonlinearModelData(
                run_data_experiment(data; kwargs...),
                N=kwargs[:N],
                ζ=kwargs[:ζ],
                γ=kwargs[:γ]
            )
        catch e
            result = e
        end
        save_object(filename, result)
        return result
    end
end

end
