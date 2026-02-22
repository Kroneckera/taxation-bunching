#!/usr/bin/env julia
"""
Run a single 2D->1D pushforward experiment from a frontend TOML config.
Outputs are written under `tutorials/runs/<experiment_id>/` (no date folder).

Usage:
  julia --project=. frontend/cli/run_1d_pushforward.jl \
    --config frontend/configs/pushforward1d_single.toml
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
Pkg.instantiate()

pushfirst!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))

using NumericTaxation
using ArgParse
using Dates
using JLD2
using JuMP
using HiGHS
using MathOptInterface
using NPZ
using Printf
using SHA
using Statistics
using TOML
using LaTeXStrings
using Plots

const MOI = MathOptInterface

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
ENV["MPLBACKEND"] = get(ENV, "MPLBACKEND", "Agg")

function root_dir()
    return abspath(joinpath(@__DIR__, "..", ".."))
end

function resolve_path(path::AbstractString)
    if isempty(path)
        return path
    end
    return isabspath(path) ? path : abspath(joinpath(root_dir(), path))
end

function ensure_dir(path::AbstractString)
    mkpath(path)
    return path
end

function sha256_file(path::AbstractString)
    open(path, "r") do io
        return bytes2hex(sha256(io))
    end
end

function json_escape(value::AbstractString)
    escaped = replace(value, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t")
    return "\"" * escaped * "\""
end

function json_value(value)
    if value === nothing
        return "null"
    elseif value isa Bool
        return value ? "true" : "false"
    elseif value isa Number
        return string(value)
    elseif value isa AbstractString
        return json_escape(value)
    elseif value isa AbstractVector
        inner = join([json_value(v) for v in value], ", ")
        return "[" * inner * "]"
    elseif value isa Dict
        keys_sorted = sort(collect(keys(value)))
        items = String[]
        for key in keys_sorted
            push!(items, json_escape(string(key)) * ": " * json_value(value[key]))
        end
        return "{" * join(items, ", ") * "}"
    else
        return json_escape(string(value))
    end
end

function write_json(path::AbstractString, value)
    open(path, "w") do io
        write(io, json_value(value))
        write(io, "\n")
    end
end

function parse_optional_float(value)
    if value === nothing
        return nothing
    elseif value isa AbstractString
        stripped = strip(value)
        if isempty(stripped) || lowercase(stripped) == "none" || lowercase(stripped) == "auto"
            return nothing
        end
        return parse(Float64, stripped)
    elseif value isa Number
        return Float64(value)
    else
        return nothing
    end
end

function parse_optional_string(value)
    if value === nothing
        return ""
    end
    return String(value)
end

function csv_escape(value::AbstractString)
    if occursin(r"[,\"]", value)
        return "\"" * replace(value, "\"" => "\"\"") * "\""
    end
    return value
end

function format_value(value)
    if value === nothing
        return ""
    elseif value isa Float64 || value isa Float32
        return @sprintf("%.6g", value)
    elseif value isa Bool
        return value ? "true" : "false"
    else
        return string(value)
    end
end

function write_csv(path::AbstractString, rows::Vector{Dict{String, Any}}, columns::Vector{String})
    open(path, "w") do io
        write(io, join(columns, ",") * "\n")
        for row in rows
            fields = String[]
            for col in columns
                value = haskey(row, col) ? format_value(row[col]) : ""
                push!(fields, csv_escape(value))
            end
            write(io, join(fields, ",") * "\n")
        end
    end
end

function parse_args()
    settings = ArgParseSettings()
    @add_arg_table! settings begin
        "--config"
            help = "Path to frontend TOML config"
            arg_type = String
            required = true
        "--run-suffix"
            help = "Optional suffix appended to experiment id"
            arg_type = String
            default = ""
        "--force"
            help = "Allow writing into an existing run directory"
            action = :store_true
    end
    return ArgParse.parse_args(settings)
end

function apply_plot_style(dpi::Int)
    gr()
    default(
        fontfamily = "Computer Modern",
        framestyle = :box,
        dpi = dpi,
        guidefontsize = 18,
        tickfontsize = 12,
        titlefontsize = 20,
        legendfontsize = 12,
        colorbar_tickfontsize = 10,
        right_margin = 5Plots.mm,
        bottom_margin = 5Plots.mm,
    )
end

function require_empirical_npz(input_cfg::Dict{String, Any})
    npz_cfg = parse_optional_string(get(input_cfg, "npz_path", ""))
    isempty(strip(npz_cfg)) && error("For empirical grid mode, [input].npz_path must point to a prebuilt NPZ file.")
    npz_path = resolve_path(npz_cfg)
    isfile(npz_path) || error("NPZ file not found: $(npz_path)")
    return npz_path
end

function load_empirical_npz(npz_path::String; use_z::Bool=false)
    data_raw = npzread(npz_path)
    pc = Float64.(data_raw["pc"])
    pm = Float64.(data_raw["pm"])
    Pi = Float64.(data_raw["Pi"])
    N_data = Int(data_raw["N"])
    z_vals = nothing
    z_dist = nothing
    if use_z
        haskey(data_raw, "z_vals") && haskey(data_raw, "z_dist") ||
            error("use_z=true requires z_vals and z_dist in NPZ: $(npz_path)")
        z_vals = Float64.(vec(data_raw["z_vals"]))
        z_dist = Float64.(vec(data_raw["z_dist"]))
        z_mass = sum(z_dist)
        z_mass > 0 || error("z_dist has non-positive total mass in NPZ: $(npz_path)")
        z_dist ./= z_mass
    end
    return pc, pm, Pi, N_data, z_vals, z_dist
end

function load_sample_npz(samples_path::String; rho::Float64, kappa::Float64, use_z::Bool=false)
    data_raw = npzread(samples_path)
    if haskey(data_raw, "p_eff")
        p_eff = Float64.(data_raw["p_eff"])
    elseif haskey(data_raw, "pc") && haskey(data_raw, "pm")
        pc = Float64.(data_raw["pc"])
        pm = Float64.(data_raw["pm"])
        p_eff = pushforward_2d_to_1d(pc, pm; rho=rho, kappa=kappa)
    else
        error("Samples NPZ must include p_eff or pc/pm arrays.")
    end
    if haskey(data_raw, "weights")
        weights = Float64.(data_raw["weights"])
    else
        weights = ones(length(p_eff))
    end
    length(weights) == length(p_eff) || error("weights length does not match p_eff length.")
    z_vals = nothing
    z_dist = nothing
    if use_z
        haskey(data_raw, "z_vals") && haskey(data_raw, "z_dist") ||
            error("use_z=true requires z_vals and z_dist in samples NPZ: $(samples_path)")
        z_vals = Float64.(vec(data_raw["z_vals"]))
        z_dist = Float64.(vec(data_raw["z_dist"]))
        z_mass = sum(z_dist)
        z_mass > 0 || error("z_dist has non-positive total mass in samples NPZ: $(samples_path)")
        z_dist ./= z_mass
    end
    return p_eff, weights, z_vals, z_dist
end

function normalize_weights(weights::AbstractVector{<:Real})
    w = Float64.(weights)
    s = sum(w)
    s > 0 || error("weights sum is non-positive; cannot normalize")
    return w ./ s
end

function build_uniform_grid(N::Int, pc_bounds::Tuple{Float64, Float64}, pm_bounds::Tuple{Float64, Float64})
    pc = collect(LinRange(pc_bounds[1], pc_bounds[2], N))
    pm = collect(LinRange(pm_bounds[1], pm_bounds[2], N))
    Pi = fill(1.0 / (N^2), N, N)
    return pc, pm, Pi
end

function pushforward_2d_to_1d(pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real}; rho::Float64, kappa::Float64)
    t = 2 * rho / (rho - 2)
    ac = (pc ./ kappa) .^ (-1 / rho)
    am = (pm ./ kappa) .^ (-1 / rho)
    p_eff = 2^(rho / 2) * kappa .* (ac .^ t .+ am' .^ t) .^ (1 - rho / 2)
    return vec(p_eff)
end

function normalize_pi(pi::AbstractVector{<:Real}, p::AbstractVector{<:Real}, mode::Symbol)
    pi_vec = Float64.(pi)
    if mode == :none
        return pi_vec
    end
    s = sum(pi_vec)
    s > 0 || error("pi sum is non-positive; cannot normalize")
    if mode == :sum
        return pi_vec ./ s
    elseif mode == :integral
        length(p) >= 2 || error("Need at least 2 grid points for integral normalization")
        delta_p = p[2] - p[1]
        delta_p > 0 || error("Non-positive grid spacing delta_p=$delta_p")
        return pi_vec ./ (s * delta_p)
    else
        error("Unknown normalization mode: $mode (use none|sum|integral)")
    end
end

function build_baseline_1d_model(p::Vector{Float64}, pi::Vector{Float64}; zeta::Float64, gamma::Float64,
    u_bar::Union{Nothing, Float64}, u_promise::Union{Nothing, Float64},
    c_prior_ub::Float64, x_prior_ub::Float64,
    z_vals::Union{Nothing, Vector{Float64}}=nothing, z_dist::Union{Nothing, Vector{Float64}}=nothing
)
    x_func = GenericConvexFunction(
        x -> -x^zeta,
        x -> -zeta * x^(zeta - 1),
    )

    c_func = if isapprox(gamma, 0.0; atol=1e-8)
        GenericConvexFunction(
            x -> x,
            x -> 1.0,
        )
    elseif isapprox(gamma, 1.0; atol=1e-8)
        GenericConvexFunction(
            x -> exp(x),
            x -> exp(x),
        )
    else
        GenericConvexFunction(
            x -> (1 + (1 - gamma) * x)^(1 / (1 - gamma)),
            x -> (1 + (1 - gamma) * x)^(gamma / (1 - gamma)),
        )
    end

    return get_baseline_nonlinear_1D_model(
        x_func,
        c_func,
        p,
        pi;
        U̲=u_bar,
        U=u_promise,
        c_prior_ub=c_prior_ub,
        x_prior_ub=x_prior_ub,
        z_vals=z_vals,
        z_dist=z_dist,
        ζ=zeta,
        γ=gamma,
    )
end

function solver_optimizer(solver::String, log_path::String)
    if solver == "mosek"
        try
            @eval import Mosek
        catch
            error(
                "solver=mosek selected, but Mosek.jl is not available in this Julia environment.\n" *
                "Install optional solver support with:\n" *
                "  julia --project=. -e 'using Pkg; Pkg.add(\"Mosek\")'\n" *
                "Then install/license MOSEK (MOSEKLM_LICENSE_FILE, etc.)."
            )
        end
        return optimizer_with_attributes(Mosek.Optimizer,
            "LOG" => 1,
            "MSK_IPAR_INTPNT_BASIS" => 0,
            "MSK_IPAR_INTPNT_MAX_ITERATIONS" => 5000,
            "MSK_DPAR_INTPNT_CO_TOL_DFEAS" => 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_PFEAS" => 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_REL_GAP" => 1e-9,
        )
    elseif solver == "gurobi"
        try
            @eval import Gurobi
        catch
            error(
                "solver=gurobi selected, but Gurobi.jl is not available in this Julia environment.\n" *
                "Install optional solver support with:\n" *
                "  julia --project=. -e 'using Pkg; Pkg.add(\"Gurobi\")'\n" *
                "Then ensure the Gurobi solver is installed/licensed (GUROBI_HOME / GRB_LICENSE_FILE)."
            )
        end
        return optimizer_with_attributes(Gurobi.Optimizer,
            "OutputFlag" => 1,
            "LogFile" => log_path,
            "Crossover" => 0,
            "Method" => 2,
            "BarHomogeneous" => 1,
            "FeasibilityTol" => 1e-9,
            "OptimalityTol" => 1e-9,
            "BarConvTol" => 1e-9,
        )
    elseif solver == "highs"
        return optimizer_with_attributes(HiGHS.Optimizer,
            "output_flag" => true,
        )
    else
        error("Unknown solver: $solver (expected gurobi|mosek|highs)")
    end
end

function write_run_readme(path::String; config_path::String, description::String)
    open(path, "w") do io
        println(io, "# 1D Pushforward Run")
        println(io)
        println(io, "This run was generated by `frontend/cli/run_1d_pushforward.jl`.")
        println(io)
        println(io, "- Config: `$(config_path)`")
        println(io, "- Purpose: $(description)")
        println(io, "- Inputs: `inputs.json`")
        println(io, "- Outputs:")
        println(io, "  - `solutions/inputs/` - 2D->1D pushforward + KDE inputs")
        println(io, "  - `solutions/solver/` - 1D solver outputs (if enabled)")
        println(io, "  - `plots/` - diagnostics (if enabled)")
        println(io, "  - `metrics/summary.csv` - summary statistics (if solver ran)")
        println(io, "  - `logs/` - solver + pipeline logs")
    end
end

function main()
    args = parse_args()
    config_path = resolve_path(args["config"])
    cfg = TOML.parsefile(config_path)

    exp_cfg = get(cfg, "experiment", Dict{String, Any}())
    mode = lowercase(String(get(exp_cfg, "mode", "")))
    mode == "pushforward1d" || error("[experiment].mode must be 'pushforward1d'")

    paths_cfg = get(cfg, "paths", Dict{String, Any}())
    input_cfg = get(cfg, "input", Dict{String, Any}())
    push_cfg = get(cfg, "pushforward", Dict{String, Any}())
    kde_cfg = get(cfg, "kde", Dict{String, Any}())
    model_cfg = get(cfg, "model", Dict{String, Any}())
    solver_cfg = get(cfg, "solver", Dict{String, Any}())
    plots_cfg = get(cfg, "plots", Dict{String, Any}())

    experiment_id = String(get(exp_cfg, "id", "frontend_pushforward1d"))
    run_suffix = String(get(args, "run_suffix", ""))
    if !isempty(run_suffix)
        experiment_id *= run_suffix
    end

    run_prepare = Bool(get(exp_cfg, "run_prepare", true))
    run_solve = Bool(get(exp_cfg, "run_solve", true))

    runs_root = resolve_path(String(get(paths_cfg, "runs_root", "tutorials/runs")))
    run_root = joinpath(runs_root, experiment_id)
    if isdir(run_root) && !Bool(get(args, "force", false))
        error("Run directory exists: $(run_root). Use --force or --run-suffix.")
    end

    solutions_dir = ensure_dir(joinpath(run_root, "solutions"))
    inputs_dir = ensure_dir(joinpath(solutions_dir, "inputs"))
    solver_dir = ensure_dir(joinpath(solutions_dir, "solver"))
    plots_dir = ensure_dir(joinpath(run_root, "plots"))
    logs_dir = ensure_dir(joinpath(run_root, "logs"))
    metrics_dir = ensure_dir(joinpath(run_root, "metrics"))

    cp(config_path, joinpath(run_root, "config.toml"); force=true)
    write_run_readme(joinpath(run_root, "README.md");
        config_path=config_path,
        description=String(get(exp_cfg, "description", "")))

    if Bool(get(plots_cfg, "enabled", true))
        apply_plot_style(Int(get(plots_cfg, "dpi", 300)))
    end

    dist = lowercase(String(get(input_cfg, "distribution", "empirical")))
    input_mode = lowercase(String(get(input_cfg, "input_mode", "grid")))
    N = Int(get(input_cfg, "grid_size", 100))

    normalize_pi_2d = Bool(get(input_cfg, "normalize_pi_2d", true))
    normalize_weights_flag = Bool(get(input_cfg, "normalize_weights", true))
    use_z = Bool(get(input_cfg, "use_z", false))

    rho = Float64(get(push_cfg, "rho", 2.8))
    zeta = parse_optional_float(get(model_cfg, "zeta", nothing))
    zeta = zeta === nothing ? 2 / rho : zeta
    kappa = 1 / (2 * rho)

    M = Int(get(push_cfg, "grid_M", 20000))
    grid_min = parse_optional_float(get(push_cfg, "grid_min", "auto"))
    grid_max = parse_optional_float(get(push_cfg, "grid_max", "auto"))

    bandwidth = Float64(get(kde_cfg, "bandwidth", 0.01))
    norm_mode = Symbol(lowercase(String(get(kde_cfg, "normalize_pi", "none"))))

    default_inputs_path = joinpath(inputs_dir, "inputs_1d.jld2")
    inputs_path = parse_optional_string(get(input_cfg, "inputs_1d_path", ""))
    if isempty(inputs_path)
        inputs_path = default_inputs_path
    else
        inputs_path = resolve_path(inputs_path)
    end

    inputs_meta = Dict{String, Any}(
        "config_path" => config_path,
        "run_started_at" => Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
        "distribution" => dist,
        "input_mode" => input_mode,
        "grid_size" => N,
        "grid_M" => M,
        "rho" => rho,
        "zeta" => zeta,
        "kappa" => kappa,
        "bandwidth" => bandwidth,
        "normalize_pi_2d" => normalize_pi_2d,
        "normalize_weights" => normalize_weights_flag,
        "normalize_pi" => String(norm_mode),
        "use_z" => use_z,
    )

    if run_prepare
        pc = Float64[]
        pm = Float64[]
        Pi = Array{Float64}(undef, 0, 0)
        npz_path = ""
        z_vals_input = nothing
        z_dist_input = nothing

        if input_mode == "grid"
            if dist == "empirical"
                npz_path = require_empirical_npz(input_cfg)
                pc, pm, Pi, N_data, z_vals_input, z_dist_input = load_empirical_npz(npz_path; use_z=use_z)
                N_data == N || error("Config grid_size=$(N) does not match NPZ N=$(N_data).")
                inputs_meta["npz_path"] = npz_path
                inputs_meta["npz_sha256"] = sha256_file(npz_path)
            elseif dist == "uniform"
                use_z && error("use_z=true is not supported for uniform grid mode in 1D pushforward.")
                pc_bounds = Tuple(Float64.(get(input_cfg, "pc_bounds", [0.5, 1.0])))
                pm_bounds = Tuple(Float64.(get(input_cfg, "pm_bounds", [0.5, 1.0])))
                pc, pm, Pi = build_uniform_grid(N, pc_bounds, pm_bounds)
            else
                error("[input].distribution must be 'uniform' or 'empirical'")
            end

            if normalize_pi_2d
                pi_sum_2d = sum(Pi)
                if abs(pi_sum_2d - 1.0) > 1e-6
                    Pi ./= pi_sum_2d
                end
            end

            p_eff = pushforward_2d_to_1d(pc, pm; rho=rho, kappa=kappa)
            weights = vec(Pi)

            if normalize_weights_flag
                weights = normalize_weights(weights)
            end

            p_min = grid_min === nothing ? minimum(p_eff) : grid_min
            p_max = grid_max === nothing ? maximum(p_eff) : grid_max
            p_grid = collect(LinRange(p_min, p_max, M))

            pi_raw = multivariate_kde(vec(p_eff)', vec(weights), (bandwidth,), (p_grid,))
            pi_used = normalize_pi(pi_raw, p_grid, norm_mode)

            inputs_results = Dict{String, Any}(
                "distribution" => dist,
                "input_mode" => input_mode,
                "N" => N,
                "M" => M,
                "rho" => rho,
                "zeta" => zeta,
                "kappa" => kappa,
                "gamma" => Float64(get(model_cfg, "gamma", 0.0)),
                "pi_bandwidth" => bandwidth,
                "pi_normalization" => String(norm_mode),
                "use_z" => use_z,
                "U_bar" => parse_optional_float(get(model_cfg, "U_bar", 0.0)),
                "U" => parse_optional_float(get(model_cfg, "U", "none")),
                "pc" => pc,
                "pm" => pm,
                "Pi_2d" => Pi,
                "p" => p_grid,
                "pi_raw" => pi_raw,
                "pi" => pi_used,
                "pi_sum" => sum(pi_raw),
                "created_at" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
            )
            if use_z
                inputs_results["z_vals"] = z_vals_input
                inputs_results["z_dist"] = z_dist_input
            end
            @save inputs_path inputs_results

            if Bool(get(plots_cfg, "enabled", true))
                input_plot_dir = ensure_dir(joinpath(plots_dir, "inputs"))
                pi_plot = plot(
                    p_grid,
                    pi_used ./ sum(pi_used),
                    xlabel = L"p",
                    ylabel = "Density (normalized)",
                    title = "1D distribution pi(p)",
                    label = nothing,
                    linewidth = 1.5,
                    color = :blue,
                    size = (800, 500),
                )
                savefig(pi_plot, joinpath(input_plot_dir, "pi_distribution.png"))
            end
        elseif input_mode == "samples"
            samples_path = parse_optional_string(get(input_cfg, "samples_path", ""))
            isempty(samples_path) && error("For samples mode, [input].samples_path must be provided.")
            samples_path = resolve_path(samples_path)
            isfile(samples_path) || error("Samples file not found: $(samples_path)")

            p_eff, weights, z_vals_input, z_dist_input = load_sample_npz(
                samples_path; rho=rho, kappa=kappa, use_z=use_z
            )
            if normalize_weights_flag
                weights = normalize_weights(weights)
            end

            p_min = grid_min === nothing ? minimum(p_eff) : grid_min
            p_max = grid_max === nothing ? maximum(p_eff) : grid_max
            p_grid = collect(LinRange(p_min, p_max, M))
            pi_raw = multivariate_kde(vec(p_eff)', vec(weights), (bandwidth,), (p_grid,))
            pi_used = normalize_pi(pi_raw, p_grid, norm_mode)

            inputs_results = Dict{String, Any}(
                "distribution" => dist,
                "input_mode" => input_mode,
                "N" => nothing,
                "M" => M,
                "rho" => rho,
                "zeta" => zeta,
                "kappa" => kappa,
                "gamma" => Float64(get(model_cfg, "gamma", 0.0)),
                "pi_bandwidth" => bandwidth,
                "pi_normalization" => String(norm_mode),
                "use_z" => use_z,
                "U_bar" => parse_optional_float(get(model_cfg, "U_bar", 0.0)),
                "U" => parse_optional_float(get(model_cfg, "U", "none")),
                "samples_path" => samples_path,
                "p" => p_grid,
                "pi_raw" => pi_raw,
                "pi" => pi_used,
                "pi_sum" => sum(pi_raw),
                "created_at" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
            )
            if use_z
                inputs_results["z_vals"] = z_vals_input
                inputs_results["z_dist"] = z_dist_input
            end
            @save inputs_path inputs_results

            inputs_meta["samples_path"] = samples_path
            inputs_meta["samples_sha256"] = sha256_file(samples_path)

            if Bool(get(plots_cfg, "enabled", true))
                input_plot_dir = ensure_dir(joinpath(plots_dir, "inputs"))
                pi_plot = plot(
                    p_grid,
                    pi_used ./ sum(pi_used),
                    xlabel = L"p",
                    ylabel = "Density (normalized)",
                    title = "1D distribution pi(p)",
                    label = nothing,
                    linewidth = 1.5,
                    color = :blue,
                    size = (800, 500),
                )
                savefig(pi_plot, joinpath(input_plot_dir, "pi_distribution.png"))
            end
        else
            error("[input].input_mode must be 'grid' or 'samples'.")
        end

        inputs_meta["inputs_1d_path"] = inputs_path
    else
        inputs_path = resolve_path(inputs_path)
        isfile(inputs_path) || error("Inputs file not found: $(inputs_path)")
        inputs_meta["inputs_1d_path"] = inputs_path
    end

    write_json(joinpath(run_root, "inputs.json"), inputs_meta)

    metric_rows = Vector{Dict{String, Any}}()

    if run_solve
        input_data = load(inputs_path)
        results = if haskey(input_data, "inputs_results")
            input_data["inputs_results"]
        elseif haskey(input_data, "results")
            input_data["results"]
        else
            error("Unsupported inputs file format: $(inputs_path)")
        end

        p = Float64.(results["p"])
        pi_raw = Float64.(get(results, "pi_raw", results["pi"]))
        pi_used = Float64.(results["pi"])

        gamma = Float64(get(model_cfg, "gamma", get(results, "gamma", 0.0)))
        zeta_solve = Float64(get(model_cfg, "zeta", get(results, "zeta", zeta)))
        u_bar = parse_optional_float(get(model_cfg, "U_bar", get(results, "U_bar", 0.0)))
        u_promise = parse_optional_float(get(model_cfg, "U", get(results, "U", "none")))
        use_z_solve = Bool(get(results, "use_z", use_z))
        z_vals_solve = nothing
        z_dist_solve = nothing
        if use_z_solve
            haskey(results, "z_vals") && haskey(results, "z_dist") ||
                error("use_z=true but z_vals/z_dist are missing in inputs file: $(inputs_path)")
            z_vals_solve = Float64.(vec(results["z_vals"]))
            z_dist_solve = Float64.(vec(results["z_dist"]))
        end

        c_prior_ub = Float64(get(model_cfg, "c_prior_ub", 500.0))
        x_prior_ub = Float64(get(model_cfg, "x_prior_ub", 500.0))

        model = build_baseline_1d_model(
            p,
            pi_used;
            zeta=zeta_solve,
            gamma=gamma,
            u_bar=u_bar,
            u_promise=u_promise,
            c_prior_ub=c_prior_ub,
            x_prior_ub=x_prior_ub,
            z_vals=z_vals_solve,
            z_dist=z_dist_solve,
        )
        if use_z_solve
            assign_z_negative_by_p!(model)
        end

        solver_name = lowercase(String(get(solver_cfg, "solver", "gurobi")))
        solver_name in ("gurobi", "mosek", "highs") || error("Unsupported solver=$solver_name. Use gurobi|mosek|highs.")
        solver_log = joinpath(logs_dir, "solver_1d_" * solver_name * ".log")
        optimizer = solver_optimizer(solver_name, solver_log)

        schedule = get_default_schedule(
            init_error=Float64(get(solver_cfg, "schedule_init_error", 0.8)),
            final_error=Float64(get(solver_cfg, "schedule_final_error", 1e-8)),
            rate=Float64(get(solver_cfg, "schedule_rate", 0.25)),
            IC_update_threshold=0.0,
            new_IC_threshold=typemax(Float64),
            old_IC_threshold=-typemax(Float64),
        )
        callback = get_default_callback(total_steps=length(schedule))

        start_time = time()
        iterate!(
            model,
            schedule,
            optimizer;
            valid_statuses=[MOI.FEASIBLE_POINT, MOI.UNKNOWN_RESULT_STATUS],
            callback=callback,
        )
        elapsed = time() - start_time

        c_stored = copy(model.c.values)
        x_stored = copy(model.x.values)
        p_grid = copy(model.p)
        pi_solver = copy(model.pi)
        u_vals = c_stored .- p_grid .* x_stored

        if isapprox(gamma, 0.0; atol=1e-8)
            c_levels = c_stored
        elseif isapprox(gamma, 1.0; atol=1e-8)
            c_levels = exp.(c_stored)
        else
            c_levels = (1 .+ (1 - gamma) .* c_stored) .^ (1 / (1 - gamma))
        end

        rho_solve = 2 / zeta_solve
        x_levels = x_stored .^ (1 / rho_solve)
        y_levels = IterativeAlgorithms.get_y(model)

        pi_prob = pi_solver ./ sum(pi_solver)
        mean_c = sum(c_levels .* pi_prob)
        mean_x = sum(x_levels .* pi_prob)
        mean_y = sum(y_levels .* pi_prob)
        mean_u = sum(u_vals .* pi_prob)
        mean_tax = mean_y - mean_c
        z_assigned = isnothing(model.z) ? nothing : copy(model.z)
        mean_z = isnothing(z_assigned) ? nothing : sum(z_assigned .* pi_prob)

        solver_results = Dict{String, Any}(
            "inputs_path" => inputs_path,
            "N" => get(results, "N", nothing),
            "M" => length(p_grid),
            "gamma" => gamma,
            "zeta" => zeta_solve,
            "rho" => rho_solve,
            "pi_normalization" => String(norm_mode),
            "p" => p_grid,
            "pi" => pi_solver,
            "pi_raw" => pi_raw,
            "c_stored" => c_stored,
            "x_stored" => x_stored,
            "u" => u_vals,
            "c_levels" => c_levels,
            "x_levels" => x_levels,
            "y_levels" => y_levels,
            "use_z" => use_z_solve,
            "z_vals" => z_vals_solve,
            "z_dist" => z_dist_solve,
            "z_assigned" => z_assigned,
            "U_bar" => u_bar,
            "U" => u_promise,
            "mean_c" => mean_c,
            "mean_x" => mean_x,
            "mean_y" => mean_y,
            "mean_z" => mean_z,
            "mean_u" => mean_u,
            "mean_tax" => mean_tax,
            "elapsed_time" => elapsed,
            "timestamp" => Dates.format(now(), "yyyymmdd_HHMMSS"),
        )

        solver_path = joinpath(solver_dir, "solver_1d.jld2")
        @save solver_path solver_results

        push!(metric_rows, Dict{String, Any}(
            "distribution" => dist,
            "input_mode" => input_mode,
            "grid_size" => get(results, "N", nothing),
            "M" => length(p_grid),
            "gamma" => gamma,
            "use_z" => use_z_solve,
            "solver" => solver_name,
            "rho" => rho_solve,
            "zeta" => zeta_solve,
            "bandwidth" => get(results, "pi_bandwidth", nothing),
            "c_min" => minimum(c_levels),
            "c_max" => maximum(c_levels),
            "x_min" => minimum(x_levels),
            "x_max" => maximum(x_levels),
            "y_min" => minimum(y_levels),
            "y_max" => maximum(y_levels),
            "mean_c" => mean_c,
            "mean_y" => mean_y,
            "mean_z" => mean_z,
            "mean_u" => mean_u,
            "mean_tax" => mean_tax,
            "elapsed_seconds" => elapsed,
            "output_solution" => solver_path,
        ))

        if Bool(get(plots_cfg, "enabled", true))
            solver_plot_dir = ensure_dir(joinpath(plots_dir, "solver"))

            p1 = plot(p_grid, c_levels; xlabel=L"p", ylabel="level", label="c", linewidth=1.5, color=:blue)
            plot!(p1, p_grid, y_levels; label="y", linewidth=1.5, color=:red)
            plot!(p1, p_grid, x_levels; label="x", linewidth=1.5, color=:green)
            savefig(p1, joinpath(solver_plot_dir, "solution_c_y_x.png"))

            tax_schedule = y_levels .- c_levels
            p2 = plot(p_grid, tax_schedule; xlabel=L"p", ylabel="T(p)", label=nothing, linewidth=1.5, color=:purple)
            savefig(p2, joinpath(solver_plot_dir, "tax_schedule.png"))

            # Approximate marginal tax rate dT/dy on sorted y grid.
            ord = sortperm(y_levels)
            y_sorted = y_levels[ord]
            t_sorted = tax_schedule[ord]
            dydx = diff(y_sorted)
            dtdx = diff(t_sorted)
            mtr = similar(dtdx)
            for i in eachindex(dtdx)
                if abs(dydx[i]) < 1e-12
                    mtr[i] = NaN
                else
                    mtr[i] = dtdx[i] / dydx[i]
                end
            end
            p3 = plot(y_sorted[2:end], mtr; xlabel="y", ylabel="dT/dy", label=nothing, linewidth=1.5, color=:orange)
            savefig(p3, joinpath(solver_plot_dir, "tax_rate.png"))

            p4 = plot(p_grid, u_vals; xlabel=L"p", ylabel="u", label=nothing, linewidth=1.5, color=:black)
            savefig(p4, joinpath(solver_plot_dir, "solution_u.png"))
        end
    end

    if !isempty(metric_rows)
        write_csv(
            joinpath(metrics_dir, "summary.csv"),
            metric_rows,
            [
                "distribution", "input_mode", "grid_size", "M", "gamma", "use_z", "solver", "rho", "zeta", "bandwidth",
                "c_min", "c_max", "x_min", "x_max", "y_min", "y_max",
                "mean_c", "mean_y", "mean_z", "mean_u", "mean_tax", "elapsed_seconds", "output_solution",
            ],
        )
    end

    manifest_rows = [Dict{String, Any}(
        "kind" => "pushforward1d",
        "distribution" => dist,
        "input_mode" => input_mode,
        "use_z" => use_z,
        "inputs_path" => inputs_path,
        "run_prepare" => run_prepare,
        "run_solve" => run_solve,
    )]
    write_csv(
        joinpath(run_root, "manifest.csv"),
        manifest_rows,
        ["kind", "distribution", "input_mode", "use_z", "inputs_path", "run_prepare", "run_solve"],
    )

    println("Run complete: $(run_root)")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
