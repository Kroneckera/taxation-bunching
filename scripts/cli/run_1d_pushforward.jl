#!/usr/bin/env julia
"""
Run a 2D->1D pushforward + KDE + 1D solve pipeline from a TOML config.

Outputs are written under tutorials/runs/YYYYMMDD/<experiment_id>/.

Usage:
    julia --project=. scripts/cli/run_1d_pushforward.jl \
      --config configs/experiments/push_2d_to_1d_empirical_n200.toml

Examples:
    # Empirical N=200, full pipeline
    julia --project=. scripts/cli/run_1d_pushforward.jl \
      --config configs/experiments/push_2d_to_1d_empirical_n200.toml

    # Uniform N=50, pushforward only
    julia --project=. scripts/cli/run_1d_pushforward.jl \
      --config configs/experiments/push_2d_to_1d_uniform_n50.toml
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

function parse_args()
    settings = ArgParseSettings()
    @add_arg_table! settings begin
        "--config"
            help = "Path to TOML config"
            arg_type = String
            required = true
        "--run-suffix"
            help = "Optional suffix appended to experiment id"
            arg_type = String
            default = ""
        "--force"
            help = "Recompute outputs even if they already exist"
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

function resolve_empirical_npz(inputs_cfg::Dict{String, Any}, N::Int)
    npz_path = parse_optional_string(get(inputs_cfg, "npz_path", ""))
    if !isempty(npz_path)
        resolved = resolve_path(npz_path)
        isfile(resolved) || error("NPZ file not found: $resolved")
        return resolved
    end

    template = parse_optional_string(get(inputs_cfg, "npz_template", "price_grid_with_z_N{N}.npz"))
    search_paths = get(inputs_cfg, "npz_search_paths", ["data/processed", "data"])
    for base in search_paths
        candidate = resolve_path(joinpath(String(base), replace(template, "{N}" => string(N))))
        if isfile(candidate)
            return candidate
        end
    end
    error("NPZ file not found in search paths. Provide inputs.npz_path.")
end

function load_empirical_npz(npz_path::String)
    data_raw = npzread(npz_path)
    pc = Float64.(data_raw["pc"])
    pm = Float64.(data_raw["pm"])
    Pi = Float64.(data_raw["Pi"])
    N_data = Int(data_raw["N"])
    return pc, pm, Pi, N_data
end

function load_sample_npz(samples_path::String; rho::Float64, kappa::Float64)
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
    return p_eff, weights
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
    c_prior_ub::Float64, x_prior_ub::Float64
)
    x_func = GenericConvexFunction(
        x -> -x^zeta,
        x -> -zeta * x^(zeta - 1),
    )
    x_node = initialize_node(
        x_func,
        1e-6,
        x_prior_ub,
        0.1;
        domain_lb=1e-6,
        max_num_points=30,
    )

    if gamma < 0.999
        c_func = GenericConvexFunction(
            x -> (1 - gamma)^inv(1 - gamma) * x^inv(1 - gamma),
            x -> (1 - gamma)^inv(1 - gamma) * x^(inv(1 - gamma) - 1) * inv(1 - gamma),
        )
    elseif isapprox(gamma, 1.0; atol=1e-12)
        c_func = GenericConvexFunction(
            x -> exp(x),
            x -> exp(x),
        )
    else
        error("Unsupported gamma=$gamma (expected gamma<=1)")
    end

    c_node = initialize_node(
        c_func,
        -10.0,
        c_prior_ub,
        0.1;
        max_num_points=10,
    )

    return BaselineNonlinear1DModel(
        p,
        pi;
        c_node=c_node,
        x_node=x_node,
        U̲=u_bar,
        U=u_promise,
        weights=nothing,
        N=length(p),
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
        println(io, "# 2D->1D Pushforward Run")
        println(io)
        println(io, "This run was generated by `scripts/cli/run_1d_pushforward.jl`.")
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
    paths_cfg = get(cfg, "paths", Dict{String, Any}())
    inputs_cfg = get(cfg, "inputs", Dict{String, Any}())
    push_cfg = get(cfg, "pushforward", Dict{String, Any}())
    kde_cfg = get(cfg, "kde", Dict{String, Any}())
    solver_cfg = get(cfg, "solver", Dict{String, Any}())
    plots_cfg = get(cfg, "plots", Dict{String, Any}())

    experiment_id = String(get(exp_cfg, "id", "push_2d_to_1d"))
    description = String(get(exp_cfg, "description", ""))
    run_suffix = get(args, "run_suffix", "")
    if !isempty(run_suffix)
        experiment_id *= run_suffix
    end

    run_prepare = Bool(get(exp_cfg, "run_prepare", true))
    run_solve = Bool(get(exp_cfg, "run_solve", true))
    force = Bool(get(args, "force", false))

    runs_root = resolve_path(String(get(paths_cfg, "runs_root", "tutorials/runs")))
    date_tag = Dates.format(now(), "yyyymmdd")
    run_root = joinpath(runs_root, date_tag, experiment_id)
    ensure_dir(run_root)

    solutions_dir = ensure_dir(joinpath(run_root, "solutions"))
    inputs_dir = ensure_dir(joinpath(solutions_dir, "inputs"))
    solver_dir = ensure_dir(joinpath(solutions_dir, "solver"))
    plots_dir = ensure_dir(joinpath(run_root, "plots"))
    logs_dir = ensure_dir(joinpath(run_root, "logs"))
    metrics_dir = ensure_dir(joinpath(run_root, "metrics"))

    cp(config_path, joinpath(run_root, "config.toml"); force=true)
    write_run_readme(joinpath(run_root, "README.md"); config_path=config_path, description=description)

    if Bool(get(plots_cfg, "enabled", false))
        apply_plot_style(Int(get(plots_cfg, "dpi", 300)))
    end

    dist = lowercase(String(get(inputs_cfg, "dist", "empirical")))
    mode = lowercase(String(get(inputs_cfg, "mode", "grid")))
    N = Int(get(inputs_cfg, "grid_size", 100))
    normalize_pi_2d = Bool(get(inputs_cfg, "normalize_pi_2d", true))
    normalize_weights_flag = Bool(get(inputs_cfg, "normalize_weights", true))

    rho_cfg = parse_optional_float(get(push_cfg, "rho", 2.8))
    zeta_cfg = parse_optional_float(get(push_cfg, "zeta", nothing))
    kappa_cfg = parse_optional_float(get(push_cfg, "kappa", nothing))

    rho = rho_cfg === nothing ? (zeta_cfg === nothing ? 2.8 : 2 / zeta_cfg) : rho_cfg
    zeta = zeta_cfg === nothing ? 2 / rho : zeta_cfg
    kappa = kappa_cfg === nothing ? 1 / (2 * rho) : kappa_cfg

    M = Int(get(push_cfg, "grid_M", 20000))
    grid_min = parse_optional_float(get(push_cfg, "grid_min", nothing))
    grid_max = parse_optional_float(get(push_cfg, "grid_max", nothing))

    bandwidth = Float64(get(kde_cfg, "bandwidth", 0.006))
    bandwidths_cfg = get(kde_cfg, "bandwidths", nothing)
    norm_mode = Symbol(lowercase(String(get(kde_cfg, "normalize_pi", "none"))))
    bandwidths = Float64[]
    if bandwidths_cfg === nothing
        push!(bandwidths, bandwidth)
    else
        for bw in bandwidths_cfg
            push!(bandwidths, Float64(bw))
        end
    end

    inputs_1d_path = parse_optional_string(get(inputs_cfg, "inputs_1d_path", ""))
    inputs_1d_paths_cfg = get(inputs_cfg, "inputs_1d_paths", nothing)
    default_inputs_path = joinpath(inputs_dir, "inputs_1d.jld2")

    inputs_meta = Dict{String, Any}(
        "config_path" => config_path,
        "run_started_at" => Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
        "dist" => dist,
        "mode" => mode,
        "grid_size" => N,
        "grid_M" => M,
        "rho" => rho,
        "zeta" => zeta,
        "kappa" => kappa,
        "bandwidth" => bandwidth,
        "bandwidths" => bandwidths,
        "normalize_pi_2d" => normalize_pi_2d,
        "normalize_weights" => normalize_weights_flag,
        "normalize_pi" => String(norm_mode),
    )

    pc = Float64[]
    pm = Float64[]
    Pi = Array{Float64}(undef, 0, 0)
    npz_path = ""
    npz_sha = nothing
    inputs_1d_paths = String[]
    bandwidth_tags = String[]

    if run_prepare
        if !force && isfile(default_inputs_path) && length(bandwidths) == 1
            inputs_1d_path = default_inputs_path
            push!(inputs_1d_paths, inputs_1d_path)
            push!(bandwidth_tags, "default")
        else
            if mode == "grid"
                if dist == "empirical"
                    npz_path = resolve_empirical_npz(inputs_cfg, N)
                    pc, pm, Pi, N_data = load_empirical_npz(npz_path)
                    if N_data != N
                        @warn "NPZ N does not match config; using N from file" N_config=N N_file=N_data
                        N = N_data
                    end
                elseif dist == "uniform"
                    pc_bounds = Tuple(Float64.(get(inputs_cfg, "pc_bounds", [0.5, 1.0])))
                    pm_bounds = Tuple(Float64.(get(inputs_cfg, "pm_bounds", [0.5, 1.0])))
                    pc, pm, Pi = build_uniform_grid(N, pc_bounds, pm_bounds)
                else
                    error("Unknown dist: $dist")
                end

                if normalize_pi_2d
                    pi_sum_2d = sum(Pi)
                    if abs(pi_sum_2d - 1.0) > 1e-6
                        Pi ./= pi_sum_2d
                    end
                end

                if !isempty(npz_path)
                    npz_sha = sha256_file(npz_path)
                    inputs_meta["npz_path"] = npz_path
                    inputs_meta["npz_sha256"] = npz_sha
                end
            elseif mode == "samples"
                samples_path = parse_optional_string(get(inputs_cfg, "samples_path", ""))
                isempty(samples_path) && error("inputs.samples_path required for mode=samples")
                samples_path = resolve_path(samples_path)
                isfile(samples_path) || error("Samples file not found: $samples_path")
                inputs_meta["samples_path"] = samples_path
                inputs_meta["samples_sha256"] = sha256_file(samples_path)
            else
                error("Unknown inputs.mode: $mode")
            end

            p_eff = Float64[]
            weights = Float64[]
            if mode == "grid"
                p_eff = pushforward_2d_to_1d(pc, pm; rho=rho, kappa=kappa)
                weights = vec(Pi)
            else
                p_eff, weights = load_sample_npz(inputs_meta["samples_path"]; rho=rho, kappa=kappa)
            end

            if normalize_weights_flag
                weights = normalize_weights(weights)
            end

            p_min = grid_min === nothing ? minimum(p_eff) : grid_min
            p_max = grid_max === nothing ? maximum(p_eff) : grid_max
            p_grid = collect(LinRange(p_min, p_max, M))

            for bw in bandwidths
                bw_tag = replace(@sprintf("%.6g", bw), "." => "p", "-" => "m")
                sub_inputs_dir = length(bandwidths) > 1 ? ensure_dir(joinpath(inputs_dir, "bw_" * bw_tag)) : inputs_dir
                sub_plot_dir = length(bandwidths) > 1 ? ensure_dir(joinpath(plots_dir, "inputs", "bw_" * bw_tag)) : ensure_dir(joinpath(plots_dir, "inputs"))
                inputs_1d_path = joinpath(sub_inputs_dir, "inputs_1d.jld2")

                pi_raw = multivariate_kde(vec(p_eff)', vec(weights), (bw,), (p_grid,))
                pi_norm = normalize_pi(pi_raw, p_grid, norm_mode)

                inputs_results = Dict{String, Any}(
                    "dist" => dist,
                    "mode" => mode,
                    "npz_path" => isempty(npz_path) ? nothing : npz_path,
                    "samples_path" => get(inputs_meta, "samples_path", nothing),
                    "N" => N,
                    "M" => M,
                    "rho" => rho,
                    "zeta" => zeta,
                    "kappa" => kappa,
                    "gamma" => Float64(get(solver_cfg, "gamma", 0.0)),
                    "pi_bandwidth" => bw,
                    "pi_normalization" => String(norm_mode),
                    "U_bar" => parse_optional_float(get(solver_cfg, "U_bar", 0.0)),
                    "U" => parse_optional_float(get(solver_cfg, "U", nothing)),
                    "pc" => mode == "grid" ? pc : nothing,
                    "pm" => mode == "grid" ? pm : nothing,
                    "Pi_2d" => mode == "grid" ? Pi : nothing,
                    "p" => p_grid,
                    "pi_raw" => pi_raw,
                    "pi" => pi_norm,
                    "pi_sum" => sum(pi_raw),
                    "created_at" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
                )
                @save inputs_1d_path inputs_results

                push!(inputs_1d_paths, inputs_1d_path)
                push!(bandwidth_tags, bw_tag)

                if Bool(get(plots_cfg, "enabled", false))
                    pi_plot = plot(
                        p_grid,
                        pi_norm ./ sum(pi_norm),
                        xlabel = L"p",
                        ylabel = "Density (normalized)",
                        title = "1D distribution pi(p) bw=$(bw)",
                        label = nothing,
                        linewidth = 1.5,
                        color = :blue,
                        size = (800, 500),
                    )
                    savefig(pi_plot, joinpath(sub_plot_dir, "pi_distribution.png"))
                end
            end
        end
        if !isempty(inputs_1d_paths)
            inputs_meta["inputs_1d_paths"] = inputs_1d_paths
        end
    else
        if inputs_1d_paths_cfg !== nothing
            for path in inputs_1d_paths_cfg
                p = resolve_path(String(path))
                isfile(p) || error("Inputs file not found: $p")
                push!(inputs_1d_paths, p)
            end
        else
            isempty(inputs_1d_path) && error("inputs.inputs_1d_path must be set when run_prepare=false")
            inputs_1d_path = resolve_path(inputs_1d_path)
            isfile(inputs_1d_path) || error("Inputs file not found: $inputs_1d_path")
            push!(inputs_1d_paths, inputs_1d_path)
        end
        inputs_meta["inputs_1d_paths"] = inputs_1d_paths
    end

    write_json(joinpath(run_root, "inputs.json"), inputs_meta)

    if run_solve
        metric_rows = Vector{Dict{String, Any}}()

        for (idx, inputs_path) in enumerate(inputs_1d_paths)
            bw_tag = idx <= length(bandwidth_tags) ? bandwidth_tags[idx] : "bw"
            solver_path = joinpath(solver_dir, "solver_1d_bw_" * bw_tag * ".jld2")
            if !force && isfile(solver_path)
                continue
            end

            input_data = load(inputs_path)
            results = haskey(input_data, "inputs_results") ? input_data["inputs_results"] : input_data["results"]
            p = Float64.(results["p"])
            pi_raw = Float64.(get(results, "pi_raw", results["pi"]))
            pi_used = Float64.(results["pi"])

            gamma = Float64(get(solver_cfg, "gamma", get(results, "gamma", 0.0)))
            zeta_solve = Float64(get(solver_cfg, "zeta", zeta))
            u_bar = parse_optional_float(get(solver_cfg, "U_bar", get(results, "U_bar", nothing)))
            u_promise = parse_optional_float(get(solver_cfg, "U", get(results, "U", nothing)))

            c_prior_ub = Float64(get(solver_cfg, "c_prior_ub", 500.0))
            x_prior_ub = Float64(get(solver_cfg, "x_prior_ub", 500.0))

            model = build_baseline_1d_model(
                p,
                pi_used;
                zeta=zeta_solve,
                gamma=gamma,
                u_bar=u_bar,
                u_promise=u_promise,
                c_prior_ub=c_prior_ub,
                x_prior_ub=x_prior_ub,
            )

            solver_name = lowercase(String(get(solver_cfg, "solver", "gurobi")))
            solver_name in ("gurobi", "mosek", "highs") || error("Unsupported solver=$solver_name. Use gurobi|mosek|highs.")
            solver_log = joinpath(logs_dir, "solver_1d_" * solver_name * "_bw_" * bw_tag * ".log")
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
            pi_used = copy(model.pi)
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

            Pi_1d = pi_used ./ sum(pi_used)
            mean_c = sum(c_levels .* Pi_1d)
            mean_x = sum(x_levels .* Pi_1d)
            mean_y = sum(y_levels .* Pi_1d)
            mean_u = sum(u_vals .* Pi_1d)
            mean_tax = mean_y - mean_c

            solver_results = Dict{String, Any}(
                "inputs_path" => inputs_path,
                "N" => get(results, "N", nothing),
                "M" => length(p_grid),
                "gamma" => gamma,
                "zeta" => zeta_solve,
                "rho" => rho_solve,
                "pi_normalization" => String(norm_mode),
                "p" => p_grid,
                "pi" => pi_used,
                "pi_raw" => pi_raw,
                "c_stored" => c_stored,
                "x_stored" => x_stored,
                "u" => u_vals,
                "c_levels" => c_levels,
                "x_levels" => x_levels,
                "y_levels" => y_levels,
                "U_bar" => u_bar,
                "U" => u_promise,
                "mean_c" => mean_c,
                "mean_x" => mean_x,
                "mean_y" => mean_y,
                "mean_u" => mean_u,
                "mean_tax" => mean_tax,
                "elapsed_time" => elapsed,
                "timestamp" => Dates.format(now(), "yyyymmdd_HHMMSS"),
            )

            @save solver_path solver_results

            push!(metric_rows, Dict{String, Any}(
                "dist" => dist,
                "mode" => mode,
                "grid_size" => get(results, "N", nothing),
                "M" => length(p_grid),
                "gamma" => gamma,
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
                "mean_u" => mean_u,
                "mean_tax" => mean_tax,
                "elapsed_seconds" => elapsed,
            ))
        end

        if !isempty(metric_rows)
            columns = [
                "dist", "mode", "grid_size", "M", "gamma", "solver", "rho", "zeta", "bandwidth",
                "c_min", "c_max", "x_min", "x_max", "y_min", "y_max",
                "mean_c", "mean_y", "mean_u", "mean_tax", "elapsed_seconds",
            ]
            open(joinpath(metrics_dir, "summary.csv"), "w") do io
                write(io, join(columns, ",") * "\n")
                for row in metric_rows
                    fields = String[]
                    for col in columns
                        value = haskey(row, col) ? row[col] : ""
                        if value === nothing
                            push!(fields, "")
                        elseif value isa Float64 || value isa Float32
                            push!(fields, @sprintf("%.6g", value))
                        else
                            push!(fields, string(value))
                        end
                    end
                    write(io, join(fields, ",") * "\n")
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
