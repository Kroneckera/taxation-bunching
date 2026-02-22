#!/usr/bin/env julia
"""
Run a single 2D experiment (uniform or empirical) from a frontend TOML config.
Outputs are written under `tutorials/runs/<experiment_id>/` (no date folder).

Usage:
  julia --project=. frontend/cli/run_2d_experiment.jl \
    --config frontend/configs/benchmark2d_single.toml
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
Pkg.instantiate()

pushfirst!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))

using NumericTaxation
using JuMP, HiGHS
using MathOptInterface
using JLD2, SHA, Dates, Printf, Statistics
using ArgParse
using TOML
using LaTeXStrings
using Plots

include(joinpath(@__DIR__, "..", "..", "src", "load_kde_data.jl"))

const MOI = MathOptInterface
const RHO = 2.8
const KAPPA = 1.0 / (2 * RHO)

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

function parse_optional_int(value)
    if value === nothing
        return nothing
    elseif value isa AbstractString
        stripped = strip(value)
        if isempty(stripped) || lowercase(stripped) == "none" || lowercase(stripped) == "auto"
            return nothing
        end
        return parse(Int, stripped)
    elseif value isa Integer
        return Int(value)
    elseif value isa Number
        return Int(round(value))
    else
        return nothing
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

function safe_clims(values)
    vmin, vmax = extrema(values)
    if isapprox(vmin, vmax; atol=1e-12, rtol=1e-12)
        delta = max(abs(vmin) * 0.01, 1e-6)
        return (vmin - delta, vmax + delta)
    end
    return (vmin, vmax)
end

function value_clims(values; min_rel_range=0.01, pad_frac=0.01)
    vmin, vmax = extrema(values)
    mean_val = mean(values)
    if isapprox(vmin, vmax; atol=1e-12, rtol=1e-12)
        delta = max(abs(mean_val) * pad_frac, 1e-6)
        return (mean_val - delta, mean_val + delta)
    end
    rel_range = (vmax - vmin) / max(abs(mean_val), 1e-12)
    if rel_range < min_rel_range
        pad = max(abs(mean_val) * pad_frac, 1e-6)
        return (mean_val - pad, mean_val + pad)
    end
    return (vmin, vmax)
end

function ratio_clims(ratio_xc, ratio_xm)
    vals = vcat(ratio_xc[:], ratio_xm[:])
    vmin, vmax = extrema(vals)
    mean_val = mean(vals)
    if isapprox(vmin, vmax; atol=1e-12, rtol=1e-12)
        delta = max(abs(mean_val) * 0.01, 1e-6)
        return (mean_val - delta, mean_val + delta)
    end
    rel_range = (vmax - vmin) / max(abs(mean_val), 1e-12)
    if rel_range < 0.01
        pad = 0.05 * abs(mean_val)
        return (mean_val - pad, mean_val + pad)
    end
    return (vmin, vmax)
end

orient_for_heatmap(mat::AbstractMatrix) = permutedims(mat)

function ability_axes(pc::AbstractVector, pm::AbstractVector)
    alpha_c = (KAPPA ./ pc) .^ (1 / RHO)
    alpha_m = (KAPPA ./ pm) .^ (1 / RHO)
    return (alpha_c = alpha_c, alpha_m = alpha_m)
end

function grid_cell_area(pc::AbstractVector, pm::AbstractVector)
    N = length(pc)
    M = length(pm)
    N > 0 || error("pc grid is empty")
    M > 0 || error("pm grid is empty")
    pc_range = maximum(pc) - minimum(pc)
    pm_range = maximum(pm) - minimum(pm)
    return (pc_range / N) * (pm_range / M)
end

function scale_pi_to_density(pi::AbstractArray{<:Real, 2}, pc::AbstractVector, pm::AbstractVector)
    cell_area = grid_cell_area(pc, pm)
    cell_area > 0 || error("Non-positive cell area for grid")
    return (Pi = pi ./ cell_area, cell_area = cell_area)
end

function sort_for_plot(axes, mats...)
    order_c = sortperm(axes.alpha_c)
    order_m = sortperm(axes.alpha_m)
    alpha_c = axes.alpha_c[order_c]
    alpha_m = axes.alpha_m[order_m]
    mats_sorted = map(m -> m[order_c, :][:, order_m], mats)
    return (alpha_c = alpha_c, alpha_m = alpha_m, mats = mats_sorted)
end

function to_levels(result)
    function inv_u(vals, gamma)
        if isapprox(gamma, 0.0; atol=1e-8)
            return vals
        elseif isapprox(gamma, 1.0; atol=1e-8)
            return exp.(vals)
        else
            base = 1 .+ (1 .- gamma) .* vals
            power = 1 / (1 - gamma)
            return map(x -> x > 0 ? x^power : NaN, base)
        end
    end
    c_levels = inv_u(result.c, result.γ)
    xc_levels = result.xc .^ (1 / RHO)
    xm_levels = result.xm .^ (1 / RHO)
    return (c = c_levels, xc = xc_levels, xm = xm_levels)
end

function allocation_panel(alpha_c, alpha_m, c_mat, xc_mat, xm_mat; save_prefix::AbstractString)
    xlim_range = (minimum(alpha_c), maximum(alpha_c))
    ylim_range = (minimum(alpha_m), maximum(alpha_m))
    xtick_vals = round.(LinRange(xlim_range..., 5), digits=2)
    ytick_vals = round.(LinRange(ylim_range..., 5), digits=2)

    common_kwargs = (
        color = :plasma,
        aspect_ratio = 1,
        framestyle = :box,
        xlims = xlim_range,
        ylims = ylim_range,
        xticks = xtick_vals,
        colorbar = :right,
        colorbar_tickfontsize = 12,
        xguidefontsize = 22,
        yguidefontsize = 22,
        xtickfontsize = 12,
        ytickfontsize = 12,
        titlefontsize = 22,
        right_margin = 8Plots.mm,
    )

    p1 = heatmap(alpha_c, alpha_m, orient_for_heatmap(c_mat);
        clims = value_clims(c_mat),
        xlabel = L"\alpha_c", ylabel = L"\alpha_m",
        title = L"\mathrm{Consumption}",
        yticks = ytick_vals,
        left_margin = 12Plots.mm,
        common_kwargs...)

    p2 = heatmap(alpha_c, alpha_m, orient_for_heatmap(xc_mat);
        clims = safe_clims(xc_mat),
        xlabel = L"\alpha_c", ylabel = "",
        title = L"\mathrm{Cognitive~effort}",
        yticks = (ytick_vals, fill("", length(ytick_vals))),
        left_margin = 2Plots.mm,
        common_kwargs...)

    p3 = heatmap(alpha_c, alpha_m, orient_for_heatmap(xm_mat);
        clims = safe_clims(xm_mat),
        xlabel = L"\alpha_c", ylabel = "",
        title = L"\mathrm{Manual~effort}",
        yticks = (ytick_vals, fill("", length(ytick_vals))),
        left_margin = 2Plots.mm,
        common_kwargs...)

    plt = plot(p1, p2, p3;
        layout = (1, 3),
        size = (2100, 600),
        left_margin = 8Plots.mm,
        right_margin = 5Plots.mm,
        top_margin = 5Plots.mm,
        bottom_margin = 8Plots.mm,
        background_color = :white)

    savepath = save_prefix * "_allocations.png"
    savefig(plt, savepath)
    return savepath
end

function ratio_panel(alpha_c, alpha_m, xc_mat, xm_mat; save_prefix::AbstractString)
    exp_val = RHO / (RHO - 2)
    alpha_c_pow = reshape(alpha_c .^ exp_val, :, 1)
    alpha_m_pow = reshape(alpha_m .^ exp_val, 1, :)
    ratio_xc = xc_mat ./ alpha_c_pow
    ratio_xm = xm_mat ./ alpha_m_pow

    clim = ratio_clims(ratio_xc, ratio_xm)
    xlim_range = (minimum(alpha_c), maximum(alpha_c))
    ylim_range = (minimum(alpha_m), maximum(alpha_m))
    xtick_vals = round.(LinRange(xlim_range..., 5), digits=2)
    ytick_vals = round.(LinRange(ylim_range..., 5), digits=2)

    common_kwargs = (
        color = :plasma,
        clims = clim,
        aspect_ratio = 1,
        framestyle = :box,
        xlims = xlim_range,
        ylims = ylim_range,
        xticks = xtick_vals,
        colorbar = :right,
        colorbar_tickfontsize = 12,
        xguidefontsize = 22,
        yguidefontsize = 22,
        xtickfontsize = 12,
        ytickfontsize = 12,
        titlefontsize = 22,
        right_margin = 8Plots.mm,
    )

    p1 = heatmap(alpha_c, alpha_m, orient_for_heatmap(ratio_xc);
        xlabel = L"\alpha_c", ylabel = L"\alpha_m",
        title = L"x_c / \alpha_c^{\rho/(\rho-2)}",
        yticks = ytick_vals,
        left_margin = 12Plots.mm,
        common_kwargs...)

    p2 = heatmap(alpha_c, alpha_m, orient_for_heatmap(ratio_xm);
        xlabel = L"\alpha_c", ylabel = "",
        title = L"x_m / \alpha_m^{\rho/(\rho-2)}",
        yticks = (ytick_vals, fill("", length(ytick_vals))),
        left_margin = 2Plots.mm,
        common_kwargs...)

    plt = plot(p1, p2;
        layout = (1, 2),
        size = (1400, 600),
        left_margin = 8Plots.mm,
        right_margin = 5Plots.mm,
        top_margin = 5Plots.mm,
        bottom_margin = 8Plots.mm,
        background_color = :white)

    savepath = save_prefix * "_ratios.png"
    savefig(plt, savepath)
    return savepath
end

function gamma_tag(gamma::Float64)
    if isapprox(gamma, 0.0; atol=1e-8)
        return "gamma0"
    elseif isapprox(gamma, 1.0; atol=1e-8)
        return "gamma1"
    else
        return "gamma" * replace(@sprintf("%.2f", gamma), "." => "p")
    end
end

function build_uniform_data(N::Int, pc_bounds::Tuple{Float64, Float64}, pm_bounds::Tuple{Float64, Float64})
    pc = collect(LinRange(pc_bounds..., N))
    pm = collect(LinRange(pm_bounds..., N))
    pi_mass = fill(1.0 / N^2, N, N)
    scaled = scale_pi_to_density(pi_mass, pc, pm)
    return (
        pc = pc,
        pm = pm,
        Pi = scaled.Pi,
        z_vals = [1.0],
        z_dist = [1.0],
        cell_area = scaled.cell_area,
        N = N,
    )
end

function build_empirical_data(npz_path::AbstractString; use_z::Bool=true)
    data = load_kde_data(npz_path)
    z_vals = if use_z && data["has_z"]
        data["z_vals"]
    else
        [1.0]
    end
    z_dist = if use_z && data["has_z"]
        data["z_dist"]
    else
        [1.0]
    end
    scaled = scale_pi_to_density(data["Pi"], data["pc"], data["pm"])
    return (
        pc = data["pc"],
        pm = data["pm"],
        Pi = scaled.Pi,
        z_vals = z_vals,
        z_dist = z_dist,
        N = data["N"],
        cell_area = scaled.cell_area,
    )
end

function clear_ic!(model)
    for idx in eachindex(model.IC)
        model.IC[idx] = CartesianIndex{2}[]
    end
    return model
end

function optimizer_for(solver::Symbol, log_path::AbstractString)
    if solver == :gurobi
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
            "BarIterLimit" => 10000,
            "FeasibilityTol" => 1e-9,
            "OptimalityTol" => 1e-9,
            "BarConvTol" => 1e-9,
        )
    elseif solver == :mosek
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
            "MSK_IPAR_LOG" => 1,
            "MSK_DPAR_INTPNT_CO_TOL_DFEAS" => 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_PFEAS" => 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_MU_RED" => 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_REL_GAP" => 1e-9,
            "MSK_DPAR_INTPNT_CO_TOL_INFEAS" => 1e-9,
        )
    elseif solver == :highs
        return optimizer_with_attributes(HiGHS.Optimizer,
            "output_flag" => true,
        )
    else
        error("Unknown solver $(solver). Use gurobi, mosek, or highs.")
    end
end

function build_schedule(cfg::Dict{String, Any})
    init_error = Float64(get(cfg, "schedule_init_error", 0.8))
    final_error = Float64(get(cfg, "schedule_final_error", 1e-8))
    rate = Float64(get(cfg, "schedule_rate", 0.25))
    update_ic = Bool(get(cfg, "schedule_update_ic", false))
    ic_update_threshold = Float64(get(cfg, "schedule_ic_update_threshold", 1e-4))
    new_ic_threshold = Float64(get(cfg, "schedule_new_ic_threshold", 1e-4))
    old_ic_threshold = Float64(get(cfg, "schedule_old_ic_threshold", 1e18))
    num_points_multiplier = Int(get(cfg, "schedule_num_points_multiplier", 2))

    if update_ic
        return get_default_schedule(
            init_error = init_error,
            final_error = final_error,
            rate = rate,
            IC_update_threshold = ic_update_threshold,
            new_IC_threshold = new_ic_threshold,
            old_IC_threshold = old_ic_threshold,
            num_points_multiplier = num_points_multiplier,
        )
    end

    return get_default_schedule(
        init_error = init_error,
        final_error = final_error,
        rate = rate,
        IC_update_threshold = 0.0,
        new_IC_threshold = typemax(Float64),
        old_IC_threshold = -typemax(Float64),
        num_points_multiplier = num_points_multiplier,
    )
end

function reset_node_points!(vars::NonlinearVariables{D}, num_points::Int) where {D}
    num_points >= 2 || error("num_points must be >= 2")
    for node in vars.approximations
        node.points = collect(LinRange(node.lb, node.ub, num_points))
        node.max_num_points = num_points
    end
end

function apply_point_overrides!(tax_model, cfg::Dict{String, Any})
    x_points = get(cfg, "x_node_points", nothing)
    if !isnothing(x_points)
        x_points = Int(x_points)
        for field_name in (:xc, :xm)
            if field_name in fieldnames(typeof(tax_model))
                field = getfield(tax_model, field_name)
                if field isa NonlinearVariables
                    reset_node_points!(field, x_points)
                end
            end
        end
    end

    c_points = get(cfg, "c_node_points", nothing)
    if !isnothing(c_points)
        c_points = Int(c_points)
        for field_name in (:c, :c₀)
            if field_name in fieldnames(typeof(tax_model))
                field = getfield(tax_model, field_name)
                if field isa NonlinearVariables
                    reset_node_points!(field, c_points)
                end
            end
        end
    end
end

function write_run_readme(path::AbstractString, description::AbstractString)
    open(path, "w") do io
        write(io, "# 2D Experiment Run\n\n")
        write(io, "This run was generated by `frontend/cli/run_2d_experiment.jl`.\n\n")
        if !isempty(strip(description))
            write(io, "- Purpose: $(description)\n")
        end
        write(io, "- Inputs: `inputs.json`\n")
        write(io, "- Outputs:\n")
        write(io, "  - `solutions/` — solver outputs (.jld2)\n")
        write(io, "  - `plots/` — diagnostic figures\n")
        write(io, "  - `metrics/summary.csv` — ranges and ratio checks\n")
        write(io, "  - `manifest.csv` — run inventory\n")
        write(io, "  - `logs/` — solver logs\n")
    end
end

function main()
    args = parse_args()
    config_path = resolve_path(args["config"])
    cfg = TOML.parsefile(config_path)

    exp_cfg = get(cfg, "experiment", Dict{String, Any}())
    mode = lowercase(String(get(exp_cfg, "mode", "")))
    mode == "2d" || error("[experiment].mode must be '2d'")

    paths_cfg = get(cfg, "paths", Dict{String, Any}())
    input_cfg = get(cfg, "input", Dict{String, Any}())
    model_cfg = get(cfg, "model", Dict{String, Any}())
    solver_cfg = get(cfg, "solver", Dict{String, Any}())
    plots_cfg = get(cfg, "plots", Dict{String, Any}())

    experiment_id = String(get(exp_cfg, "id", "frontend_2d"))
    run_suffix = String(get(args, "run_suffix", ""))
    if !isempty(run_suffix)
        experiment_id *= run_suffix
    end

    runs_root = resolve_path(String(get(paths_cfg, "runs_root", "tutorials/runs")))
    run_root = joinpath(runs_root, experiment_id)
    if isdir(run_root) && !Bool(get(args, "force", false))
        error("Run directory exists: $(run_root). Use --force or --run-suffix.")
    end

    solutions_dir = ensure_dir(joinpath(run_root, "solutions"))
    solver_dir = ensure_dir(joinpath(solutions_dir, "solver"))
    plots_dir = ensure_dir(joinpath(run_root, "plots"))
    metrics_dir = ensure_dir(joinpath(run_root, "metrics"))
    logs_dir = ensure_dir(joinpath(run_root, "logs"))

    cp(config_path, joinpath(run_root, "config.toml"); force=true)

    if Bool(get(plots_cfg, "enabled", true))
        apply_plot_style(Int(get(plots_cfg, "dpi", 300)))
    end

    distribution = lowercase(String(get(input_cfg, "distribution", "uniform")))
    grid_size = Int(get(input_cfg, "grid_size", 50))

    data = nothing
    npz_path = ""
    if distribution == "uniform"
        pc_bounds = Tuple(Float64.(get(input_cfg, "pc_bounds", [0.5, 1.0])))
        pm_bounds = Tuple(Float64.(get(input_cfg, "pm_bounds", [0.5, 1.0])))
        data = build_uniform_data(grid_size, pc_bounds, pm_bounds)
    elseif distribution == "empirical"
        npz_cfg = String(get(input_cfg, "npz_path", ""))
        isempty(strip(npz_cfg)) && error("For empirical mode, [input].npz_path must point to a prebuilt NPZ file.")
        npz_path = resolve_path(npz_cfg)
        isfile(npz_path) || error("NPZ file not found: $(npz_path)")
        use_z = Bool(get(input_cfg, "use_z", true))
        data = build_empirical_data(npz_path; use_z=use_z)
        data.N == grid_size || error("Config grid_size=$(grid_size) does not match NPZ N=$(data.N).")
    else
        error("[input].distribution must be 'uniform' or 'empirical'.")
    end

    gamma = Float64(get(model_cfg, "gamma", 0.0))
    zeta = Float64(get(model_cfg, "zeta", 2 / 2.8))
    outside_option = parse_optional_float(get(model_cfg, "outside_option", "none"))
    promise_level = parse_optional_float(get(model_cfg, "promise_level", 0.0))
    c_lower = parse_optional_float(get(model_cfg, "c_lower", "none"))

    psd = Bool(get(solver_cfg, "psd", false))
    enforce_ic = Bool(get(solver_cfg, "enforce_ic", false))
    reuse_solution = Bool(get(solver_cfg, "reuse_solution", true))
    max_attempts_per_step = parse_optional_int(get(solver_cfg, "max_attempts_per_step", nothing))
    allow_nonproper_stop = Bool(get(solver_cfg, "allow_nonproper_stop", false))
    solver_name = Symbol(lowercase(String(get(solver_cfg, "solver", "gurobi"))))
    solver_name in (:gurobi, :mosek, :highs) || error("Unsupported solver=$(solver_name). Use gurobi, mosek, or highs.")
    if solver_name == :highs && psd
        error("solver=highs does not support psd=true in this CLI. Use solver=gurobi|mosek or set psd=false.")
    end

    label = "solver_" * distribution * "_" * gamma_tag(gamma) * "_N" * string(length(data.pc))
    out_path = joinpath(solver_dir, label * ".jld2")
    log_path = joinpath(logs_dir, label * "_" * string(solver_name) * ".log")

    result = nothing
    if reuse_solution && !Bool(get(args, "force", false)) && isfile(out_path)
        result = load_object(out_path)
    else
        x_prior_ub = Float64(get(solver_cfg, "x_prior_ub", 100.0))
        x_lower_bound = Float64(get(solver_cfg, "x_lower_bound", 1e-7))
        c_prior_ub = Float64(get(solver_cfg, "c_prior_ub", 1000.0))

        model = get_baseline_nonlinear_model(
            zeta,
            gamma,
            data.pc,
            data.pm,
            data.Pi;
            psd = psd,
            U̲ = outside_option,
            U = promise_level,
            z_vals = data.z_vals,
            z_dist = data.z_dist,
            num_disabled = nothing,
            c̲ = c_lower,
            c_prior_ub = c_prior_ub,
            x_prior_ub = x_prior_ub,
            x_lower_bound = x_lower_bound,
        )

        if !psd && !enforce_ic && model isa BaselineNonlinearModels.BaselineNonlinearModel
            clear_ic!(model)
        end

        apply_point_overrides!(model, solver_cfg)

        schedule = build_schedule(solver_cfg)
        optimizer = optimizer_for(solver_name, log_path)
        callback = z_update_callback()

        iterate!(
            model,
            schedule,
            optimizer;
            valid_statuses = [MOI.FEASIBLE_POINT, MOI.UNKNOWN_RESULT_STATUS],
            callback = callback,
            max_attempts_per_step = max_attempts_per_step,
            allow_nonproper_stop = allow_nonproper_stop,
        )

        result = BaselineNonlinearModelData(model; ζ = zeta, γ = gamma, N = length(data.pc))
        save_object(out_path, result)
    end

    levels = to_levels(result)
    axes = ability_axes(data.pc, data.pm)
    sorted = sort_for_plot(axes, levels.c, levels.xc, levels.xm)
    alpha_c = sorted.alpha_c
    alpha_m = sorted.alpha_m
    c_mat, xc_mat, xm_mat = sorted.mats

    if Bool(get(plots_cfg, "enabled", true))
        solver_plot_dir = ensure_dir(joinpath(plots_dir, "solver"))
        prefix = joinpath(solver_plot_dir, label)
        allocation_panel(alpha_c, alpha_m, c_mat, xc_mat, xm_mat; save_prefix=prefix)
        ratio_panel(alpha_c, alpha_m, xc_mat, xm_mat; save_prefix=prefix)
    end

    inputs = Dict{String, Any}(
        "config_path" => config_path,
        "run_started_at" => Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
        "distribution" => distribution,
        "grid_size" => length(data.pc),
        "gamma" => gamma,
        "zeta" => zeta,
        "psd" => psd,
        "enforce_ic" => enforce_ic,
        "solver" => string(solver_name),
        "max_attempts_per_step" => max_attempts_per_step,
        "allow_nonproper_stop" => allow_nonproper_stop,
        "outside_option" => outside_option,
        "promise_level" => promise_level,
        "cell_area" => data.cell_area,
        "pi_sum" => sum(data.Pi),
        "pi_integral" => sum(data.Pi) * data.cell_area,
    )

    if distribution == "empirical"
        inputs["npz_path"] = npz_path
        inputs["npz_sha256"] = sha256_file(npz_path)
        npz_cfg = String(get(input_cfg, "npz_path", ""))
        if !isempty(npz_cfg)
            resolved_npz = resolve_path(npz_cfg)
            if isfile(resolved_npz)
                inputs["npz_sha256"] = sha256_file(resolved_npz)
            end
        end
    end

    write_json(joinpath(run_root, "inputs.json"), inputs)

    exp_val = RHO / (RHO - 2)
    ratio_xc = xc_mat ./ reshape(alpha_c .^ exp_val, :, 1)
    ratio_xm = xm_mat ./ reshape(alpha_m .^ exp_val, 1, :)

    metric_rows = [Dict{String, Any}(
        "kind" => "solver",
        "distribution" => distribution,
        "gamma" => gamma,
        "grid_size" => length(data.pc),
        "solver" => string(solver_name),
        "psd" => psd,
        "enforce_ic" => enforce_ic,
        "outside_option" => outside_option,
        "promise_level" => promise_level,
        "output_solution" => out_path,
        "c_min" => minimum(c_mat),
        "c_max" => maximum(c_mat),
        "xc_min" => minimum(xc_mat),
        "xc_max" => maximum(xc_mat),
        "xm_min" => minimum(xm_mat),
        "xm_max" => maximum(xm_mat),
        "ratio_xc_min" => minimum(ratio_xc),
        "ratio_xc_max" => maximum(ratio_xc),
        "ratio_xm_min" => minimum(ratio_xm),
        "ratio_xm_max" => maximum(ratio_xm),
    )]

    write_csv(
        joinpath(metrics_dir, "summary.csv"),
        metric_rows,
        [
            "kind", "distribution", "gamma", "grid_size", "solver", "psd", "enforce_ic",
            "outside_option", "promise_level", "output_solution",
            "c_min", "c_max", "xc_min", "xc_max", "xm_min", "xm_max",
            "ratio_xc_min", "ratio_xc_max", "ratio_xm_min", "ratio_xm_max",
        ],
    )

    manifest_rows = [Dict{String, Any}(
        "kind" => "solver",
        "distribution" => distribution,
        "gamma" => gamma,
        "grid_size" => length(data.pc),
        "solver" => string(solver_name),
        "psd" => psd,
        "output_solution" => out_path,
        "log_path" => log_path,
    )]

    write_csv(
        joinpath(run_root, "manifest.csv"),
        manifest_rows,
        ["kind", "distribution", "gamma", "grid_size", "solver", "psd", "output_solution", "log_path"],
    )

    description = String(get(exp_cfg, "description", ""))
    write_run_readme(joinpath(run_root, "README.md"), description)

    println("Run complete: $(run_root)")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
