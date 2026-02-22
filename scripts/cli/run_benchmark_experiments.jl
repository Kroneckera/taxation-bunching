#!/usr/bin/env julia
"""
Run benchmark experiments for uniform and empirical grids.

Outputs are written under tutorials/runs/YYYYMMDD/<experiment_id>/.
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
const PROMISE_LEVEL = 0.0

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

function parse_optional_float(value)
    if value === nothing
        return nothing
    elseif value isa AbstractString
        stripped = strip(value)
        if isempty(stripped) || lowercase(stripped) == "none"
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

function orient_for_heatmap(mat::AbstractMatrix)
    return permutedims(mat)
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

function dist_tag(dist::Symbol)
    return dist == :uniform ? "uniform" : "empirical"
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
    )
end

function build_empirical_data(npz_path::AbstractString; use_z::Bool=true)
    data = load_kde_data(npz_path)
    if use_z && data["has_z"]
        z_vals = data["z_vals"]
        z_dist = data["z_dist"]
    else
        z_vals = nothing
        z_dist = nothing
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

function optimizer_for(
        solver::Symbol,
        log_path::AbstractString;
        params::Dict{String, Any}=Dict{String, Any}()
    )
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
        attrs = Dict{String, Any}(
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
        for (key, value) in params
            attrs[key] = value
        end
        return optimizer_with_attributes(
            Gurobi.Optimizer,
            (k => v for (k, v) in attrs)...
        )
    elseif solver == :mosek
        try
            @eval import Mosek
        catch
            error(
                "solver=:mosek selected, but Mosek.jl is not available in this Julia environment.\n" *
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
        error("Unknown solver $(solver). Use :gurobi, :mosek, or :highs.")
    end
end

function gurobi_params_from_config(cfg::Dict{String, Any})
    mapping = Dict(
        "gurobi_numeric_focus" => "NumericFocus",
        "gurobi_scale_flag" => "ScaleFlag",
        "gurobi_feasibility_tol" => "FeasibilityTol",
        "gurobi_optimality_tol" => "OptimalityTol",
        "gurobi_bar_conv_tol" => "BarConvTol",
        "gurobi_bar_iter_limit" => "BarIterLimit",
        "gurobi_bar_homogeneous" => "BarHomogeneous",
        "gurobi_method" => "Method",
        "gurobi_crossover" => "Crossover",
    )
    params = Dict{String, Any}()
    for (cfg_key, grb_key) in mapping
        if haskey(cfg, cfg_key)
            params[grb_key] = cfg[cfg_key]
        end
    end
    return params
end

function load_checkpoint(path::AbstractString)
    payload = load_object(path)
    if payload isa Dict && haskey(payload, "result")
        meta = haskey(payload, "meta") ? payload["meta"] : Dict{String, Any}()
        return payload["result"], meta
    end
    return payload, Dict{String, Any}()
end

function apply_checkpoint!(
        tax_model,
        result;
        epsilon::Union{Nothing, Float64}=nothing,
    )
    set_values!(tax_model.c, result.c, do_clamp=false)
    set_values!(tax_model.xc, result.xc, do_clamp=false)
    set_values!(tax_model.xm, result.xm, do_clamp=false)
    if hasproperty(tax_model, :c₀) && !isnothing(tax_model.c₀) && !isnothing(result.c₀)
        set_values!(tax_model.c₀, [result.c₀], do_clamp=false)
    end
    if !isnothing(epsilon)
        for field in IterativeAlgorithms.get_fields_with_type(tax_model, NonlinearVariables)
            update_approximations!(field, epsilon)
        end
    end
end

function sanitize_token(value::AbstractString)
    return replace(value, r"[^A-Za-z0-9_.-]" => "_")
end

function make_progress_callback(
        log_path::AbstractString;
        checkpoint_dir::Union{Nothing, AbstractString}=nothing,
        checkpoint_label::Union{Nothing, AbstractString}=nothing,
    )
    iter = Ref(0)
    checkpoint_root = nothing
    if !isnothing(checkpoint_dir)
        checkpoint_root = ensure_dir(checkpoint_dir)
        if !isnothing(checkpoint_label) && !isempty(checkpoint_label)
            checkpoint_root = ensure_dir(joinpath(checkpoint_root, checkpoint_label))
        end
    end
    open(log_path, "w") do io
        println(io, "timestamp,iter,epsilon,status,nonproper,ic_added,ic_total")
    end
    function callback(
            tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num
        )
        iter[] += 1
        open(log_path, "a") do io
            line = string(
                Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
                ",",
                iter[],
                ",",
                @sprintf("%.6g", step.ε),
                ",",
                status,
                ",",
                num_nonproper_nodes,
                ",",
                added_IC_num,
                ",",
                total_IC_num,
            )
            println(io, line)
        end
        if !isnothing(checkpoint_root)
            eps_tag = sanitize_token(@sprintf("%.6g", step.ε))
            status_tag = sanitize_token(string(status))
            filename = @sprintf("iter_%04d_eps_%s_status_%s.jld2", iter[], eps_tag, status_tag)
            checkpoint_path = joinpath(checkpoint_root, filename)
            meta = Dict{String, Any}(
                "timestamp" => Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
                "iter" => iter[],
                "epsilon" => step.ε,
                "status" => string(status),
                "nonproper" => num_nonproper_nodes,
                "ic_added" => added_IC_num,
                "ic_total" => total_IC_num,
            )
            try
                result = BaselineNonlinearModelData(tax_model)
                save_object(checkpoint_path, Dict("result" => result, "meta" => meta))
            catch err
                error_path = joinpath(checkpoint_root, replace(filename, ".jld2" => "_error.txt"))
                open(error_path, "w") do io
                    println(io, "checkpoint_error: ", err)
                    println(io, "iter=", iter[], " epsilon=", step.ε, " status=", status)
                    println(io, "nonproper=", num_nonproper_nodes,
                        " ic_added=", added_IC_num, " ic_total=", total_IC_num)
                end
            end
        end
    end
    return callback
end

function chain_callbacks(callbacks...)
    function callback(args...)
        for cb in callbacks
            cb(args...)
        end
    end
    return callback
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

    c_prior_lb = get(cfg, "c_prior_lb", nothing)
    if !isnothing(c_prior_lb)
        c_prior_lb = Float64(c_prior_lb)
        for field_name in (:c, :c₀)
            if field_name in fieldnames(typeof(tax_model))
                field = getfield(tax_model, field_name)
                if field isa NonlinearVariables
                    for node in field.approximations
                        node.lb = c_prior_lb
                        # Keep bounds consistent with the updated lower bound.
                        if node.ub < node.lb
                            node.ub = node.lb
                        end
                        node.points = collect(LinRange(node.lb, node.ub, length(node.points)))
                        node.max_num_points = length(node.points)
                    end
                end
            end
        end
    end
end

function generate_npz!(npz_path::AbstractString, cfg::Dict{String, Any})
    data_file = resolve_path(String(get(cfg, "data_file", "data/acs_individual_5pct_tau030_eta11.dta")))
    cache_dir = resolve_path(String(get(cfg, "cache_dir", "data/cache/price_grid")))
    python_executable = String(get(cfg, "python_executable", "python"))
    bandwidth = Float64(get(cfg, "bandwidth", 0.03))
    lower_q = Float64(get(cfg, "lower_quantile", 0.05))
    upper_q = Float64(get(cfg, "upper_quantile", 1.0))
    grid_size = Int(get(cfg, "grid_size", 100))
    z_grid_size = Int(get(cfg, "z_grid_size", 10000))
    z_bandwidth = Float64(get(cfg, "z_bandwidth", 0.01))
    z_lower_q = Float64(get(cfg, "z_lower_quantile", 0.01))
    z_upper_q = Float64(get(cfg, "z_upper_quantile", 0.99))

    ensure_dir(dirname(npz_path))

    script_path = joinpath(root_dir(), "scripts", "cli", "price_grid_cli.py")
    cmd = Cmd([
        python_executable,
        script_path,
        "--data-file", data_file,
        "--output", npz_path,
        "--grid-size", string(grid_size),
        "--bandwidth", string(bandwidth),
        "--lower-quantile", string(lower_q),
        "--upper-quantile", string(upper_q),
        "--rho", string(RHO),
        "--cache-dir", cache_dir,
        "--with-z",
        "--z-grid-size", string(z_grid_size),
        "--z-bandwidth", string(z_bandwidth),
        "--z-lower-quantile", string(z_lower_q),
        "--z-upper-quantile", string(z_upper_q),
    ])
    run(cmd)
    if !isfile(npz_path)
        error("Failed to generate NPZ: $npz_path")
    end
end

function resolve_empirical_npz(cfg::Dict{String, Any}, N::Int; force::Bool=false)
    if haskey(cfg, "npz_path")
        npz_path = String(cfg["npz_path"])
        if !isempty(npz_path)
            resolved = resolve_path(npz_path)
            isfile(resolved) || error("NPZ file not found: $resolved")
            return (path = resolved, generated = false)
        end
    end

    template = String(get(cfg, "npz_template", "price_grid_with_z_N{N}.npz"))
    filename = replace(template, "{N}" => string(N))
    search_paths = get(cfg, "npz_search_paths", ["data/processed", "data"])
    for path in search_paths
        candidate = resolve_path(joinpath(String(path), filename))
        if isfile(candidate)
            return (path = candidate, generated = false)
        end
    end

    auto_generate = Bool(get(cfg, "auto_generate", false))
    if !auto_generate
        error("NPZ file not found and auto_generate disabled.")
    end

    output_root = length(search_paths) > 0 ? resolve_path(String(search_paths[1])) : resolve_path("data/processed")
    output_path = joinpath(output_root, filename)
    if force || !isfile(output_path)
        generate_npz!(output_path, cfg)
        return (path = output_path, generated = true)
    end

    return (path = output_path, generated = false)
end

function parse_args()
    settings = ArgParseSettings(
        prog = "run_benchmark_experiments.jl",
        description = "Run solver benchmark experiments for uniform and empirical grids.",
        epilog = """
Examples:
  julia --project=. scripts/cli/run_benchmark_experiments.jl
  julia --project=. scripts/cli/run_benchmark_experiments.jl --config configs/experiments/benchmark.toml
  julia --project=. scripts/cli/run_benchmark_experiments.jl --run-suffix _test --force
""",
    )

    @add_arg_table! settings begin
        "--config"
            help = "TOML config file"
            arg_type = String
            default = "configs/experiments/benchmark.toml"
        "--run-suffix"
            help = "Optional suffix appended to experiment id"
            arg_type = String
            dest_name = "run_suffix"
            default = ""
        "--force"
            help = "Recompute outputs even if they already exist"
            action = :store_true
    end

    return ArgParse.parse_args(settings)
end

function main()
    args = parse_args()
    config_path = resolve_path(args["config"])
    cfg = TOML.parsefile(config_path)

    exp_cfg = get(cfg, "experiment", Dict{String, Any}())
    paths_cfg = get(cfg, "paths", Dict{String, Any}())
    uniform_cfg = get(cfg, "uniform", Dict{String, Any}())
    empirical_cfg = get(cfg, "empirical", Dict{String, Any}())
    solver_cfg = get(cfg, "solver", Dict{String, Any}())
    plots_cfg = get(cfg, "plots", Dict{String, Any}())

    run_solver = Bool(get(exp_cfg, "run_solver", true))
    experiment_id = String(get(exp_cfg, "id", "benchmark_suite"))
    experiment_description = String(get(exp_cfg, "description", ""))
    run_suffix = get(args, "run_suffix", "")
    if !isempty(run_suffix)
        experiment_id *= run_suffix
    end

    runs_root = resolve_path(String(get(paths_cfg, "runs_root", "tutorials/runs")))
    date_tag = Dates.format(now(), "yyyymmdd")
    run_root = joinpath(runs_root, date_tag, experiment_id)
    ensure_dir(run_root)

    solutions_dir = ensure_dir(joinpath(run_root, "solutions"))
    plots_dir = ensure_dir(joinpath(run_root, "plots"))
    metrics_dir = ensure_dir(joinpath(run_root, "metrics"))
    logs_dir = ensure_dir(joinpath(run_root, "logs"))

    cp(config_path, joinpath(run_root, "config.toml"); force=true)

    if Bool(get(plots_cfg, "enabled", true))
        apply_plot_style(Int(get(plots_cfg, "dpi", 300)))
    end

    uniform_N = Int(get(uniform_cfg, "grid_size", 50))
    uniform_gammas = [Float64(g) for g in get(uniform_cfg, "gammas", [0.0, 1.0])]
    pc_bounds = Tuple(Float64.(get(uniform_cfg, "pc_bounds", [0.5, 1.0])))
    pm_bounds = Tuple(Float64.(get(uniform_cfg, "pm_bounds", [0.5, 1.0])))

    empirical_N = Int(get(empirical_cfg, "grid_size", 100))
    empirical_gammas = [Float64(g) for g in get(empirical_cfg, "gammas", [0.0, 1.0])]

    npz_info = resolve_empirical_npz(empirical_cfg, empirical_N; force=args["force"])
    npz_path = npz_info.path
    empirical_generated = npz_info.generated

    empirical_use_z = Bool(get(empirical_cfg, "use_z", true))
    empirical_data = build_empirical_data(npz_path; use_z=empirical_use_z)
    if empirical_data.N != empirical_N
        error("Empirical NPZ N=$(empirical_data.N) does not match config grid_size=$(empirical_N).")
    end

    uniform_data = build_uniform_data(uniform_N, pc_bounds, pm_bounds)

    inputs = Dict{String, Any}(
        "config_path" => config_path,
        "run_started_at" => Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
        "uniform" => Dict(
            "grid_size" => uniform_N,
            "pc_bounds" => [pc_bounds[1], pc_bounds[2]],
            "pm_bounds" => [pm_bounds[1], pm_bounds[2]],
            "gammas" => uniform_gammas,
            "pi_sum" => sum(uniform_data.Pi),
            "cell_area" => uniform_data.cell_area,
            "pi_integral" => sum(uniform_data.Pi) * uniform_data.cell_area,
        ),
        "empirical" => Dict(
            "grid_size" => empirical_N,
            "gammas" => empirical_gammas,
            "use_z" => empirical_use_z,
            "python_executable" => String(get(empirical_cfg, "python_executable", "python")),
            "npz_path" => npz_path,
            "npz_sha256" => sha256_file(npz_path),
            "npz_generated" => empirical_generated,
            "data_file" => resolve_path(String(get(empirical_cfg, "data_file", "data/acs_individual_5pct_tau030_eta11.dta"))),
            "pi_sum" => sum(empirical_data.Pi),
            "cell_area" => empirical_data.cell_area,
            "pi_integral" => sum(empirical_data.Pi) * empirical_data.cell_area,
        ),
    )

    if isfile(inputs["empirical"]["data_file"])
        inputs["empirical"]["data_file_sha256"] = sha256_file(inputs["empirical"]["data_file"])
    end

    write_json(joinpath(run_root, "inputs.json"), inputs)

    manifest_rows = Vector{Dict{String, Any}}()
    metric_rows = Vector{Dict{String, Any}}()

    function record_metrics!(row::Dict{String, Any}, xc_mat, xm_mat, alpha_c, alpha_m)
        exp_val = RHO / (RHO - 2)
        ratio_xc = xc_mat ./ reshape(alpha_c .^ exp_val, :, 1)
        ratio_xm = xm_mat ./ reshape(alpha_m .^ exp_val, 1, :)
        row["xc_min"] = minimum(xc_mat)
        row["xc_max"] = maximum(xc_mat)
        row["xm_min"] = minimum(xm_mat)
        row["xm_max"] = maximum(xm_mat)
        row["ratio_xc_min"] = minimum(ratio_xc)
        row["ratio_xc_max"] = maximum(ratio_xc)
        row["ratio_xm_min"] = minimum(ratio_xm)
        row["ratio_xm_max"] = maximum(ratio_xm)
    end

    function run_solver_case(dist::Symbol, gamma::Float64, data, solver_cfg::Dict{String, Any})
        solver_cfg = copy(solver_cfg)
        label = "solver_" * dist_tag(dist) * "_" * gamma_tag(gamma) * "_N" * string(length(data.pc))
        out_dir = ensure_dir(joinpath(solutions_dir, "solver"))
        out_path = joinpath(out_dir, label * ".jld2")

        psd = Bool(get(solver_cfg, "psd", true))
        enforce_ic = Bool(get(solver_cfg, "enforce_ic", false))
        max_attempts_per_step = parse_optional_int(get(solver_cfg, "max_attempts_per_step", nothing))
        allow_nonproper_stop = Bool(get(solver_cfg, "allow_nonproper_stop", false))
        solver_name = Symbol(lowercase(String(get(solver_cfg, "solver", "gurobi"))))
        solver_name in (:gurobi, :mosek, :highs) || error("Unsupported solver=$(solver_name). Use gurobi|mosek|highs.")
        if solver_name == :highs && psd
            error("solver=highs does not support psd=true in this CLI. Use solver=gurobi|mosek or set psd=false.")
        end
        outside_option = parse_optional_float(get(solver_cfg, "outside_option", nothing))
        promise_level = parse_optional_float(get(solver_cfg, "promise_level", PROMISE_LEVEL))
        log_path = joinpath(logs_dir, label * "_" * string(solver_name) * ".log")

        reuse_solution = Bool(get(solver_cfg, "reuse_solution", true))
        result = nothing
        if reuse_solution && !args["force"] && isfile(out_path)
            result = load_object(out_path)
        else
            x_prior_ub = Float64(get(solver_cfg, "x_prior_ub", 100.0))
            x_lower_bound = Float64(get(solver_cfg, "x_lower_bound", 1e-7))
            c_prior_ub = Float64(get(solver_cfg, "c_prior_ub", 1000.0))
            c_lower = parse_optional_float(get(solver_cfg, "c_lower", nothing))

            model = get_baseline_nonlinear_model(
                2 / 2.8,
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

            resume_path = String(get(solver_cfg, "resume_from_checkpoint", ""))
            resume_eps = nothing
            if !isempty(resume_path)
                resolved_resume = resolve_path(resume_path)
                isfile(resolved_resume) || error("Checkpoint not found: $resolved_resume")
                checkpoint_result, checkpoint_meta = load_checkpoint(resolved_resume)
                if haskey(checkpoint_meta, "epsilon")
                    resume_eps = Float64(checkpoint_meta["epsilon"])
                end
                if Bool(get(solver_cfg, "resume_schedule_from_checkpoint", false)) && !isnothing(resume_eps)
                    solver_cfg["schedule_init_error"] = resume_eps
                end
                if isnothing(resume_eps)
                    resume_eps = Float64(get(solver_cfg, "schedule_init_error", 0.8))
                end
                apply_checkpoint!(model, checkpoint_result; epsilon=resume_eps)
            end

            schedule = build_schedule(solver_cfg)
            solver_params = solver_name == :gurobi ? gurobi_params_from_config(solver_cfg) : Dict{String, Any}()
            optimizer = optimizer_for(solver_name, log_path; params=solver_params)

            schedule_log_path = joinpath(logs_dir, label * "_schedule.log")
            checkpoint_dir = nothing
            if Bool(get(solver_cfg, "checkpoint_each_iter", false))
                checkpoint_cfg = String(get(
                    solver_cfg,
                    "checkpoint_dir",
                    joinpath("solutions", "solver", "checkpoints"),
                ))
                checkpoint_dir = isabspath(checkpoint_cfg) ? checkpoint_cfg : joinpath(run_root, checkpoint_cfg)
            end
            progress_callback = make_progress_callback(
                schedule_log_path;
                checkpoint_dir=checkpoint_dir,
                checkpoint_label=label,
            )
            callback = chain_callbacks(z_update_callback(), progress_callback)

            iterate!(
                model,
                schedule,
                optimizer;
                valid_statuses = [MOI.FEASIBLE_POINT, MOI.UNKNOWN_RESULT_STATUS],
                callback = callback,
                max_attempts_per_step = max_attempts_per_step,
                allow_nonproper_stop = allow_nonproper_stop,
            )

            result = BaselineNonlinearModelData(model; ζ = 2 / 2.8, γ = gamma, N = length(data.pc))
            save_object(out_path, result)
        end

        levels = to_levels(result)
        axes = ability_axes(data.pc, data.pm)
        sorted = sort_for_plot(axes, levels.c, levels.xc, levels.xm)
        alpha_c = sorted.alpha_c
        alpha_m = sorted.alpha_m
        c_mat, xc_mat, xm_mat = sorted.mats

        if Bool(get(plots_cfg, "enabled", true))
            plot_dir = ensure_dir(joinpath(plots_dir, "solver"))
            prefix = joinpath(plot_dir, label)
            allocation_panel(alpha_c, alpha_m, c_mat, xc_mat, xm_mat; save_prefix=prefix)
            ratio_panel(alpha_c, alpha_m, xc_mat, xm_mat; save_prefix=prefix)
        end

        metrics = Dict{String, Any}(
            "kind" => "solver",
            "dist" => dist_tag(dist),
            "gamma" => gamma,
            "grid_size" => length(data.pc),
            "solver" => string(solver_name),
            "psd" => psd,
            "max_attempts_per_step" => max_attempts_per_step,
            "allow_nonproper_stop" => allow_nonproper_stop,
            "outside_option" => outside_option,
            "promise_level" => promise_level,
            "output_solution" => out_path,
        )
        metrics["c_min"] = minimum(c_mat)
        metrics["c_max"] = maximum(c_mat)
        record_metrics!(metrics, xc_mat, xm_mat, alpha_c, alpha_m)
        push!(metric_rows, metrics)

        manifest = Dict{String, Any}(
            "kind" => "solver",
            "dist" => dist_tag(dist),
            "gamma" => gamma,
            "grid_size" => length(data.pc),
            "solver" => string(solver_name),
            "psd" => psd,
            "max_attempts_per_step" => max_attempts_per_step,
            "allow_nonproper_stop" => allow_nonproper_stop,
            "output_solution" => out_path,
            "log_path" => log_path,
        )
        push!(manifest_rows, manifest)

        return out_path
    end

    if run_solver
        for gamma in uniform_gammas
            run_solver_case(:uniform, gamma, uniform_data, solver_cfg)
        end
        for gamma in empirical_gammas
            run_solver_case(:empirical, gamma, empirical_data, solver_cfg)
        end
    end

    manifest_path = joinpath(run_root, "manifest.csv")
    manifest_columns = [
        "kind",
        "dist",
        "gamma",
        "grid_size",
        "solver",
        "psd",
        "outside_option",
        "promise_level",
        "output_solution",
        "log_path",
    ]
    write_csv(manifest_path, manifest_rows, manifest_columns)

    metrics_path = joinpath(metrics_dir, "summary.csv")
    metric_columns = [
        "kind",
        "dist",
        "gamma",
        "grid_size",
        "solver",
        "psd",
        "output_solution",
        "c_min",
        "c_max",
        "xc_min",
        "xc_max",
        "xm_min",
        "xm_max",
        "ratio_xc_min",
        "ratio_xc_max",
        "ratio_xm_min",
        "ratio_xm_max",
    ]
    write_csv(metrics_path, metric_rows, metric_columns)

    readme_path = joinpath(run_root, "README.md")
    open(readme_path, "w") do io
        write(io, "# Benchmark Experiments\n\n")
        write(io, "This run was generated by `scripts/cli/run_benchmark_experiments.jl`.\n\n")
        write(io, "- Config: `$(joinpath(run_root, "config.toml"))`\n")
        if !isempty(strip(experiment_description))
            write(io, "- Purpose: $(experiment_description)\n")
        end
        write(io, "- Inputs: `inputs.json`\n")
        write(io, "- Outputs:\n")
        write(io, "  - `solutions/` — solver outputs (.jld2)\n")
        write(io, "  - `solutions/solver/checkpoints/` — per-iteration checkpoints (if enabled)\n")
        write(io, "  - `plots/` — diagnostic figures\n")
        write(io, "  - `metrics/summary.csv` — ranges and ratio checks\n")
        write(io, "  - `manifest.csv` — run inventory\n")
        write(io, "  - `logs/*_schedule.log` — plain-text schedule progress\n")
    end

    println("Run complete: $(run_root)")
    return 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main())
end
