#!/usr/bin/env julia
"""
Compute promised utility (LHS of promise-keeping) for solver outputs and write a summary CSV.

Usage:
  julia --project=. scripts/cli/compute_welfare.jl \
    --runs-root tutorials/runs \
    --output tutorials/runs/20260204/welfare_empirical_ic/summary.csv \
    --empirical-only --psd-only

Options:
  --runs-root PATH        Root containing YYYYMMDD run folders (default: tutorials/runs)
  --run-dir PATHS         Specific run directories (comma-separated)
  --output PATH           Output CSV path (required)
  --empirical-only        Only include solver files with 'empirical' in name
  --psd-only              Only include runs with solver.psd = true in config.toml
  --pattern STR           Only include run dirs whose path contains STR
"""

using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
Pkg.instantiate()

using ArgParse
using Dates
using JLD2
using Printf
using TOML

function parse_args()
    settings = ArgParseSettings()
    @add_arg_table! settings begin
        "--runs-root"
            help = "Root directory for runs"
            arg_type = String
            default = "tutorials/runs"
        "--run-dir"
            help = "Specific run directories (comma-separated)"
            arg_type = String
            default = ""
        "--output"
            help = "Output CSV path"
            arg_type = String
            required = true
        "--empirical-only"
            help = "Only include solver files with 'empirical' in name"
            action = :store_true
        "--psd-only"
            help = "Only include runs with solver.psd = true"
            action = :store_true
        "--pattern"
            help = "Substring filter for run dirs"
            arg_type = String
            default = ""
    end
    return ArgParse.parse_args(settings)
end

function resolve_path(path::AbstractString)
    return isabspath(path) ? path : abspath(joinpath(pwd(), path))
end

function list_run_dirs(runs_root::String)
    dirs = String[]
    if !isdir(runs_root)
        return dirs
    end
    for date_dir in sort(readdir(runs_root))
        date_path = joinpath(runs_root, date_dir)
        if !isdir(date_path)
            continue
        end
        for run_name in sort(readdir(date_path))
            run_path = joinpath(date_path, run_name)
            if isdir(run_path) && isfile(joinpath(run_path, "config.toml"))
                push!(dirs, run_path)
            end
        end
    end
    return dirs
end

function load_solver_object(path::String)
    data = load(path)
    if haskey(data, "single_stored_object")
        return data["single_stored_object"]
    elseif haskey(data, "solver_results")
        return data["solver_results"]
    else
        error("Unsupported solver file: $path")
    end
end

function promised_utility_from_model(obj)
    pi = obj.pi
    weights = obj.weights === nothing ? ones(size(pi)) : obj.weights
    pc = obj.p[1, :, :]
    pm = obj.p[2, :, :]
    u = obj.c .- pc .* obj.xc .- pm .* obj.xm
    weighted_pi = pi .* weights
    mass = sum(weighted_pi)
    if mass <= 0
        error("Non-positive mass for pi * weights (mass = $mass)")
    end
    pi_norm = weighted_pi ./ mass
    promised_u = sum(u .* pi_norm)
    return promised_u, mass
end

function main()
    args = parse_args()
    function get_arg(args::Dict{String, Any}, key::String, default=nothing)
        return haskey(args, key) ? args[key] : get(args, replace(key, "_" => "-"), default)
    end

    runs_root = resolve_path(String(get_arg(args, "runs_root")))
    output_path = resolve_path(String(get_arg(args, "output")))
    empirical_only = Bool(get_arg(args, "empirical_only", false))
    psd_only = Bool(get_arg(args, "psd_only", false))
    pattern = String(get_arg(args, "pattern", ""))

    run_dirs = String[]
    run_dir_arg = String(get_arg(args, "run_dir", ""))
    if !isempty(run_dir_arg)
        for rd in split(run_dir_arg, ",")
            path = strip(rd)
            isempty(path) && continue
            push!(run_dirs, resolve_path(path))
        end
    else
        run_dirs = list_run_dirs(runs_root)
    end

    rows = Vector{Dict{String, Any}}()
    for run_dir in run_dirs
        if !isempty(pattern) && !occursin(pattern, run_dir)
            continue
        end
        config_path = joinpath(run_dir, "config.toml")
        if !isfile(config_path)
            continue
        end
        cfg = TOML.parsefile(config_path)
        solver_cfg = get(cfg, "solver", Dict{String, Any}())
        psd = Bool(get(solver_cfg, "psd", false))
        if psd_only && !psd
            continue
        end
        enforce_ic = Bool(get(solver_cfg, "enforce_ic", false))

        solver_dir = joinpath(run_dir, "solutions", "solver")
        if !isdir(solver_dir)
            continue
        end
        for file in sort(readdir(solver_dir))
            if !endswith(file, ".jld2")
                continue
            end
            if empirical_only && !occursin("empirical", file)
                continue
            end
            path = joinpath(solver_dir, file)
            obj = load_solver_object(path)
            promised_u, mass = promised_utility_from_model(obj)

            gamma_val = hasproperty(obj, :γ) ? obj.γ : get(obj, "gamma", nothing)
            zeta_val = hasproperty(obj, :ζ) ? obj.ζ : get(obj, "zeta", nothing)
            N_val = hasproperty(obj, :N) ? obj.N : get(obj, "N", nothing)

            push!(rows, Dict(
                "run_dir" => run_dir,
                "solution" => file,
                "psd" => psd,
                "enforce_ic" => enforce_ic,
                "gamma" => gamma_val,
                "zeta" => zeta_val,
                "N" => N_val,
                "promised_u" => promised_u,
                "mass_raw" => mass,
            ))
        end
    end

    mkpath(dirname(output_path))
    columns = [
        "run_dir", "solution", "psd", "enforce_ic", "gamma", "zeta", "N",
        "promised_u", "mass_raw",
    ]
    open(output_path, "w") do io
        write(io, join(columns, ",") * "\n")
        for row in rows
            fields = String[]
            for col in columns
                value = haskey(row, col) ? row[col] : ""
                if value === nothing
                    push!(fields, "")
                elseif value isa Float64 || value isa Float32
                    push!(fields, @sprintf("%.8g", value))
                else
                    push!(fields, string(value))
                end
            end
            write(io, join(fields, ",") * "\n")
        end
    end

    println("Wrote welfare summary: $output_path")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
