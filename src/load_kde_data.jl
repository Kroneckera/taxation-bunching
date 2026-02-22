"""
Convenience functions for loading data prepared by prepare_kde_data.py

This module provides simple utilities to load NPZ files created by the Python
data preparation script into Julia dictionaries.

Example usage:
    include("src/load_kde_data.jl")
    data = load_kde_data("examples/data_kde.npz")
    Pi = data["Pi"]
    pc = data["pc"]
    pm = data["pm"]
"""

using NPZ
using JLD2
using LinearAlgebra
using Statistics  # For cor function


"""
    load_kde_data(filename::String) -> Dict{String, Any}

Load data prepared by prepare_kde_data.py from NPZ format.

# Arguments
- `filename::String`: Path to .npz file created by prepare_kde_data.py

# Returns
- `Dict{String, Any}`: Dictionary containing:
  - `"Pi"`: (N, N) probability density matrix (Float64)
  - `"pc"`: (N,) cognitive price grid (Float64)
  - `"pm"`: (N,) manual price grid (Float64)
  - `"N"`: Grid size (Int)
  - `"rho"`: CES transformation parameter (Float64)
  - `"covariance"`: (2, 2) KDE covariance matrix (Float64)
  - `"quantile_lower"`: Lower quantile used for clamping (Float64)
  - `"quantile_upper"`: Upper quantile used for clamping (Float64)
  - `"n_samples"`: Number of data points (Int)

# Example
```julia
data = load_kde_data("examples/data_kde.npz")

# Extract components
Pi = data["Pi"]
pc = data["pc"]
pm = data["pm"]
N = data["N"]

# Verify
@assert size(Pi) == (N, N)
@assert abs(sum(Pi) - 1.0) < 1e-6  "Probabilities should sum to 1"

# Use in model
tax_model = get_baseline_nonlinear_model(
    ζ, γ, pc, pm, Pi;
    # ... other parameters
)
```

# Notes
- Requires NPZ.jl: `using Pkg; Pkg.add("NPZ")`
- NPZ format is numpy's compressed array format
- Data is already normalized (Σ Pi = 1) by the Python script
- Grid points are linearly spaced from min to max of transformed data
"""
function load_kde_data(filename::String)
    if !isfile(filename)
        error("File not found: $filename")
    end

    # Load NPZ file
    data_raw = npzread(filename)

    # Convert to more Julia-friendly dictionary
    data = Dict{String, Any}(
        "Pi" => data_raw["Pi"],
        "pc" => data_raw["pc"],
        "pm" => data_raw["pm"],
        "N" => Int(data_raw["N"]),
        "rho" => Float64(data_raw["rho"]),
        # Older NPZ files may omit covariance; keep it optional.
        "covariance" => haskey(data_raw, "covariance") ? data_raw["covariance"] : nothing,
        "quantile_lower" => Float64(data_raw["quantile_lower"]),
        "quantile_upper" => Float64(data_raw["quantile_upper"]),
        "n_samples" => Int(data_raw["n_samples"])
    )

    # Load z distribution if available (for firm productivity heterogeneity)
    if haskey(data_raw, "z_vals") && haskey(data_raw, "z_dist")
        z_vals = data_raw["z_vals"]
        z_dist = data_raw["z_dist"]
        M = Int(data_raw["M"])

        # Normalize z_dist to be a proper discrete probability distribution
        z_dist_normalized = z_dist ./ sum(z_dist)

        data["z_vals"] = z_vals
        data["z_dist"] = z_dist_normalized
        data["M"] = M
        data["has_z"] = true

        # Note: z matrix will be computed dynamically by z_update_callback()
        # during optimization based on output y (positive assortative matching)
    else
        data["has_z"] = false
    end

    # Validation
    N = data["N"]
    Pi = data["Pi"]

    if size(Pi) != (N, N)
        error("Inconsistent data: Pi has size $(size(Pi)), expected ($N, $N)")
    end

    prob_sum = sum(Pi)
    if abs(prob_sum - 1.0) > 1e-4
        @warn "Probabilities sum to $prob_sum, expected 1.0 (difference: $(abs(prob_sum - 1.0)))"
    end

    if any(Pi .< 0)
        error("Invalid data: negative probabilities found")
    end

    if any(isnan.(Pi)) || any(isinf.(Pi))
        error("Invalid data: NaN or Inf values found in Pi")
    end

    println("Loaded KDE data: $(N)×$(N) grid with $(data["n_samples"]) samples")
    println("  Cognitive price range: [$(minimum(data["pc"])), $(maximum(data["pc"]))]")
    println("  Manual price range: [$(minimum(data["pm"])), $(maximum(data["pm"]))]")
    println("  CES parameter ρ: $(data["rho"])")
    if !isnothing(data["covariance"])
        println("  Covariance available")
    else
        println("  Covariance missing (legacy NPZ); proceeding without it")
    end
    println("  Probability sum: $(prob_sum)")

    if data["has_z"]
        println("  Z distribution loaded: M=$(data["M"]) grid points")
        println("  Z range: [$(minimum(data["z_vals"])), $(maximum(data["z_vals"]))]")
        println("  Z mean: $(sum(data["z_vals"] .* data["z_dist"]))")
        println("  Note: Z matrix will be assigned dynamically by z_update_callback()")
    else
        println("  No Z distribution (firms have uniform productivity)")
    end

    return data
end


"""
    verify_kde_data(data::Dict{String, Any}) -> Bool

Verify that loaded KDE data is valid and consistent.

# Arguments
- `data::Dict`: Dictionary returned by load_kde_data()

# Returns
- `Bool`: true if all checks pass, throws error otherwise

# Checks performed
1. Probabilities sum to 1 (within tolerance)
2. All probabilities non-negative
3. No NaN or Inf values
4. Grid sizes consistent
5. Covariance matrix positive definite

# Example
```julia
data = load_kde_data("data.npz")
verify_kde_data(data)  # Throws error if invalid
```
"""
function verify_kde_data(data::Dict{String, Any})
    N = data["N"]
    Pi = data["Pi"]
    pc = data["pc"]
    pm = data["pm"]
    Σ = data["covariance"]

    # Check 1: Grid size consistency
    @assert size(Pi) == (N, N) "Pi size mismatch"
    @assert length(pc) == N "pc length mismatch"
    @assert length(pm) == N "pm length mismatch"

    # Check 2: Probability sum
    prob_sum = sum(Pi)
    @assert abs(prob_sum - 1.0) < 1e-4 "Probabilities sum to $prob_sum, not 1.0"

    # Check 3: Non-negativity
    @assert all(Pi .>= 0) "Negative probabilities found"

    # Check 4: No NaN/Inf
    @assert !any(isnan.(Pi)) "NaN values in Pi"
    @assert !any(isinf.(Pi)) "Inf values in Pi"

    # Check 5: Covariance matrix (if available)
    if !isnothing(Σ)
        @assert size(Σ) == (2, 2) "Covariance must be 2×2"
        @assert Σ ≈ Σ' "Covariance must be symmetric"

        # Check positive definiteness via eigenvalues
        eigvals = eigvals(Σ)
        @assert all(eigvals .> 0) "Covariance must be positive definite"
    else
        @warn "KDE covariance matrix missing; skipping covariance validation"
    end

    println("✓ All validation checks passed")
    return true
end


"""
    compare_kde_methods(
        file_nfft::String,
        file_kde::String;
        show_plot::Bool=false
    ) -> Dict{String, Float64}

Compare output from NFFT method (utilities.jl) and KDE method (prepare_kde_data.py).

# Arguments
- `file_nfft::String`: Path to JLD2 file from utilities.jl
- `file_kde::String`: Path to NPZ file from prepare_kde_data.py
- `show_plot::Bool`: Whether to display comparison plots (requires Plots.jl)

# Returns
- `Dict{String, Float64}`: Dictionary with comparison metrics
  - `"l1_difference"`: L1 norm of difference
  - `"l2_difference"`: L2 norm of difference
  - `"max_difference"`: Maximum absolute difference
  - `"correlation"`: Correlation coefficient

# Example
```julia
metrics = compare_kde_methods(
    "data_nfft.jld2",
    "data_kde.npz",
    show_plot=true
)
println("L1 difference: ", metrics["l1_difference"])
```
"""
function compare_kde_methods(
    file_nfft::String,
    file_kde::String;
    show_plot::Bool=false
)
    # Load NFFT version (JLD2 format)
    data_nfft = load(file_nfft)

    # Load KDE version (NPZ format)
    data_kde = load_kde_data(file_kde)

    Pi_nfft = data_nfft["Pi"]
    Pi_kde = data_kde["Pi"]

    # Ensure same size
    if size(Pi_nfft) != size(Pi_kde)
        @warn "Different grid sizes: NFFT=$(size(Pi_nfft)), KDE=$(size(Pi_kde))"
        # Interpolate to common grid if needed
        # (not implemented - would require Interpolations.jl)
    end

    # Compute metrics
    diff = Pi_nfft .- Pi_kde
    metrics = Dict{String, Float64}(
        "l1_difference" => sum(abs.(diff)),
        "l2_difference" => sqrt(sum(diff.^2)),
        "max_difference" => maximum(abs.(diff)),
        "correlation" => cor(vec(Pi_nfft), vec(Pi_kde))
    )

    println("Comparison Metrics:")
    println("  L1 difference: $(metrics["l1_difference"])")
    println("  L2 difference: $(metrics["l2_difference"])")
    println("  Max difference: $(metrics["max_difference"])")
    println("  Correlation: $(metrics["correlation"])")

    # Optional plotting (requires Plots.jl loaded at top level)
    if show_plot
        p1 = heatmap(Pi_nfft, title="NFFT Method", c=:viridis)
        p2 = heatmap(Pi_kde, title="KDE Method", c=:viridis)
        p3 = heatmap(diff, title="Difference (NFFT - KDE)", c=:RdBu)
        plot(p1, p2, p3, layout=(1,3), size=(1500, 400))
    end

    return metrics
end


# Export functions
export load_kde_data, verify_kde_data, compare_kde_methods
