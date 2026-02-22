# src/BunchingDetection.jl
#
# Unified bunching detection module implementing three complementary methods
# from docs/multidimensional_skill_problem.md (Section 7).
#
# Methods:
#   1. Jacobian determinant - Primary geometric test for allocation map injectivity
#   2. Euler-Lagrange residual - FOC consistency check (divergence form)
#   3. Neighbor-based bunching scale - Local duplication metric
#
# All methods operate on transformed variables stored by the solver:
#   - x̃_s = x_s^ρ (transformed effort)
#   - c̃ = u(c) (transformed consumption)
#   - p_s = κ α_s^{-ρ} (price coordinates)

module BunchingDetection

export jacobian_determinant
export euler_lagrange_residual
export euler_lagrange_residual_with_lambda
export bunching_scale, bunching_scale_log
export bunching_mass, bunching_mask

using ..Utilities: diff_operator
using Statistics: median, quantile

# =============================================================================
# Method 1: Jacobian Determinant (docs lines 144-161)
# =============================================================================

"""
    jacobian_determinant(x̃c, x̃m, pc, pm) → Matrix{Float64}

Compute log₁₀|det J_{x̃}| for the transformed allocation map.

This is the primary geometric test for bunching detection. The Jacobian of the
allocation map measures local injectivity: when det J = 0, distinct types are
mapped to the same allocation (bunching).

# Arguments
- `x̃c::AbstractMatrix{<:Real}`: Transformed cognitive effort x̃_c = x_c^ρ
- `x̃m::AbstractMatrix{<:Real}`: Transformed manual effort x̃_m = x_m^ρ
- `pc::AbstractVector{<:Real}`: Cognitive price grid (uniform spacing assumed)
- `pm::AbstractVector{<:Real}`: Manual price grid (uniform spacing assumed)

# Returns
Matrix of log₁₀(|det J| + 10⁻¹²). Values < -6 indicate bunching.

# Mathematical Background
For the transformed allocation map x̃(p) = (x̃_c(p), x̃_m(p)), form the Jacobian:

    J_{x̃}(p) = [∂x̃_c/∂p_c   ∂x̃_c/∂p_m]
               [∂x̃_m/∂p_c   ∂x̃_m/∂p_m]

Local injectivity requires det J_{x̃}(p) ≠ 0. Taking logs highlights orders of magnitude:

    b(p) = log₁₀(|det J_{x̃}(p)| + 10⁻¹²)

Threshold: b(p) < -6 flags cells where the map is locally singular.

# Computation Details
- Uses centered differences for interior points
- Uses forward/backward differences at boundaries (via diff_operator)
- Grid steps: Δc = pc[2]-pc[1], Δm = pm[2]-pm[1]

# Example
```julia
log_det = jacobian_determinant(result.xc, result.xm, data.pc, data.pm)
bunching_regions = log_det .< -6.0
```
"""
function jacobian_determinant(x̃c::AbstractMatrix{<:Real}, x̃m::AbstractMatrix{<:Real},
                              pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real})
    @assert size(x̃c) == size(x̃m) "Effort arrays must have same size"
    @assert length(pc) == size(x̃c, 1) "pc length must match first dimension of x̃c"
    @assert length(pm) == size(x̃c, 2) "pm length must match second dimension of x̃c"

    # Grid steps (assuming uniform spacing)
    Δc = pc[2] - pc[1]
    Δm = pm[2] - pm[1]

    # First derivatives via diff_operator (central differences interior, forward/backward at edges)
    # dim=1: differentiate along rows (p_c direction)
    # dim=2: differentiate along columns (p_m direction)
    ∂x̃c_∂pc = diff_operator(x̃c, 1) / Δc
    ∂x̃c_∂pm = diff_operator(x̃c, 2) / Δm
    ∂x̃m_∂pc = diff_operator(x̃m, 1) / Δc
    ∂x̃m_∂pm = diff_operator(x̃m, 2) / Δm

    # Jacobian determinant: det J = (∂x̃_c/∂p_c)(∂x̃_m/∂p_m) - (∂x̃_c/∂p_m)(∂x̃_m/∂p_c)
    det_J = ∂x̃c_∂pc .* ∂x̃m_∂pm .- ∂x̃c_∂pm .* ∂x̃m_∂pc

    return log10.(abs.(det_J) .+ 1e-12)
end


# =============================================================================
# Method 2: Euler-Lagrange Residual (docs lines 163-213)
# =============================================================================

"""
    euler_lagrange_residual(c̃, x̃c, x̃m, pc, pm, Π, z, ρ_effort; γ=0.0, kwargs...) → Matrix{Float64}

Compute the Euler-Lagrange residual for the optimal allocation.

In non-bunching regions, allocations satisfy the Euler-Lagrange equation derived
from the planner's first-order conditions. Large residuals indicate bunching
(where convexity constraints bind) or numerical slack.

# Arguments
- `c̃::AbstractMatrix{<:Real}`: Transformed consumption c̃ = u(c)
- `x̃c::AbstractMatrix{<:Real}`: Transformed cognitive effort x̃_c = x_c^ρ
- `x̃m::AbstractMatrix{<:Real}`: Transformed manual effort x̃_m = x_m^ρ
- `pc::AbstractVector{<:Real}`: Cognitive price grid
- `pm::AbstractVector{<:Real}`: Manual price grid
- `Π::AbstractMatrix{<:Real}`: Type weights. Can be probabilities (sum to 1), a
  density-like object, or any positive rescaling thereof; the implementation
  internally normalizes to a density on the `(p_c, p_m)` grid.
- `z::AbstractMatrix{<:Real}`: Productivity values at each grid point
- `ρ_effort::Real`: Effort curvature parameter (typically 2.8)
- `γ::Real=0.0`: Consumption utility curvature (0 = linear, 1 = log)

# Returns
Matrix of log(|R| + 10⁻¹²) (natural log). Boundary points are set to NaN.

# Interpretation
**Bunching = EL violation.** When types bunch, the FOC cannot hold because distinct
types are mapped to the same allocation. High EL residuals indicate bunching regions.

Thresholds (natural log scale):
- log(|R|) < -14 (|R| < 10⁻⁶): FOC satisfied, no bunching
- log(|R|) > -9 (|R| > 10⁻⁴): Significant FOC violation, likely bunching
- log(|R|) > -5 (|R| > 10⁻²): Large violation, definite bunching

# Note on PSD Constraints
When the model uses PSD constraints to enforce IC via convexity, those constraints
may bind at many grid points. This causes elevated EL residuals even outside bunching
regions. The Jacobian determinant remains the primary geometric test for bunching.

# Mathematical Background
The Euler-Lagrange equation in divergence form (docs line 191-193):

    ρ (𝒞'(c̃) - λ) + ∂_{p_c}(ρ[p_c 𝒞'(c̃) + z 𝒳'(x̃_c)]) + ∂_{p_m}(ρ[p_m 𝒞'(c̃) + z 𝒳'(x̃_m)]) = 0

Where:
- ρ(p) is the density on the p-grid (internally derived from Π)
- 𝒞(c̃) = u⁻¹(c̃) is the inverse utility (cost of consumption)
- 𝒳(x̃) = -½ x̃^{2/ρ} is the labor disutility cost function
- 𝒞'(c̃) = 1/u'(c): For γ=0 (linear utility), 𝒞' ≡ 1
- 𝒳'(x̃) = -ζ/2 · x̃^{ζ-1} where ζ = 2/ρ_effort
- λ is the promise-keeping multiplier (constant). If not provided, it can be
  estimated from interior non-bunching grid points.

The residual R = ρ(𝒞'(c̃) - λ) + ∇·F where F = (F_c, F_m) are the fluxes:
- F_c = ρ[p_c 𝒞'(c̃) + z 𝒳'(x̃_c)]
- F_m = ρ[p_m 𝒞'(c̃) + z 𝒳'(x̃_m)]

Divergence uses diff_operator (central differences interior, forward/backward at edges)
for consistency with Jacobian computation.

# Example
```julia
el_residual = euler_lagrange_residual(result.c, result.xc, result.xm,
                                       data.pc, data.pm, data.Pi, data.z, 2.8)
el_violations = el_residual .> -4.0  # Moderate or worse
```
"""
function _pi_to_density(Π::AbstractMatrix{<:Real}, pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real})
    Δc = pc[2] - pc[1]
    Δm = pm[2] - pm[1]
    cell_area = Δc * Δm
    cell_area > 0 || error("Non-positive p-grid cell area in EL residual.")
    total_mass = sum(Π) * cell_area
    total_mass > 0 || error("Non-positive total mass for Π in EL residual.")
    return (π = Π ./ total_mass, cell_area = cell_area)
end

function _weighted_median(values::AbstractVector{<:Real}, weights::AbstractVector{<:Real})
    length(values) == length(weights) || error("Weighted median inputs must have the same length.")
    idx = sortperm(values)
    total = 0.0
    for i in idx
        w = Float64(weights[i])
        if isfinite(w) && w > 0
            total += w
        end
    end
    if !(total > 0)
        return Float64(median(Float64.(values)))
    end
    half = total / 2
    csum = 0.0
    for i in idx
        w = Float64(weights[i])
        if isfinite(w) && w > 0
            csum += w
            if csum >= half
                return Float64(values[i])
            end
        end
    end
    return Float64(values[idx[end]])
end

function euler_lagrange_residual_with_lambda(c̃::AbstractMatrix{<:Real}, x̃c::AbstractMatrix{<:Real},
                                            x̃m::AbstractMatrix{<:Real},
                                            pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
                                            Π::AbstractMatrix{<:Real}, z::AbstractMatrix{<:Real},
                                            ρ_effort::Real;
                                            γ::Real=0.0,
                                            λ::Union{Nothing, Real}=nothing,
                                            estimate_λ::Bool=true,
                                            det_threshold::Real=-6.0,
                                            density_q::Real=0.2,
                                            Ubar::Union{Nothing, Real, AbstractMatrix{<:Real}}=nothing,
                                            Ubar_tol::Real=1e-8)
    N = size(Π, 1)
    @assert size(c̃) == (N, N) "c̃ must be N×N"
    @assert size(x̃c) == (N, N) "x̃c must be N×N"
    @assert size(x̃m) == (N, N) "x̃m must be N×N"
    @assert size(z) == (N, N) "z must be N×N"
    @assert length(pc) == N "pc length must equal N"
    @assert length(pm) == N "pm length must equal N"

    # Grid steps (assuming uniform spacing)
    Δc = pc[2] - pc[1]
    Δm = pm[2] - pm[1]

    pi_info = _pi_to_density(Π, pc, pm)
    π = pi_info.π

    # Effort curvature: ζ = 2/ρ (docs line 25)
    ζ = 2.0 / ρ_effort

    # =========================================================================
    # Compute 𝒞'(c̃) = 1/u'(c) where c = u⁻¹(c̃)
    # =========================================================================
    # For γ=0: u(c)=c, so 𝒞'≡1
    # For γ=1: u(c)=log(c), so c=exp(c̃), u'(c)=1/c, 𝒞'(c̃)=c=exp(c̃)
    # For CRRA: u(c)=(c^(1-γ)-1)/(1-γ), 𝒞'(c̃)=((1-γ)c̃+1)^(γ/(1-γ))
    if γ < 1e-6  # Linear utility u(c) = c
        𝒞′ = ones(N, N)
    elseif abs(γ - 1.0) < 1e-6  # Log utility u(c) = log(c)
        𝒞′ = exp.(c̃)
    else  # CRRA utility
        𝒞′ = ((1 - γ) .* c̃ .+ 1) .^ (γ / (1 - γ))
    end

    # =========================================================================
    # Compute 𝒳'(x̃) = -1/ρ · x̃^{2/ρ - 1} = -ζ/2 · x̃^{ζ-1} (docs line 24)
    # =========================================================================
    # Note: 𝒳(x̃) = -½ x̃^{2/ρ} so 𝒳'(x̃) = -½ · (2/ρ) · x̃^{2/ρ-1} = -ζ/2 · x̃^{ζ-1}
    # Add small epsilon to avoid division by zero when x̃ is small
    𝒳′_c = -ζ / 2.0 .* (x̃c .+ 1e-12) .^ (ζ - 1)
    𝒳′_m = -ζ / 2.0 .* (x̃m .+ 1e-12) .^ (ζ - 1)

    # =========================================================================
    # Expand price grids to 2D
    # =========================================================================
    pc_grid = repeat(pc, 1, N)      # N×N matrix with pc repeated across columns
    pm_grid = repeat(pm', N, 1)     # N×N matrix with pm repeated across rows

    # =========================================================================
    # Compute fluxes (docs lines 209)
    # F_c = ρ[p_c 𝒞'(c̃) + z 𝒳'(x̃_c)]
    # F_m = ρ[p_m 𝒞'(c̃) + z 𝒳'(x̃_m)]
    # =========================================================================
    F_c = π .* (pc_grid .* 𝒞′ .+ z .* 𝒳′_c)
    F_m = π .* (pm_grid .* 𝒞′ .+ z .* 𝒳′_m)

    # =========================================================================
    # Divergence: ∇·F = ∂F_c/∂p_c + ∂F_m/∂p_m
    # Use diff_operator for consistency with Jacobian computation
    # (forward/backward at boundaries, central differences interior)
    # =========================================================================
    div_F = diff_operator(F_c, 1) / Δc + diff_operator(F_m, 2) / Δm

    # =========================================================================
    # Residual: R = ρ 𝒞'(c̃) + ∇·F (docs line 211)
    # =========================================================================
    lambda_stats = nothing
    if λ === nothing && estimate_λ
        tiny = 1e-14
        lambda_hat = 𝒞′ .+ div_F ./ (π .+ tiny)

        mask = trues(N, N)
        mask[1, :] .= false
        mask[end, :] .= false
        mask[:, 1] .= false
        mask[:, end] .= false

        log_det = jacobian_determinant(x̃c, x̃m, pc, pm)
        mask .&= log_det .> det_threshold

        pi_cut = quantile(vec(Float64.(π)), density_q)
        mask .&= π .>= pi_cut

        if Ubar !== nothing
            u = c̃ .- pc_grid .* x̃c .- pm_grid .* x̃m
            if Ubar isa Real
                mask .&= u .> (Float64(Ubar) + Ubar_tol)
            else
                mask .&= u .> (Float64.(Ubar) .+ Ubar_tol)
            end
        end

        vals = Float64.(lambda_hat[mask])
        weights = Float64.(π[mask]) .* pi_info.cell_area
        finite = isfinite.(vals) .& (weights .> 0)
        vals = vals[finite]
        weights = weights[finite]

        if length(vals) < 10
            λ = Float64(median(vec(Float64.(lambda_hat[2:end-1, 2:end-1]))))
        else
            λ = _weighted_median(vals, weights)
        end

        lambda_stats = (
            n = length(vals),
            weight = sum(weights),
            min = isempty(vals) ? NaN : minimum(vals),
            max = isempty(vals) ? NaN : maximum(vals),
            iqr = isempty(vals) ? NaN : (quantile(vals, 0.75) - quantile(vals, 0.25)),
            det_threshold = det_threshold,
            density_q = density_q,
            pi_cut = pi_cut,
        )
    end

    λ_val = λ === nothing ? 0.0 : Float64(λ)
    R = π .* (𝒞′ .- λ_val) .+ div_F

    # Set boundaries to NaN (excluded from analysis per docs line 212)
    R[1, :] .= NaN
    R[end, :] .= NaN
    R[:, 1] .= NaN
    R[:, end] .= NaN

    return log.(abs.(R) .+ 1e-12), λ_val, lambda_stats
end

function euler_lagrange_residual(c̃::AbstractMatrix{<:Real}, x̃c::AbstractMatrix{<:Real},
                                 x̃m::AbstractMatrix{<:Real},
                                 pc::AbstractVector{<:Real}, pm::AbstractVector{<:Real},
                                 Π::AbstractMatrix{<:Real}, z::AbstractMatrix{<:Real},
                                 ρ_effort::Real; γ::Real=0.0, kwargs...)
    el_res, _, _ = euler_lagrange_residual_with_lambda(
        c̃, x̃c, x̃m, pc, pm, Π, z, ρ_effort;
        γ=γ, kwargs...
    )
    return el_res
end


# =============================================================================
# Method 3: Neighbor-Based Bunching Scale (docs lines 166-170)
# =============================================================================

"""
    bunching_scale(xc, xm; dist=5) → Matrix{Float64}

Compute the minimum L1 distance to nearest distinct neighbor allocation.

This metric measures how close each allocation is to its neighbors. Near-zero
distances indicate local bunching even if derivatives are noisy. Useful for
disambiguating thin seams or grid-alignment artifacts.

# Arguments
- `xc::AbstractMatrix{<:Real}`: Cognitive effort allocations (original scale, NOT transformed)
- `xm::AbstractMatrix{<:Real}`: Manual effort allocations (original scale, NOT transformed)
- `dist::Int=5`: Manhattan neighborhood radius to search

# Returns
Matrix of minimum L1 distances: min_{(k,l)≠(i,j)} |x_c(i,j)-x_c(k,l)| + |x_m(i,j)-x_m(k,l)|

Thresholds (docs line 169):
- scale < 0.01: Tight bunching
- scale > 0.1: Separated (no bunching)

# Note
This function operates on the ORIGINAL scale allocations (x_c, x_m), not the
transformed variables (x̃_c = x_c^ρ, x̃_m = x_m^ρ). If you have transformed
variables, convert back first: x_s = x̃_s^{1/ρ}

# Example
```julia
# Using original scale allocations
scale = bunching_scale(result.xc .^ (1/2.8), result.xm .^ (1/2.8))
tight_bunching = scale .< 0.01
```
"""
function bunching_scale(xc::AbstractMatrix{<:Real}, xm::AbstractMatrix{<:Real}; dist::Int=5)
    N = size(xc, 1)
    @assert size(xc) == size(xm) "Effort arrays must have same size"
    @assert size(xc, 1) == size(xc, 2) "Arrays must be square"

    scale = fill(Inf, N, N)

    for i in 1:N, j in 1:N
        for k in max(1, i-dist):min(N, i+dist)
            for l in max(1, j-dist):min(N, j+dist)
                if k == i && l == j
                    continue
                end
                d = abs(xc[i, j] - xc[k, l]) + abs(xm[i, j] - xm[k, l])
                scale[i, j] = min(scale[i, j], d)
            end
        end
    end

    return scale
end

"""
    bunching_scale_log(xc, xm; dist=5) → Matrix{Float64}

Log-scale version of bunching_scale: log₁₀(bunching_scale + 10⁻¹²)

This is useful for visualization and comparison with other log-scale metrics.
Threshold: log < -2 (scale < 0.01) indicates tight bunching.

# Arguments
- `xc::AbstractMatrix{<:Real}`: Cognitive effort allocations (original scale)
- `xm::AbstractMatrix{<:Real}`: Manual effort allocations (original scale)
- `dist::Int=5`: Manhattan neighborhood radius to search

# Returns
Matrix of log₁₀(scale + 10⁻¹²)

# Example
```julia
log_scale = bunching_scale_log(result.xc .^ (1/2.8), result.xm .^ (1/2.8))
```
"""
function bunching_scale_log(xc::AbstractMatrix{<:Real}, xm::AbstractMatrix{<:Real}; dist::Int=5)
    return log10.(bunching_scale(xc, xm; dist=dist) .+ 1e-12)
end


# =============================================================================
# Utility Functions
# =============================================================================

"""
    bunching_mass(detector_values, Π, threshold) → Float64

Compute the probability mass in bunching regions.

# Arguments
- `detector_values::AbstractMatrix{<:Real}`: Output from any detector (log scale)
- `Π::AbstractMatrix{<:Real}`: Type distribution (probabilities, sum to 1)
- `threshold::Real`: Log-scale threshold below which bunching is detected

# Returns
Sum of Π over cells where detector_values < threshold.

# Example
```julia
# Bunching mass where Jacobian determinant < 10^{-6}
log_det = jacobian_determinant(result.xc, result.xm, data.pc, data.pm)
mass = bunching_mass(log_det, data.Pi, -6.0)
println("Bunching mass: \$(round(mass * 100, digits=2))%")
```
"""
function bunching_mass(detector_values::AbstractMatrix{<:Real},
                       Π::AbstractMatrix{<:Real},
                       threshold::Real)
    mask = detector_values .< threshold
    # Handle NaN values (boundaries) - treat as non-bunching
    mask[isnan.(detector_values)] .= false
    return sum(Π[mask])
end

"""
    bunching_mask(detector_values, threshold) → BitMatrix

Create a boolean mask for bunching regions.

# Arguments
- `detector_values::AbstractMatrix{<:Real}`: Output from any detector (log scale)
- `threshold::Real`: Log-scale threshold below which bunching is detected

# Returns
BitMatrix where true indicates bunching (detector_values < threshold).
NaN values are treated as non-bunching.

# Example
```julia
log_det = jacobian_determinant(result.xc, result.xm, data.pc, data.pm)
mask = bunching_mask(log_det, -6.0)
```
"""
function bunching_mask(detector_values::AbstractMatrix{<:Real}, threshold::Real)
    mask = detector_values .< threshold
    # Handle NaN values (boundaries) - treat as non-bunching
    mask[isnan.(detector_values)] .= false
    return mask
end

end # module BunchingDetection
