module Utilities


export get_coordinate_array, get_irreducible_IC_constraints
export get_default_callback, get_jupyter_callback, get_default_schedule
export diff_operator, z_update_callback
export EL_violation
export generate_p_data
export get_bunching_scale
export multivariate_kde

using ProgressMeter
ProgressMeter.ijulia_behavior(:append)
using Random
using DataFrames, StatFiles
using StatsBase
using JLD2
using NFFT
using Plots, Images, ImageMagick, FileIO
using Images, ImageFiltering

using JuMP
using ..IterativeAlgorithms

function get_coordinate_array(x::AbstractVector{<:Real}...)
    # create an array of size D x N1 x N2 x ... x ND from x
    # where N1, N2, ..., ND are the lengths of the vectors in x
    D = length(x)
    X = zeros(Float64, tuple(D, map(length, x)...))
    # fill X with the values of x
    for i in CartesianIndices(X)
        X[i] = x[i.I[1]][i.I[i.I[1]+1]]
    end
    return X
end


function get_irreducible_IC_constraints(dims::NTuple{D, Int}; Δ::Int=1) where D
    # get the irreducible IC constraints for a D-dimensional grid
    # Δ is the maximum distance between two points in the grid in L1 norm
    IC = [CartesianIndex{D}[] for _ in CartesianIndices(dims)]
    for i in CartesianIndices(dims)
        for offset in CartesianIndices(Tuple(-Δ:Δ for _ in 1:D))
            j = i + offset
            if all(1 <= j.I[k] <= dims[k] for k in 1:D) && gcd(offset.I...) == 1
                push!(IC[i], j)
            end
        end
        sort!(IC[i])
    end
    return IC
end

function get_jupyter_callback()
    """
    Jupyter-compatible callback using simple print with in-place updates.
    """
    iteration = Ref(0)
    start_time = time()

    function callback(
            tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num
        )
        iteration[] += 1
        elapsed = time() - start_time

        # Format time
        time_str = "$(floor(Int,elapsed÷60)):$(lpad(floor(Int,elapsed%60),2,'0'))"

        # Clear previous output and print new line
        if isdefined(Main, :IJulia) && Main.IJulia.inited
            # In Jupyter: clear and print
            Main.IJulia.clear_output(true)
            println("Iteration $(iteration[])  |  Time: $time_str  |  ε=$(step.ε)  |  nonproper=$(num_nonproper_nodes)  |  IC: $(total_IC_num) (+$(added_IC_num))  |  $(status)")
        else
            # In terminal: use carriage return to update same line
            print("\rIteration $(iteration[])  |  Time: $time_str  |  ε=$(step.ε)  |  nonproper=$(num_nonproper_nodes)  |  IC: $(total_IC_num) (+$(added_IC_num))  |  $(status)                    ")
            flush(stdout)
        end
    end
    return callback
end

function get_default_callback(;
    total_steps::Union{Nothing, Int}=nothing,
    desc::String="Schedule progress: ",
)
    # Check if we're running in Jupyter
    if isdefined(Main, :IJulia) && Main.IJulia.inited
        return get_jupyter_callback()
    end

    # Use ProgressMeter for regular terminal
    if isnothing(total_steps)
        progress = ProgressUnknown(; desc="Iteration: ")
        callback = (tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num) -> begin
            next!(progress; showvalues = [
                ("ε", step.ε),
                ("nonproper", num_nonproper_nodes),
                ("status", status),
                ("IC total", total_IC_num),
                ("IC added", added_IC_num),
            ])
        end
        return callback
    end

    total_steps > 0 || error("total_steps must be positive (got $total_steps)")
    progress = Progress(total_steps; desc=desc)

    step_counter = Ref(0)
    last_eps = Ref{Union{Nothing, Float64}}(nothing)

    callback = (tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num) -> begin
        if isnothing(last_eps[]) || step.ε != last_eps[]
            step_counter[] = min(step_counter[] + 1, total_steps)
            last_eps[] = step.ε
        end
        ProgressMeter.update!(progress, step_counter[]; showvalues = [
            ("ε", step.ε),
            ("nonproper", num_nonproper_nodes),
            ("status", status),
            ("IC total", total_IC_num),
            ("IC added", added_IC_num),
        ])
    end
    return callback
end

function z_update_callback()
    default_callback = get_default_callback()
    # Accept any status that indicates a feasible solution exists
    # Including UNKNOWN_RESULT_STATUS since Mosek barrier method often returns this
    feasible_statuses = [MOI.OPTIMAL, MOI.FEASIBLE_POINT, MOI.UNKNOWN_RESULT_STATUS]
    function callback(
            tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num
        )
        default_callback(tax_model, step, status, num_nonproper_nodes, added_IC_num, total_IC_num)
        if !isnothing(tax_model.z) && status in feasible_statuses && num_nonproper_nodes == 0
            N = tax_model.N
            tax_model.z = zeros(size(tax_model.pi))
            z_idx = 1

            ids = sortperm(tax_model.z_vals)
            tax_model.z_vals = tax_model.z_vals[ids]
            tax_model.z_dist = tax_model.z_dist[ids]

            local_z_dist = deepcopy(tax_model.z_dist)

            ids = sortperm(vec(get_y(tax_model)))
            Pi_sum = sum(tax_model.pi)
            for i in ids
                local_m = tax_model.pi[i] / Pi_sum
                while local_z_dist[z_idx] < local_m && z_idx < length(tax_model.z_dist)
                    tax_model.z[i] += tax_model.z_vals[z_idx] * local_z_dist[z_idx]
                    local_m -= local_z_dist[z_idx]
                    z_idx += 1
                end
                tax_model.z[i] += tax_model.z_vals[z_idx] * local_m
                tax_model.z[i] /= (tax_model.pi[i] / Pi_sum)
                local_z_dist[z_idx] -= local_m
            end
            @show mean(tax_model.z)
        end
    end
    return callback
end


function get_default_schedule(;
    init_error::Real=0.1, final_error::Real=1e-8, rate::Real=0.5,
    IC_update_threshold::Real=1e-4,
    new_IC_threshold::Real=1e-4, old_IC_threshold::Real=1e18,
    num_points_multiplier::Int=2
)
    schedule = OptimizationStep[]
    ε = init_error
    while ε / rate  > final_error
        step = OptimizationStep(
            ε, num_points_multiplier,
            ε < IC_update_threshold,
            new_IC_threshold, old_IC_threshold
        )
        push!(schedule, step)
        ε *= rate
    end
    return schedule
end

function diff_operator(X::AbstractArray{T, N}, dim::Int) where {T, N}
    # Create an array of zeros with the same size as X
    if T <: Real
        Δ = zeros(T, size(X))
    else
        Δ = zeros(AffExpr, size(X))
    end

    # Define indices for all dimensions as Colon() initially
    indices = ntuple(d -> Colon(), N)

    # Calculate the forward difference for the first slice along the specified dimension
    front_indices = Base.setindex(indices, 1, dim)
    middle_indices = Base.setindex(indices, 2, dim)
    Δ[front_indices...] = X[middle_indices...] - X[front_indices...]

    # Calculate the backward difference for the last slice along the specified dimension
    back_indices = Base.setindex(indices, size(X, dim), dim)
    penultimate_indices = Base.setindex(indices, size(X, dim) - 1, dim)
    Δ[back_indices...] = X[back_indices...] - X[penultimate_indices...]

    # Calculate the central differences for the middle slices along the specified dimension
    for i in 2:size(X, dim) - 1
        prev_indices = Base.setindex(indices, i - 1, dim)
        next_indices = Base.setindex(indices, i + 1, dim)
        current_indices = Base.setindex(indices, i, dim)
        Δ[current_indices...] = (X[next_indices...] - X[prev_indices...]) / 2
    end

    return Δ
end

"""
    EL_violation(...) - DEPRECATED

This function is deprecated. Use `euler_lagrange_residual` from the
`BunchingDetection` module instead, which implements the correct divergence
form from docs/multidimensional_skill_problem.md.

See: `using NumericTaxation: euler_lagrange_residual`
"""
function EL_violation(
    c::Matrix{<:Real}, xc::Matrix{<:Real}, xm::Matrix{<:Real},
    P::Array{<:Real, 3},
    Pi::Matrix{<:Real}, z::Matrix{<:Real},
    ζ::Real, γ::Real
    )
    @warn "EL_violation is deprecated. Use euler_lagrange_residual from BunchingDetection instead." maxlog=1

    pc = P[1, :, :]
    pm = P[2, :, :]

    δc = pc[2, 1] - pc[1, 1]
    δm = pm[1, 2] - pm[1, 1]

    if γ < 0.999
        coef = (1-γ)^(inv(1-γ))
        C1 = x -> x ^ (inv(1-γ)-1) * inv(1-γ) * coef
        C2 = x -> x ^ (inv(1-γ)-2) * inv(1-γ) * (inv(1-γ)-1) * coef
    else
        C1 = x-> exp(x)
        C2 = x-> exp(x)
    end

    Vc = diff_operator(log.(Pi), 1) / δc
    Vm = diff_operator(log.(Pi), 2) / δm
    Ucc = -diff_operator(xc, 1) / δc
    Ucm = -diff_operator(xc, 2) / δm
    Umm = -diff_operator(xm, 2) / δm
    Zc = diff_operator(z, 1) / δc
    Zm = diff_operator(z, 2) / δm

    lhs = C1.(c) .* (3 .+ pc .* Vc .+ pm .* Vm)
    lhs -= C2.(c) .* (pc .^ 2 .* Ucc .+ 2 .* pc .* pm .* Ucm .+ pm .^ 2 .* Umm)

    X1 = x -> (x) ^ (ζ - 1) * ζ / 2
    X2 = x -> -(x) ^ (ζ - 2) * ζ * (ζ - 1) / 2
    rhs = X1.(xc) .* (Zc + z .* Vc) .+ X1.(xm) .* (Zm + z .* Vm)
    rhs += z .* (X2.(xc) .* Ucc .+ X2.(xm) .* Umm)
    return lhs - rhs
end


function multivariate_kde(x, weights, bandwidth, grid)
    dims, n_data = size(x)
    shifts = [mean(x[i, :]) for i in 1:dims]
    x_shifted = x .- shifts
    T = collect(1.0 ./ bandwidth)

    Ms = [max(1000, ceil(Int, 4*T[i] * maximum(abs.(x_shifted[i, :])))) for i in 1:dims]
    Ms = [M % 2 == 0 ? M + 1 : M for M in Ms]
    ts = [LinRange(-T[i], T[i], Ms[i]) for i in 1:dims]

    wHat = weights / sum(weights)
    wHat = nfft_adjoint(x_shifted .* (2T ./ Ms), tuple(Ms...), wHat .+ 0im)

    # Create a multidimensional array for wHat
    exp_term = ones(Ms...)
    for idx in CartesianIndices(exp_term)
        sum_term = 0.0
        for k in 1:dims
            sum_term += (bandwidth[k]^2) * (ts[k][idx[k]]^2)
        end
        exp_term[idx] = exp(-2 * π^2 * sum_term)
    end
    wHat = wHat .* exp_term

    grid_shape = tuple([length(grid[i]) for i in 1:dims]...)
    grid_points = zeros(Float64, dims, prod(grid_shape))

    grid_idx = CartesianIndices(grid_shape)
    for (id, idx) in enumerate(CartesianIndices(grid_shape))
        for i in 1:dims
            grid_points[i, id] = 2 * T[i] / Ms[i] * (grid[i][idx[i]] - shifts[i])
        end
    end

    res = reshape(nfft(grid_points, wHat), grid_shape) * prod(2 * T[i] / Ms[i] for i in 1:dims)
    return real.(res)
end

function clamp_data(values, weights, lower_quantile, upper_quantile)
    sorted_indices = sortperm(values)
    sorted_values = values[sorted_indices]
    sorted_weights = weights[sorted_indices]
    cum_weights = cumsum(sorted_weights)

    total_weight = sum(weights)
    lower_bound = total_weight * lower_quantile
    upper_bound = total_weight * upper_quantile

    lower_index = searchsortedfirst(cum_weights, lower_bound)
    upper_index = searchsortedfirst(cum_weights, upper_bound)

    clamped_values = clamp.(values, sorted_values[lower_index], sorted_values[upper_index])
    return clamped_values
end


function reflect_data(p_manual, p_cognitive, weights)
    min_p_manual = minimum(p_manual)
    max_p_manual = maximum(p_manual)
    min_p_cognitive = minimum(p_cognitive)
    max_p_cognitive = maximum(p_cognitive)
    
    # Reflect across the boundaries
    reflected_manual = vcat(
        p_manual,
        2 * min_p_manual .- p_manual, 
        2 * max_p_manual .- p_manual, 
        p_manual,
        p_manual
    )
    reflected_cognitive = vcat(
        p_cognitive,
        p_cognitive,
        p_cognitive,
        2 * min_p_cognitive .- p_cognitive,
        2 * max_p_cognitive .- p_cognitive
    )
    reflected_weights = vcat(
        weights,
        weights,
        weights,
        weights,
        weights
    )
    
    # Reflect across the corners
    corner_manual = vcat(
        2 * min_p_manual .- p_manual, 
        2 * min_p_manual .- p_manual, 
        2 * max_p_manual .- p_manual, 
        2 * max_p_manual .- p_manual
    )
    corner_cognitive = vcat(
        2 * min_p_cognitive .- p_cognitive, 
        2 * max_p_cognitive .- p_cognitive, 
        2 * min_p_cognitive .- p_cognitive, 
        2 * max_p_cognitive .- p_cognitive
    )
    corner_weights = vcat(
        weights,
        weights,
        weights,
        weights
    )
    
    reflected_manual = vcat(reflected_manual, corner_manual)
    reflected_cognitive = vcat(reflected_cognitive, corner_cognitive)
    reflected_weights = vcat(reflected_weights, corner_weights)
    
    return (reflected_manual, reflected_cognitive, reflected_weights)
end


function generate_p_data(
        filename::String, N::Int; ρ::Float64 = 2.8,
        lower_quantile::Float64 = 0.05, upper_quantile::Float64 = 0.95,
        bandwidth_p::NTuple{2, <:Real} = (0.03, 0.03), bandwidth_z::Real = 0.03,
        num_z_points::Integer = 100000
    )
    # Load data from the .dta file
    df = DataFrame(load(filename))
    
    # Drop missing values
    dropmissing!(df, disallowmissing=true)
    
    # Extract the relevant columns
    a_manual = df[:, :a_manual]
    a_cognitive = df[:, :a_cognitive]
    weights = df[:, :perwt]
    z_values = df[:, :z_firm]
    
    # Clamp the data based on quantiles
    a_cognitive = clamp_data(a_cognitive, weights, lower_quantile, upper_quantile)
    a_manual = clamp_data(a_manual, weights, lower_quantile, upper_quantile)
    z_values = clamp_data(z_values, weights, 0.01, 0.99)
    
    # Define the parameter for the transformation
    κ = inv(2*ρ)  # Example value, should be defined as per your requirement
    
    # Transform the worker talent points
    p_manual = κ .* a_manual .^ (-ρ)
    p_cognitive = κ .* a_cognitive .^ (-ρ)
    
    # Perform boundary reflection
    p_manual_reflected, p_cognitive_reflected, weights_reflected = reflect_data(p_manual, p_cognitive, weights)

    # Combine the transformed points into a matrix for KDE
    points = hcat(p_cognitive_reflected, p_manual_reflected)
    p_cognitive_range = LinRange(minimum(p_cognitive), maximum(p_cognitive), N)
    p_manual_range = LinRange(minimum(p_manual), maximum(p_manual), N)
    grid = (p_cognitive_range, p_manual_range)
    p_density = multivariate_kde(points', weights_reflected, bandwidth_p, grid)

    z_range = collect(LinRange(minimum(z_values), maximum(z_values), num_z_points))
    z_density = multivariate_kde(z_values', weights, (bandwidth_z, ), (z_range,))

    data = Dict(
        "N" => N,
        "M" => num_z_points,
        "Pi" => p_density / sum(p_density),
        "pc" => p_cognitive_range,
        "pm" => p_manual_range,
        "z_vals" => z_range,
        "z_dist" => z_density / sum(z_density),
    )
    return data
end

#=
using KernelDensity
function generate_p_data(filename::String, N::Int; M::Int=100000, ρ::Real=2.8)
    df = DataFrame(load(filename))
    dropmissing!(df, disallowmissing=true)

    weights = df[!, "perwt"]
    A₁ = (df[!, "a_manual"]) .^ (-ρ) ./ (2ρ)
    A₂ = (df[!, "a_cognitive"]) .^ (-ρ) ./ (2ρ)
    # Clamp the data based on quantiles
    lower_quantile=0.05
    upper_quantile=0.95
    A₁ = clamp_data(A₁, weights, lower_quantile, upper_quantile)
    A₂ = clamp_data(A₂, weights, lower_quantile, upper_quantile)
    Z = df[!, "z_firm"]

    ζ = df[!, "zeta"][1]


    items = collect(1:length(weights))
    idx = sample(
        items, Weights(convert(Vector{Float64}, weights)), length(weights)
    )

    kde_z = kde(Z[idx], bandwidth=0.02)
    z_val = collect(LinRange(minimum(Z), maximum(Z), M))
    z_mass = [pdf(kde_z, item) for item ∈ z_val]
    z_mass ./= sum(z_mass)


    ax = minimum(A₁)
    bx = maximum(A₁)
    δx = (bx - ax) / N

    ay = minimum(A₂)
    by = maximum(A₂)
    δy = (by - ay) / N
    P₁ = Float64[]
    P₂ = Float64[]


    for i = -1:1, j  = -1:1
        if i == -1
            P₁ = vcat(P₁, 2*ax .- A₁[idx])
        elseif i == 0
            P₁ = vcat(P₁, A₁[idx])
        else
            P₁ = vcat(P₁, 2*bx .- A₁[idx])
        end

        if j == -1
            P₂ = vcat(P₂, 2*ay .- A₂[idx])
        elseif j == 0
            P₂ = vcat(P₂, A₂[idx])
        else
            P₂ = vcat(P₂, 2*by .- A₂[idx])
        end
    end

    p_kde = kde((P₁, P₂), bandwidth=(0.03, 0.03))

    p₁ = collect(LinRange(ax, bx, N))
    p₂ = collect(LinRange(ay, by, N))

    m = zeros(N, N)

    @showprogress for i = 1:N, j = 1:N
        m[i, j] = pdf(p_kde, p₁[i], p₂[j])
    end
    θ₁ = (p₁ .* (2ρ)) .^ (-1/ρ)
    θ₂ = (p₂ .* (2ρ)) .^ (-1/ρ)

    m ./= sum(m)

    data = Dict(
        "N" => N,
        "M" => M,
        "Pi" => m,
        "pc" => p₁,
        "pm" => p₂,
        "z_vals" => z_val,
        "z_dist" => z_mass,
    )
    return data
end
=#


function get_bunching_scale(xc::Array{Float64, 2}, xm::Array{Float64, 2}, i::Int, j::Int; dist::Int=5)
    scale = Inf
    N = size(xc, 1)
    for k = max(1, i-dist):min(N, i+dist)
        for l = max(1, j-dist):min(N, j+dist)
            if k == i && l == j
                continue
            end
            scale = min(scale, abs(xc[i, j] - xc[k, l]) + abs(xm[i, j] - xm[k, l]))
        end
    end
    return scale
end

end
