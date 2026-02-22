#!/usr/bin/env julia
import Pkg

project_dir = abspath(joinpath(@__DIR__, ".."))
Pkg.activate(project_dir)
@info "Instantiating Julia project environment" project_dir
Pkg.instantiate()

@info "Precompiling Julia packages"
Pkg.precompile()

pushfirst!(LOAD_PATH, joinpath(project_dir, "src"))
@info "Verifying local module load"
using NumericTaxation

println("\nJulia environment setup complete: ", project_dir)
println("Verified: using NumericTaxation")
println("Run scripts with: julia --project=. <script>")
println("Optional commercial solvers: set GUROBI_HOME/GRB_LICENSE_FILE or Mosek license as needed.")
