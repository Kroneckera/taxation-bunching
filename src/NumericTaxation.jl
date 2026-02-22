module NumericTaxation
using Reexport


include("ConvexFunctions.jl")
@reexport using .ConvexFunctions

include("ApproximationNode.jl")
@reexport using .ApproximationNodes

include("Variables.jl")
@reexport using .VariablesModule

include("IterativeAlgorithm.jl")
@reexport using .IterativeAlgorithms

include("utilities.jl")
@reexport using .Utilities

include("BunchingDetection.jl")
@reexport using .BunchingDetection

include("models/BaselineModel.jl")
@reexport using .BaselineModels

include("models/BaselineNonlinearDisabilityModel.jl")
@reexport using .BaselineNonlinearModels
include("models/IndirectModel.jl")
@reexport using .IndirectModels

include("experiments.jl")
@reexport using .Experiments

include("models/BaselineNonlinearDisability1DModel.jl")
@reexport using .BaselineNonlinear1DModels

end
