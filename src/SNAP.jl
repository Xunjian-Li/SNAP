module SNAP

using TimerOutputs

const PROFILE = true
const TO = TimerOutput()

"@ptimeit label expr  /  @ptimeit label begin ... end"
macro ptimeit(label, ex)
    return :(TimerOutputs.@timeit(TO, $(esc(label)), $(esc(ex))))
end

include("SparseNewtonExactTSNE.jl")
include("GraphBuilderRunner.jl")
include("FitSNEBridge.jl")
include("UMAPNewton.jl")
include("TSNENewton.jl")
include("Criterion.jl")

end # module SNAP






# module UMAPSN

# using AbstractFFTs
# using Distances
# using Printf
# using Printf: @sprintf
# using TimerOutputs
# using Base.Threads
# using NearestNeighbors

# using LinearAlgebra
# using Statistics
# using Random
# using FFTW



# using Base.Threads: @threads, nthreads, threadid

# # include("tsne_sn.jl")
# include("FitSNEBridge.jl")
# include("TSneSparseJulia.jl")
# include("utilities.jl")
# include("GraphBuilderRunner.jl")
# include("UMAPNewton.jl")
# # include("TSNESN.jl")

# export tsne

# end # module UMAPSN

