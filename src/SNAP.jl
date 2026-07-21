module SNAP

using TimerOutputs

const PROFILE = true
const TO = TimerOutput()

"@ptimeit label expr  /  @ptimeit label begin ... end"
macro ptimeit(label, ex)
    return :(TimerOutputs.@timeit(TO, $(esc(label)), $(esc(ex))))
end

function _default_fitsne_bin(::AbstractString="sn")
    root = normpath(joinpath(@__DIR__, ".."))
    exe = Sys.iswindows() ? "fast_tsne.exe" : "fast_tsne"
    path = joinpath(root, "deps", "bin", exe)
    isfile(path) && return realpath(path)
    error("fast_tsne binary not found.\nTried:\n  $path\nBuild it first or set fitsne_bin explicitly.")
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

