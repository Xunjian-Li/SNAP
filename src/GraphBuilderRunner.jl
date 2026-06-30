module GraphBuilderRunner

export set_graph_builder_exe
export build_umap_graph_hnsw_exe, build_tsne_graph_hnsw_exe

function _default_exe_path()
    name = Sys.iswindows() ? "graph_builder.exe" : "graph_builder"
    return normpath(joinpath(@__DIR__, "..", "deps", "bin", name))
end

const DEFAULT_EXE = Ref{String}(_default_exe_path())

function set_graph_builder_exe(path::AbstractString)
    DEFAULT_EXE[] = abspath(String(path))
    return DEFAULT_EXE[]
end

function _read_graph_output_file(path::AbstractString)
    open(path, "r") do io
        rc  = read(io, Int32)
        n   = read(io, Int32)
        nnz = read(io, Int32)

        rc == 0 || error("graph_builder failed with code $rc")

        row_ptr = Vector{Int}(undef, n + 1)
        col_ind = Vector{Int}(undef, nnz)
        values  = Vector{Float64}(undef, nnz)

        @inbounds for i in 1:(n + 1)
            row_ptr[i] = Int(read(io, UInt32)) + 1
        end
        @inbounds for i in 1:nnz
            col_ind[i] = Int(read(io, UInt32)) + 1
        end
        @inbounds for i in 1:nnz
            values[i] = read(io, Float64)
        end

        return (
            n       = Int(n),
            nnz     = Int(nnz),
            row_ptr = row_ptr,
            col_ind = col_ind,
            values  = values,
        )
    end
end

# =============================================================================
# UMAP
# =============================================================================

function _write_umap_input_file(
    path::AbstractString,
    X::AbstractMatrix{<:AbstractFloat};
    n_neighbors::Integer,
    nthreads::Integer,
    rand_seed::Integer,
    local_connectivity::Real,
    set_op_mix_ratio::Real,
)
    N, D = size(X)
    X64 = Matrix{Float64}(X)

    open(path, "w") do io
        write(io, Int32(1))  # mode
        write(io, Int32(N))
        write(io, Int32(D))
        write(io, Int32(n_neighbors))
        write(io, UInt32(nthreads))
        write(io, Int32(rand_seed))
        write(io, Float64(local_connectivity))
        write(io, Float64(set_op_mix_ratio))

        @inbounds for i in 1:N, d in 1:D
            write(io, X64[i, d])
        end
    end
    return nothing
end

function build_umap_graph_hnsw_exe(
    X::AbstractMatrix{T};
    exe::AbstractString      = DEFAULT_EXE[],
    n_neighbors::Integer     = 15,
    nthreads::Integer        = 1,
    rand_seed::Integer       = 42,
    local_connectivity::Real = 1.0,
    set_op_mix_ratio::Real   = 1.0,
) where {T<:AbstractFloat}
    isfile(exe) || error("graph_builder exe not found: $exe")

    mktempdir() do dir
        input_path  = joinpath(dir, "umap_graph_in.bin")
        output_path = joinpath(dir, "umap_graph_out.bin")

        _write_umap_input_file(
            input_path,
            X;
            n_neighbors = n_neighbors,
            nthreads = nthreads,
            rand_seed = rand_seed,
            local_connectivity = local_connectivity,
            set_op_mix_ratio = set_op_mix_ratio,
        )

        run(`$(exe) $(input_path) $(output_path)`)
        return _read_graph_output_file(output_path)
    end
end

# =============================================================================
# t-SNE
# =============================================================================

function _write_tsne_input_file(
    path::AbstractString,
    X::AbstractMatrix{<:AbstractFloat};
    perplexity::Real,
    K::Integer,
    sigma::Real,
    knn_algo::Integer,
    n_trees::Integer,
    search_k::Integer,
    nthreads::Integer,
    rand_seed::Integer,
)
    N, D = size(X)
    X64 = Matrix{Float64}(X)

    open(path, "w") do io
        write(io, Int32(2))  # mode
        write(io, Int32(N))
        write(io, Int32(D))
        write(io, Float64(perplexity))
        write(io, Int32(K))
        write(io, Float64(sigma))
        write(io, Int32(knn_algo))
        write(io, Int32(n_trees))
        write(io, Int32(search_k))
        write(io, UInt32(nthreads))
        write(io, Int32(rand_seed))

        @inbounds for i in 1:N, d in 1:D
            write(io, X64[i, d])
        end
    end
    return nothing
end

function build_tsne_graph_hnsw_exe(
    X::AbstractMatrix{T};
    exe::AbstractString   = DEFAULT_EXE[],
    perplexity::Real      = 30.0,
    K::Integer            = 0,
    sigma::Real           = 1.0,
    knn_algo::Integer     = 0,   # 0 = HNSW, consistent with your C++
    n_trees::Integer      = 0,
    search_k::Integer     = 0,
    nthreads::Integer     = 1,
    rand_seed::Integer    = 42,
) where {T<:AbstractFloat}
    isfile(exe) || error("graph_builder exe not found: $exe")

    N = size(X, 1)
    K_use = K > 0 ? K : min(Int(floor(3 * perplexity)), N - 1)
    K_use = max(1, min(K_use, N - 1))

    mktempdir() do dir
        input_path  = joinpath(dir, "tsne_graph_in.bin")
        output_path = joinpath(dir, "tsne_graph_out.bin")

        _write_tsne_input_file(
            input_path,
            X;
            perplexity = perplexity,
            K = K_use,
            sigma = sigma,
            knn_algo = knn_algo,
            n_trees = n_trees,
            search_k = search_k,
            nthreads = nthreads,
            rand_seed = rand_seed,
        )

        run(`$(exe) $(input_path) $(output_path)`)
        return _read_graph_output_file(output_path)
    end
end

end # module