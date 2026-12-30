module BenchmarkMTFlush

using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: partitioning!

# Not included in runtests.jl: compare warmed kernels without CI timing limits.
function measure(f::F; samples = 5, evals = 1000) where {F}
    f()
    f()
    bytes = Inf
    seconds = Inf
    for _ in 1:samples
        GC.gc()
        allocated = @allocated for _ in 1:evals
            f()
        end
        elapsed = @elapsed for _ in 1:evals
            f()
        end
        bytes = min(bytes, allocated / evals)
        seconds = min(seconds, elapsed / evals)
    end
    return (; bytes, seconds)
end

function matrix(n, p)
    A = MTExtendableSparseMatrixCSC(n, n, p)
    nodes = round.(Int, range(1, n + 1; length = p + 1))
    for part in 1:p
        lo, hi = nodes[part], nodes[part + 1] - 1
        for j in lo:hi
            rawupdateindex!(A, +, 4.0, j, j, part)
            j > lo && rawupdateindex!(A, +, -1.0, j - 1, j, part)
            j < hi && rawupdateindex!(A, +, -1.0, j + 1, j, part)
        end
    end
    partitioning!(A, [1, p + 1], nodes; check = true)
    return A
end

function intermittent!(A, base, x, y)
    # Restore the baseline once per batch; its copy cost is included.
    A.cscmatrix = copy(base)
    for cycle in 1:10
        for part in eachindex(A.xmatrices)
            col = A.partnodes[part]
            rawupdateindex!(A, +, 1.0, col + cycle + 1, col, part)
        end
        # One structural merge followed by nine clean matvecs.
        for _ in 1:10
            mul!(y, A, x)
        end
    end
    return y
end

"""
    main(; n = 1000, partitions = (1, 4, 20), samples = 5, evals = 1000)

Return warmed clean-flush, sparse-access, and matvec measurements. The
intermittent workload adds ten entries per partition, with ten matvecs between
structural additions; its measurements are normalized per matvec and include
one baseline CSC copy per 100 matvecs. No timing/allocation limits are asserted.
"""
function main(; n = 1000, partitions = (1, 4, 20), samples = 5, evals = 1000)
    return map(partitions) do p
        n ÷ p >= 12 || throw(ArgumentError("each partition needs at least 12 nodes"))
        A = matrix(n, p)
        base = copy(A.cscmatrix)
        x = ones(n)
        y = zeros(n)
        mul!(y, A, x)
        @assert y == base * x
        clean_flush = measure(() -> flush!(A); samples, evals)
        sparse_access = measure(() -> sparse(A); samples, evals)
        clean_matvec = measure(() -> mul!(y, A, x); samples, evals)
        additions = measure(() -> intermittent!(A, base, x, y); samples, evals = 5)
        expected = copy(base)
        for part in 1:p, cycle in 1:10
            col = A.partnodes[part]
            expected[col + cycle + 1, col] = 1.0
        end
        @assert A.cscmatrix == expected
        @assert y == expected * x
        intermittent_matvec = (bytes = additions.bytes / 100, seconds = additions.seconds / 100)
        (; n, p, clean_flush, sparse_access, clean_matvec, intermittent_matvec)
    end
end

end
