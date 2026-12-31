module BenchmarkCSCBulkLoading

using BenchmarkTools
using SparseArrays
using SparseArrays: getcolptr, getrowval, getnzval
using ExtendableSparse
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC

# Reference implementation before #18, not part of ordinary CI.
function incremental(Backend, C)
    T, Ti = eltype(C), eltype(getrowval(C))
    L = Backend{T, Ti}(size(C)...)
    rows, values = getrowval(C), getnzval(C)
    for j in 1:size(C, 2), k in nzrange(C, j)
        L[rows[k], j] = values[k]
    end
    return L
end

function columns(lengths)
    pointers = cumsum(vcat(1, collect(lengths)))
    rows = vcat([collect(1:k) for k in lengths]...)
    return SparseMatrixCSC(max(20, maximum(lengths)), length(lengths), pointers, rows, ones(length(rows)))
end

function estimate(trial)
    best = minimum(trial)
    return (time_ns = best.time, bytes = best.memory, allocations = best.allocs)
end

"""
    main()

Compare canonical CSC bulk conversion with the original insertion constructor.
Six column distributions and two backends give 12 cases, with at most 20 samples
per timing. Inputs are deterministic, construction is warmed, and output
structure/values are checked before measuring. Requires BenchmarkTools.
"""
function main()
    cases = (
        ("short", columns(fill(4, 20))),
        ("medium", columns(fill(64, 100))),
        ("long", columns([5000])),
        ("skewed", columns(vcat(5000, fill(3, 19)))),
        ("2D grid", fdrand(100, 100; rand = () -> 1, matrixtype = SparseMatrixCSC)),
        ("3D grid", fdrand(20, 20, 20; rand = () -> 1, matrixtype = SparseMatrixCSC)),
    )
    return [
        begin
            expected = SparseMatrixCSC(incremental(Backend, C))
            result = SparseMatrixCSC(Backend(C))
            @assert getcolptr(result) == getcolptr(expected)
            @assert getrowval(result) == getrowval(expected)
            @assert getnzval(result) == getnzval(expected)
            before = @benchmark incremental($Backend, $C) samples = 20 evals = 1 seconds = 1
            after = @benchmark $Backend($C) samples = 20 evals = 1 seconds = 1
            (; name, backend = Backend, dimensions = size(C), stored = nnz(C), before = estimate(before), after = estimate(after))
        end
            for (name, C) in cases, Backend in (SparseMatrixLNK, SparseMatrixDILNKC)
    ]
end

end
