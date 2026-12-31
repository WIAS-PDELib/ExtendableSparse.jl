module BenchmarkConstruction
using ExtendableSparse
using SparseArrays
using MultiFloats
using ForwardDiff
using BenchmarkTools
using Printf
using ExtendableSparse: GenericExtendableSparseMatrixCSC
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict

const Dual64 = ForwardDiff.Dual{Float64, Float64, 1}

function measure(Tm, T, k, l, m)
    t1 = @belapsed fdrand($T, $k, $l, $m, matrixtype = $SparseMatrixCSC) seconds = 0.1 samples = 20 evals = 1
    t2 = @belapsed fdrand($T, $k, $l, $m, matrixtype = $GenericExtendableSparseMatrixCSC{$(Tm)}) seconds = 0.1 samples = 20 evals = 1
    t3 = @belapsed fdrand($T, $k, $l, $m, matrixtype = $Tm) seconds = 0.1 samples = 20 evals = 1
    @printf(
        "%s (%d,%d,%d): CSC %.4f  Extendable %.4f  Extension %.4f\n",
        string(T),
        k,
        l,
        m,
        t1 * 1000,
        t2 * 1000,
        t3 * 1000
    )

    return (csc = t1, extendable = t2, extension = t3)
end

"""
    main()

Opt-in construction timings (requires the test environment's BenchmarkTools,
MultiFloats, and ForwardDiff). No wall-clock ratios are test assertions.
"""
function main()
    cases = (
        (Float64, (1000, 1, 1)), (Float64, (100, 100, 1)),
        (Float64, (20, 20, 20)), (Float64x2, (1000, 1, 1)),
        (Float64x2, (100, 100, 1)), (Dual64, (20, 20, 20)),
    )
    return [
        (; backend = Tm, type = T, grid, times = measure(Tm, T, grid...))
            for Tm in (SparseMatrixLNK, SparseMatrixDict, SparseMatrixDILNKC),
            (T, grid) in cases
    ]
end
end
