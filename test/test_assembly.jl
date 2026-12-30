module test_assembly
using Test
using SparseArrays
using ExtendableSparse
using ExtendableSparse: GenericExtendableSparseMatrixCSC
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict

function test(Tm; m = 8, n = 8, xnnz = 20, nsplice = 1)
    A = GenericExtendableSparseMatrixCSC{Tm}{Float64, Int64}(m, n)
    m, n = size(A)
    S = spzeros(m, n)
    for isplice in 1:nsplice
        for inz in 1:xnnz
            i = rand((1:m))
            j = rand((1:n))
            a = 1.0 + rand()
            S[i, j] += a
            A[i, j] += a
        end
        flush!(A)
        @assert all(j -> issorted(A.cscmatrix.rowval[nzrange(A.cscmatrix, j)]), 1:n)
        @assert(nnz(S) == nnz(A))
        @assert sparse(A) == S
    end
    return true
end
for Tm in (SparseMatrixLNK, SparseMatrixDict, SparseMatrixDILNKC),
        (m, n, xnnz, nsplice) in ((4, 4, 0, 1), (8, 8, 20, 2), (12, 7, 20, 2), (7, 12, 20, 2))
    @test test(Tm; m, n, xnnz, nsplice)
end

end
