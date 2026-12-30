module test_dirichlet
using Test
using ExtendableSparse
using SparseArrays
using LinearAlgebra

function tdirichlet(A)
    n = size(A, 1)
    for i in 1:10:n
        A[i, i] = 1.0e30
    end
    f = ones(n)
    u = A \ f
    diri = mark_dirichlet(A)
    fD = f .* (1 .- diri)
    AD = eliminate_dirichlet(A, diri)
    uD = AD \ fD
    return norm(uD - u, Inf) < 1.0e-20
end

@test tdirichlet(fdrand(20; matrixtype = SparseMatrixCSC))
@test tdirichlet(fdrand(20; matrixtype = ExtendableSparseMatrix))

@test tdirichlet(fdrand(4, 5; matrixtype = SparseMatrixCSC))
@test tdirichlet(fdrand(4, 5; matrixtype = ExtendableSparseMatrix))

@test tdirichlet(fdrand(2, 2, 4, matrixtype = SparseMatrixCSC))
@test tdirichlet(fdrand(2, 2, 4; matrixtype = ExtendableSparseMatrix))

end
