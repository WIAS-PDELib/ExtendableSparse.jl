module test_fdrand_reset

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: AbstractExtendableSparseMatrixCSC, partitioning!
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict
using ExtendableSparse: GenericExtendableSparseMatrixCSC, GenericMTExtendableSparseMatrixCSC

function pattern(A)
    if A isa SparseMatrixCSC || A isa AbstractExtendableSparseMatrixCSC
        C = sparse(A)
        return (copy(C.colptr), copy(C.rowval))
    elseif A isa SparseMatrixDict
        return Set(keys(A.values))
    elseif A isa Union{SparseMatrixLNK, SparseMatrixDILNKC}
        return (copy(A.colptr), copy(A.rowval), nnz(A), A.nentries)
    end
    return nothing
end

function test()
    return @testset "Repeated fdrand! numeric refresh" begin
        for T in (Float32, Float64, ComplexF64)
            expected = Matrix(fdrand(T, 4; rand = () -> one(T)))
            matrices = (
                zeros(T, 4, 4), spzeros(T, 4, 4),
                Tridiagonal(zeros(T, 3), zeros(T, 4), zeros(T, 3)),
                SparseMatrixLNK{T, Int32}(4, 4),
                SparseMatrixDILNKC{T, Int32}(4, 4),
                SparseMatrixDict{T, Int32}(4, 4),
                GenericExtendableSparseMatrixCSC{SparseMatrixLNK, T, Int32}(4, 4),
                GenericExtendableSparseMatrixCSC{SparseMatrixDILNKC, T, Int32}(4, 4),
                GenericExtendableSparseMatrixCSC{SparseMatrixDict, T, Int32}(4, 4),
                MTExtendableSparseMatrixCSC{T, Int32}(4, 4, 2),
                GenericMTExtendableSparseMatrixCSC{SparseMatrixDict{T, Int32}, T, Int32}(4, 4, 2),
            )
            for A in matrices
                if A isa GenericMTExtendableSparseMatrixCSC
                    partitioning!(A, [1, 2, 3], [1, 3, 5])
                end
                if A isa AbstractSparseMatrix
                    updateindex!(A, +, T(9), 1, 4)
                elseif A isa Tridiagonal
                    A[1, 2] = T(9)
                else
                    A[1, 4] = T(9)
                end
                @test fdrand!(A, 4; rand = () -> one(T)) === A
                @test Matrix(A) == expected
                structure = pattern(A)
                for cycle in 1:3
                    fdrand!(A, 4; rand = () -> one(T))
                    @test Matrix(A) == expected
                    @test isequal(pattern(A), structure)
                end
                if A isa AbstractSparseMatrix
                    fdrand!(A, 4; rand = () -> one(T), update = (A, v, i, j) -> updateindex!(A, +, v, i, j))
                    @test Matrix(A) == expected
                end
                if A isa GenericMTExtendableSparseMatrixCSC
                    @test A.colparts == [1, 2, 3]
                    @test A.partnodes == [1, 3, 5]
                end
            end
        end
    end
end

test()

end
