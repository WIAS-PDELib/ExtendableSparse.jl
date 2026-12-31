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
        # Cover every storage path once, distributing value types rather than
        # multiplying the full backend/type/cycle product.
        matrices = (
            zeros(Float64, 4, 4), spzeros(Float32, 4, 4),
            Tridiagonal(zeros(3), zeros(4), zeros(3)),
            SparseMatrixLNK{Float64, Int32}(4, 4),
            SparseMatrixDILNKC{ComplexF64, Int32}(4, 4),
            SparseMatrixDict{Float32, Int32}(4, 4),
            GenericExtendableSparseMatrixCSC{SparseMatrixLNK, ComplexF64, Int32}(4, 4),
            GenericExtendableSparseMatrixCSC{SparseMatrixDILNKC, Float32, Int32}(4, 4),
            GenericExtendableSparseMatrixCSC{SparseMatrixDict, Float64, Int32}(4, 4),
            MTExtendableSparseMatrixCSC{Float64, Int32}(4, 4, 2),
            GenericMTExtendableSparseMatrixCSC{SparseMatrixDict{ComplexF64, Int32}, ComplexF64, Int32}(4, 4, 2),
        )
        for A in matrices
            T = eltype(A)
            expected = Matrix(fdrand(T, 4; rand = () -> one(T)))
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
            for cycle in 1:2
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

test()

end
