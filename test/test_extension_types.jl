module test_extension_types

using Test
using SparseArrays
using ExtendableSparse
using ExtendableSparse: GenericExtendableSparseMatrixCSC
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict

function checktypes(A, T, Ti)
    @test eltype(A) == T
    @test eltype(A.cscmatrix.rowval) == Ti
    @test eltype(A.xmatrix) == T
    @test A.xmatrix isa ExtendableSparse.AbstractSparseMatrixExtension{T, Ti}
    return nothing
end

function checkinsertion(A)
    A[1, 2] = 1 + im
    @test sparse(A)[1, 2] == 1 + im
    A[2, 3] = 2 - 3im
    @test sparse(A)[2, 3] == 2 - 3im
    reset!(A)
    A[2, 1] = -1 + 2im
    @test sparse(A)[2, 1] == -1 + 2im
    return nothing
end

function test()
    return @testset "Extension construction and retyping" begin
        for Text in (SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict)
            for backend in (Text, Text{Float64, Int})
                A = GenericExtendableSparseMatrixCSC{backend, ComplexF64, Int32}(2, 3)
                checktypes(A, ComplexF64, Int32)
                checkinsertion(A)
                checktypes(A, ComplexF64, Int32)
                C = sparse(Int32[1], Int32[2], ComplexF64[1 + im], 2, 3)
                A = GenericExtendableSparseMatrixCSC{backend, ComplexF64, Int32}(C)
                checktypes(A, ComplexF64, Int32)
                checkinsertion(A)
                A = GenericExtendableSparseMatrixCSC{backend, ComplexF64, Int32}(
                    2, 3, copy(C.colptr), copy(C.rowval), copy(C.nzval)
                )
                checktypes(A, ComplexF64, Int32)
                checkinsertion(A)
            end
            A = GenericExtendableSparseMatrixCSC{Text}(Float64, 2, 3)
            A[1, 1] = 4.0
            for T in (Float32, ComplexF64)
                B = similar(A, T)
                checktypes(B, T, Int)
                @test size(B) == (2, 3)
                B[1, 2] = T(2)
                @test sparse(B)[1, 2] == T(2)
                if T == ComplexF64
                    checkinsertion(B)
                end
                @test A[1, 1] == 4.0
            end
            checktypes(similar(A), Float64, Int)
        end
        A = MTExtendableSparseMatrixCSC{Float64, Int32}(3, 2, 2)
        B = similar(A, ComplexF64)
        @test size(B) == size(A) == (2, 3)
        for X in (A, B)
            T = eltype(X)
            @test all(ext -> ext isa ExtendableSparse.AbstractSparseMatrixExtension{T, Int32}, X.xmatrices)
            value = T == ComplexF64 ? 1 + im : 1.0
            rawupdateindex!(X, +, value, 1, 2, 2)
            @test sparse(X)[1, 2] == value
            reset!(X)
            rawupdateindex!(X, +, value, 2, 3, 1)
            @test sparse(X)[2, 3] == value
            @test eltype(X.cscmatrix.rowval) == Int32
        end
    end
end

test()

end
