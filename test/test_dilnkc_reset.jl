module test_dilnkc_reset

using Test
using SparseArrays
using StaticArrays
using ExtendableSparse
using ExtendableSparse: SparseMatrixDILNKC

function test()
    return @testset "DILNKC reset and typed conversion" begin
        for T in (Float32, ComplexF64, SMatrix{2, 2, Float64, 4}), Ti in (Int32, Int)
            L = SparseMatrixDILNKC{T, Ti}(12, 3)
            @test all(iszero, L.nzval)
            for i in 1:12
                L[i, 1] = i * one(T)
            end
            L[2, 2] = 2 * one(T)
            L[3, 3] = 3 * one(T)
            @test nnz(L) == 14
            @test sparse(L)[12, 1] == 12 * one(T)
            for convert in (sparse, SparseMatrixCSC)
                C = convert(L)
                @test eltype(C) == T
                @test eltype(C.rowval) == Ti
                @test size(C) == (12, 3)
                @test C[3, 3] == 3 * one(T)
            end
            buffers = (L.colptr, L.rowval, L.nzval, L.colstart)
            lengths = length.((L.colptr, L.rowval, L.nzval))
            for cycle in 1:3
                @test reset!(L) === L
                @test all(t -> t[1] === t[2], zip((L.colptr, L.rowval, L.nzval, L.colstart), buffers))
                @test length.((L.colptr, L.rowval, L.nzval)) == lengths
                @test all(iszero, L.colptr)
                @test all(iszero, L.rowval)
                @test nnz(L) == 0
                @test L.nentries == 0
                @test isempty(L.colstart)
                @test all(iszero, L.nzval)
                @test size(sparse(L)) == (12, 3)
                @test iszero(L[2, 2])
                rawupdateindex!(L, +, 2 * one(T), 2, 2)
                @test L.colptr[L.colstart[2]] == 0
                @test L[2, 2] == 2 * one(T)
                @test sparse(L)[2, 2] == 2 * one(T)
            end
        end
    end
end

test()

end
