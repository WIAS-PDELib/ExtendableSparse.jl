module test_dictionary_extension

using Test
using SparseArrays
using ExtendableSparse
using ExtendableSparse: SparseMatrixDict, GenericExtendableSparseMatrixCSC, GenericMTExtendableSparseMatrixCSC

function test()
    return @testset "Dictionary cancellation and merges" begin
        for T in (Float32, Float64, ComplexF64), Ti in (Int32, Int)
            D = SparseMatrixDict{T, Ti}(2, 3)
            D[1, 2] = T(1)
            updateindex!(D, +, T(-1), 1, 2)
            @test iszero(D[1, 2])
            @test nnz(D) == 1
            updateindex!(D, +, zero(T), 2, 3)
            @test nnz(D) == 1
            D[1, 2] = T(2)
            updateindex!(D, *, zero(T), 1, 2)
            @test iszero(D[1, 2])
            C = SparseMatrixCSC{T, Ti}(sparse([2, 1], [1, 3], T[3, 5], 2, 3))
            D[1, 1] = T(7)
            expected = Matrix(C)
            expected[1, 1] = T(7)
            @test Matrix(D + C) == expected
            @test Matrix(sum([D], C)) == expected
            E = SparseMatrixDict{T, Ti}(2, 3)
            E[2, 2] = T(11)
            expected[2, 2] = T(11)
            @test Matrix(sum([D, E], C)) == expected
            bad = SparseMatrixDict{T, Ti}(3, 2)
            @test_throws DimensionMismatch bad + C
            @test_throws DimensionMismatch sum([bad], C)
            bad[1, 1] = T(1)
            @test_throws DimensionMismatch bad + C
            @test_throws DimensionMismatch sum([D, bad], C)
            for mt in (false, true)
                A = if mt
                    GenericMTExtendableSparseMatrixCSC{SparseMatrixDict{T, Ti}, T, Ti}(3, 2, 2)
                else
                    GenericExtendableSparseMatrixCSC{SparseMatrixDict, T, Ti}(2, 3)
                end
                rawupdateindex!(A, +, T(3), 2, 1)
                @test sparse(A)[2, 1] == T(3)
                rawupdateindex!(A, +, T(5), 1, 3, mt ? 2 : 1)
                expected = T[0 0 5; 3 0 0]
                @test Matrix(sparse(A)) == expected
                rawupdateindex!(A, +, T(2), 1, 1)
                rawupdateindex!(A, +, T(4), 2, 1)
                expected[1, 1] = T(2)
                expected[2, 1] = T(7)
                @test Matrix(sparse(A)) == expected
                @test Matrix(sparse(A)) == expected
            end
        end
    end
end

test()

end
