module test_partition_validation

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: partitioning!, BlockPreconditioner, JacobiPreconditioner

function test()
    return @testset "Partition validation and ownership" begin
        A = MTExtendableSparseMatrixCSC(4, 4, 2)
        for i in 1:4
            rawupdateindex!(A, +, Float64(i), i, i)
        end
        cp, pn = [1, 3], [1, 3, 5]
        @test partitioning!(A, cp, pn; check = true) === A
        @test A * ones(4) == collect(1.0:4.0)
        cp[1] = 0
        pn[1] = 0
        @test A.colparts == [1, 3]
        @test A.partnodes == [1, 3, 5]
        B = similar(A)
        @test B.colparts !== A.colparts
        @test B.partnodes !== A.partnodes
        for (cp, pn) in (
                (Int[], [1, 5]), ([1, 2], Int[]), ([0, 2], [1, 5]),
                ([1, 3], [1, 5]), ([1, 2], [1, 4]), ([1, 2], [0, 5]),
                ([1, 3], [1, 6, 5]), ([1, 3, 2, 3], [1, 3, 5]),
            )
            @test_throws ArgumentError partitioning!(A, cp, pn)
            @test A.colparts == [1, 3]
            @test A.partnodes == [1, 3, 5]
        end
        A.partnodes[end] = 4
        r = fill(9.0, 4)
        @test_throws ArgumentError mul!(r, A, ones(4))
        @test r == fill(9.0, 4)
        A.partnodes[end] = 5
        rawupdateindex!(A, +, 1.0, 1, 3)
        @test_throws ArgumentError partitioning!(A, [1, 3], [1, 3, 5]; check = true)
        @test partitioning!(A, [1, 2, 3], [1, 3, 5]; check = true) === A
        @test A * ones(4) == [2.0, 2.0, 3.0, 4.0]
        for update in (rawupdateindex!, updateindex!)
            @test_throws BoundsError update(A, +, 10.0, 1, 1, 0)
            @test_throws BoundsError update(A, +, 10.0, 1, 1, 3)
            @test A[1, 1] == 1.0
        end
        @test_throws ArgumentError MTExtendableSparseMatrixCSC(2, 2, 0)
        @test_throws ArgumentError reset!(A, 0)
        @test size(A) == (4, 4)
        C = spdiagm(0 => collect(1.0:4.0))
        for parts in ([[1, 2], [2, 4]], [[0, 2], [3, 4]], [[1, 2], [3, 5]], [[1.0, 2.0], [3.0, 4.0]])
            @test_throws ArgumentError BlockPreconditioner(C; partitioning = parts, factorizations = JacobiPreconditioner)
        end
        @test_throws DimensionMismatch BlockPreconditioner(C; partitioning = [[1, 2]], factorizations = JacobiPreconditioner)
        @test_throws DimensionMismatch BlockPreconditioner(spzeros(2, 3); factorizations = JacobiPreconditioner)
        @test_throws DimensionMismatch BlockPreconditioner(C; partitioning = [1:2, 3:4], factorizations = [JacobiPreconditioner])
        parts = [[1, 2], [3, 4]]
        P = BlockPreconditioner(C; partitioning = parts, factorizations = JacobiPreconditioner)
        parts[1][1] = 4
        @test P.partitioning[1] == [1, 2]
        @test ldiv!(P, ones(4)) ≈ 1.0 ./ collect(1:4)
        @test_throws DimensionMismatch ldiv!(P, ones(3))
        @test_throws DimensionMismatch ldiv!(zeros(3), P, ones(4))
        @test partitioning!(MTExtendableSparseMatrixCSC(0, 0), [1, 2], [1, 1]; check = true) isa MTExtendableSparseMatrixCSC
    end
end

test()

end
