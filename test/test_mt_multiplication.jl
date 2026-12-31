module test_mt_multiplication

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: partitioning!

function mtmatrix(A)
    m, n = size(A)
    # The existing MT constructor reverses dimensions (review item #20).
    ext = MTExtendableSparseMatrixCSC{eltype(A), Int}(n, m)
    for j in 1:n, i in 1:m
        iszero(A[i, j]) || rawupdateindex!(ext, +, A[i, j], i, j)
    end
    return ext
end

function test()
    return @testset "MT multiplication dimensions and numeric types" begin
        for A in ([0.5 0.0; 0.0 2.0], [1.0 2.0 0.0; 0.0 3.0 4.0], [1.0 0.0; 0.0 2.0; 3.0 4.0])
            ext = mtmatrix(A)
            m, n = size(A)
            for x in (collect(1:n), Float32.(1:n), ComplexF64.(1:n), trues(n))
                expected = A * x
                @test ext * x ≈ expected
                @test eltype(ext * x) == eltype(expected)
                r = zeros(eltype(expected), m)
                @test mul!(r, ext, x) ≈ expected
                fill!(r, 3)
                @test mul!(r, ext, x, 2, -1) ≈ 2 * expected .- 3
                fill!(r, NaN)
                @test mul!(r, ext, x, 1, 0) ≈ expected
                @test mul!(r, ext, x, 0, 0) == zeros(m)
            end
            X = reshape(Float64.(1:(3 * n)), n, 3)
            R = zeros(m, 3)
            @test ext * X ≈ A * X
            @test mul!(R, ext, X) ≈ A * X
            fill!(R, 3)
            @test mul!(R, ext, X, 2, -1) ≈ 2 * A * X .- 3
            r = fill(7.0, m)
            @test_throws DimensionMismatch mul!(r, ext, ones(n + 1))
            @test r == fill(7.0, m)
            @test_throws DimensionMismatch mul!(zeros(m - 1), ext, ones(n))
            @test_throws DimensionMismatch mul!(zeros(m + 1), ext, ones(n))
            @test_throws DimensionMismatch mul!(zeros(m, 2), ext, X)
            @test_throws DimensionMismatch mul!(zeros(m, 3), ext, ones(n + 1, 3))
        end
        A = Bool[1 1; 0 1]
        ext = mtmatrix(A)
        @test ext * trues(2) == [2, 1]
        @test eltype(ext * trues(2)) == Int
        ext = mtmatrix([1.0 0.0; 0.0 2.0])
        partitioning!(ext, [1, 3], [1, 2, 3])
        @test ext * [2.0, 3.0] == [2.0, 6.0]
        @test mul!(zeros(2), ext, [2.0, 3.0], 2, 0) == [4.0, 12.0]
        @test mul!(spzeros(2, 2), ext, Diagonal([2.0, 3.0]), 2, 0) ≈ [4.0 0.0; 0.0 12.0]
    end
end

test()

end
