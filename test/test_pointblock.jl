module test_pointblock

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: pointblock, ILUZeroPreconBuilder

function expand(B, ::Type{T}, blocksize) where {T}
    m, n = size(B)
    A = zeros(T, m * blocksize, n * blocksize)
    for j in 1:n, i in 1:m
        rows = ((i - 1) * blocksize + 1):(i * blocksize)
        cols = ((j - 1) * blocksize + 1):(j * blocksize)
        A[rows, cols] .= B[i, j]
    end
    return A
end

function test()
    return @testset "Nonsymmetric point-block conversion" begin
        reference = [4.0 1.0 0.5 0.0; 2.0 5.0 0.0 0.25; 0.125 0.0 6.0 1.5; 0.0 0.75 0.5 7.0]
        for T in (Float32, Float64, ComplexF64), blocksize in (1, 2, 4)
            A = T.(reference)
            if T <: Complex
                A[1, 2] += 0.5im
            end
            for input in (sparse(A), ExtendableSparseMatrix(sparse(A)))
                B = pointblock(input, blocksize)
                @test expand(B, T, blocksize) ≈ A
                @test size(B) == (4 ÷ blocksize, 4 ÷ blocksize)
            end
        end
        A = sparse(reference)
        b = [1.0, 2.0, 3.0, 4.0]
        for blocksize in (2, 4)
            p, _ = ILUZeroPreconBuilder(; blocksize)(A, nothing)
            @test ldiv!(similar(b), p, b) ≈ A \ b
        end
        @test size(pointblock(spzeros(0, 0), 2)) == (0, 0)
        @test_throws DimensionMismatch pointblock(spzeros(2, 3), 1)
        @test_throws ArgumentError pointblock(spzeros(4, 4), 0)
        @test_throws ArgumentError pointblock(spzeros(4, 4), -2)
        @test_throws ArgumentError pointblock(spzeros(4, 4), 1.5)
        @test_throws ArgumentError pointblock(spzeros(3, 3), 2)
    end
end

test()

end
