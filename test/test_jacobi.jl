module test_jacobi

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: JacobiPreconditioner

function test()
    return @testset "Jacobi construction and dimensions" begin
        for blocksize in (1, 2, 4)
            diagonal = repeat(Float64.(2:257); inner = blocksize)
            A = spdiagm(0 => diagonal)
            p = JacobiPreconditioner(A; blocksize)
            for i in eachindex(p.invdiag)
                expected = inv(Float64(i + 1))
                if blocksize == 1
                    @test p.invdiag[i] ≈ expected
                else
                    @test Matrix(p.invdiag[i]) ≈ expected * Matrix{Float64}(I, blocksize, blocksize)
                end
            end
            v = Float64.(1:length(diagonal))
            u = similar(v)
            @test ldiv!(u, p, v) ≈ v ./ diagonal
            @test ldiv!(p, copy(v)) ≈ v ./ diagonal
            @test_throws DimensionMismatch ldiv!(zeros(length(v) - 1), p, v)
            @test_throws DimensionMismatch ldiv!(zeros(length(v) + 1), p, v)
            @test_throws DimensionMismatch ldiv!(u, p, v[1:(end - 1)])
        end
        @test_throws DimensionMismatch JacobiPreconditioner(spzeros(2, 3))
        @test_throws ArgumentError JacobiPreconditioner(spzeros(4, 4); blocksize = 0)
        @test_throws ArgumentError JacobiPreconditioner(spzeros(4, 4); blocksize = -2)
        @test_throws ArgumentError JacobiPreconditioner(spzeros(4, 4); blocksize = 1.5)
        @test_throws ArgumentError JacobiPreconditioner(spzeros(3, 3); blocksize = 2)
    end
end

test()

end
