module test_sum

using Test
using SparseArrays
using ExtendableSparse
using ExtendableSparse: AbstractExtendableSparseMatrixCSC

function test()
    return @testset "Matrix sum dimensions and types" begin
        for (m, n) in ((4, 5), (0, 5), (4, 0), (0, 0))
            A = ExtendableSparseMatrix(m, n)
            B = ExtendableSparseMatrix(m, n)
            S = sum([A, B])
            @test size(S) == (m, n)
            @test S == spzeros(m, n)
            if m > 0 && n > 0
                A[1, 1] = 2.0
                B[1, 1] = 3.0
                S = sum([A, B])
                @test size(S) == (m, n)
                @test S == sparse([1], [1], [5.0], m, n)
            end
        end
        A = ExtendableSparseMatrix{Float32, Int32}(4, 5)
        B = ExtendableSparseMatrix{ComplexF64, Int64}(4, 5)
        A[1, 2] = 2
        B[1, 2] = 3 + im
        B[3, 4] = -1 + 2im
        S = sum(AbstractExtendableSparseMatrixCSC[A, B])
        @test size(S) == (4, 5)
        @test eltype(S) == ComplexF64
        @test eltype(S.rowval) == Int64
        @test S == sparse([1, 3], [2, 4], [5 + im, -1 + 2im], 4, 5)
        A = ExtendableSparseMatrix(4, 5)
        B = ExtendableSparseMatrix(4, 5)
        rawupdateindex!(A, +, 0.0, 2, 3)
        rawupdateindex!(B, +, 0.0, 2, 3)
        S = sum([A, B])
        @test size(S) == (4, 5)
        @test nnz(S) == 1
        @test iszero(S[2, 3])
        A = ExtendableSparseMatrix(4, 5)
        A[1, 1] = 2.0
        pipe = Pipe()
        S = redirect_stdout(pipe) do
            sum([A, A])
        end
        close(pipe.in)
        @test isempty(read(pipe, String))
        close(pipe)
        @test S == sparse([1], [1], [4.0], 4, 5)
        @test_throws DimensionMismatch sum([A, ExtendableSparseMatrix(5, 5)])
        @test_throws DimensionMismatch sum([A, ExtendableSparseMatrix(4, 6)])
        @test_throws ArgumentError sum(ExtendableSparseMatrix{Float64, Int}[])
    end
end

test()

end
