module test_dirichlet_missing

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse

function test()
    return @testset "Dirichlet missing diagonals and validation" begin
        for (T, Ti) in ((Float32, Int32), (Float64, Int), (ComplexF64, Int32))
            A = SparseMatrixCSC{T, Ti}(sparse([1, 2, 3], [2, 1, 3], T[2, 3, 4], 3, 3))
            original = copy(A)
            for marker in ([true, false, false], [1, 0, 1], trues(3), falses(3))
                expected = Matrix(A)
                for i in 1:3
                    if !iszero(marker[i])
                        expected[i, :] .= zero(T)
                        expected[:, i] .= zero(T)
                        expected[i, i] = one(T)
                    end
                end
                B = eliminate_dirichlet(A, marker)
                @test Matrix(B) == expected
                @test A == original
                @test A.colptr == original.colptr
                @test A.rowval == original.rowval
                C = copy(A)
                @test eliminate_dirichlet!(C, marker) === C
                @test Matrix(C) == expected
                before = copy(C)
                eliminate_dirichlet!(C, marker)
                @test C == before
                @test eltype(C.rowval) == Ti
                ext = ExtendableSparseMatrix(copy(A))
                @test Matrix(eliminate_dirichlet(ext, marker)) == expected
                @test Matrix(eliminate_dirichlet!(ext, marker)) == expected
            end
            B = eliminate_dirichlet(A, [true, false, false])
            @test B.colptr !== A.colptr
            @test B.rowval !== A.rowval
            D = SparseMatrixCSC{T, Ti}(spdiagm(0 => T[2, 3, 4]))
            B = eliminate_dirichlet(D, [true, false, true])
            @test B.colptr === D.colptr
            @test B.rowval === D.rowval
            @test B.nzval !== D.nzval
            @test D[1, 1] == T(2)
            for marker in (Bool[true, false], trues(4))
                @test_throws DimensionMismatch eliminate_dirichlet!(A, marker)
                @test_throws DimensionMismatch eliminate_dirichlet(A, marker)
                @test A == original
            end
        end
        @test_throws DimensionMismatch eliminate_dirichlet!(spzeros(2, 3), falses(3))
        @test_throws DimensionMismatch eliminate_dirichlet(spzeros(2, 3), falses(3))
        @test size(eliminate_dirichlet(spzeros(0, 0), Bool[])) == (0, 0)
    end
end

test()

end
