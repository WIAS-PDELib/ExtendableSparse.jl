module test_extension_safety

using Test
using SparseArrays
using ExtendableSparse
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict

function state(A)
    if A isa SparseMatrixDict
        return copy(A.values)
    end
    return (
        A.nnz, A.nentries, copy(A.colptr), copy(A.rowval), copy(A.nzval),
        A isa SparseMatrixDILNKC ? copy(A.colstart) : nothing,
    )
end

function test()
    return @testset "Extension bounds, capacity and failure atomicity" begin
        for (Text, Ti) in ((SparseMatrixLNK, Int8), (SparseMatrixDILNKC, Int8), (SparseMatrixDict, Int32))
            A = Text{Float64, Ti}(2, 2)
            for (i, j) in ((0, 1), (3, 1), (1, 0), (1, 3))
                before = state(A)
                @test_throws BoundsError A[i, j]
                @test_throws BoundsError setindex!(A, 1.0, i, j)
                @test_throws BoundsError updateindex!(A, +, 1.0, i, j)
                @test_throws BoundsError rawupdateindex!(A, +, 0.0, i, j)
                @test isequal(state(A), before)
            end
            before = state(A)
            @test_throws InexactError setindex!(A, 1 + im, 1, 1)
            @test isequal(state(A), before)
            badop = (a, b) -> error("expected operation failure")
            for update in (updateindex!, rawupdateindex!)
                @test_throws ErrorException update(A, badop, 1.0, 1, 1)
                @test isequal(state(A), before)
            end
            A[1, 1] = 1.0
            before = state(A)
            @test_throws InexactError setindex!(A, 1 + im, 2, 1)
            @test isequal(state(A), before)
            @test_throws ErrorException rawupdateindex!(A, badop, 1.0, 2, 1)
            @test isequal(state(A), before)
            @test A[1, 1] == 1.0
            for dims in ((0, 2), (2, 0))
                Z = Text{Float64, Ti}(dims...)
                @test_throws BoundsError rawupdateindex!(Z, +, 0.0, 1, 1)
                @test nnz(Z) == 0
            end
            @test_throws ArgumentError Text{Float64, Ti}(-1, 2)
            @test_throws ArgumentError Text{Float64, Ti}(2, -1)
        end
        L = SparseMatrixLNK{Float64, Int8}(2, 114)
        for j in 1:13
            L[1, j] = 1.0
            L[2, j] = 1.0
        end
        L[1, 14] = 1.0
        @test L.nentries == 127
        @test nnz(L) == 27
        before = state(L)
        @test_throws OverflowError setindex!(L, 1.0, 2, 14)
        @test isequal(state(L), before)
        @test_throws OverflowError updateindex!(L, +, 1.0, 2, 14)
        @test isequal(state(L), before)
        @test_throws OverflowError rawupdateindex!(L, +, 0.0, 2, 14)
        @test isequal(state(L), before)
        L[1, 15] = 2.0
        @test L[1, 15] == 2.0
        updateindex!(L, +, 1.0, 1, 1)
        @test L[1, 1] == 2.0
        D = SparseMatrixDILNKC{Float64, Int8}(127, 2)
        # Boundary fixture, not repeated test cases: Int8 must exhaust all slots.
        for i in 1:127
            D[i, 1] = 1.0
        end
        before = state(D)
        @test_throws OverflowError setindex!(D, 2.0, 1, 2)
        @test isequal(state(D), before)
        @test !haskey(D.colstart, Int8(2))
        updateindex!(D, +, 1.0, 1, 1)
        @test D[1, 1] == 2.0
        @test_throws InexactError SparseMatrixLNK{Float64, Int8}(128, 1)
        @test_throws InexactError SparseMatrixDILNKC{Float64, Int8}(1, 128)
    end
end

test()

end
