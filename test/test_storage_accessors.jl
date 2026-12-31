module test_storage_accessors

using Test
using SparseArrays
using ExtendableSparse

function test_accessors(A)
    # Accessors must flush pending entries and return aliases of the CSC storage.
    cp = SparseArrays.getcolptr(A)
    rv = SparseArrays.getrowval(A)
    nz = SparseArrays.getnzval(A)
    B = sparse(A)
    @test cp == SparseArrays.getcolptr(B)
    @test rv == SparseArrays.getrowval(B)
    @test nz == SparseArrays.getnzval(B)
    @test cp === SparseArrays.getcolptr(B)
    @test rv === SparseArrays.getrowval(B)
    @test nz === SparseArrays.getnzval(B)
    @test eltype(cp) == SparseArrays.indtype(A)
    @test eltype(rv) == SparseArrays.indtype(A)
    @test eltype(nz) == eltype(A)
    @test SparseArrays.rowvals(A) === rv
    @test SparseArrays.nonzeros(A) === nz
    @test A == B
    @test copy(A) == B

    C = copy(B)
    nz[1] += 2
    C.nzval[1] += 2
    @test sparse(A) == C
    return A
end

function test()
    return @testset "Storage accessors" begin
        A = ExtendableSparseMatrix{Float32, Int32}(4, 4)
        A[2, 1] = 5.0f0
        A[4, 3] = 7.0f0
        test_accessors(A)

        Am = MTExtendableSparseMatrixCSC{Float32, Int32}(4, 4, 2)
        rawupdateindex!(Am, +, 5.0f0, 2, 1, 1)
        rawupdateindex!(Am, +, 7.0f0, 4, 3, 2)
        test_accessors(Am)
    end
end

test()

end
