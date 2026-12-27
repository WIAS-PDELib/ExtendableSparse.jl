module test_copymethods

using Test
using ExtendableSparse
using ExtendableSparse: AbstractExtendableSparseMatrixCSC
using ExtendableSparse: GenericExtendableSparseMatrixCSC, GenericMTExtendableSparseMatrixCSC
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict
using SparseArrays
using MultiFloats
using ForwardDiff

const Dual64 = ForwardDiff.Dual{Float64, Float64, 1}

function check_copy(A, expected)
    # Copy before materializing A, so wrappers still contain pending entries.
    B = copy(A)
    T = eltype(A)
    @test B !== A
    @test size(B) == size(A)
    @test eltype(B) == T
    @test Matrix(B) == expected
    @test Matrix(A) == expected
    if A isa Union{SparseMatrixLNK, SparseMatrixDILNKC}
        @test typeof(B) == typeof(A)
        @test B.colptr !== A.colptr
        @test B.rowval !== A.rowval
        @test B.nzval !== A.nzval
        if A isa SparseMatrixDILNKC
            @test B.colstart !== A.colstart
        end
    elseif A isa SparseMatrixCSC || A isa AbstractExtendableSparseMatrixCSC
        C = sparse(A)
        if B isa SparseMatrixCSC || B isa AbstractExtendableSparseMatrixCSC
            D = sparse(B)
            @test D.colptr !== C.colptr
            @test D.rowval !== C.rowval
            @test D.nzval !== C.nzval
            @test eltype(D.rowval) == eltype(C.rowval)
        end
    end
    if !isempty(A)
        B[1, 2] = T(7)
        @test A[1, 2] == expected[1, 2]
        A[3, 4] = T(9)
        @test B[3, 4] == expected[3, 4]
        B[4, 5] = T(11)
        @test iszero(A[4, 5])
        updateindex!(A, +, T(13), 2, 3)
        @test iszero(B[2, 3])
    end
    return nothing
end

function test()
    return @testset "Copy values, pending entries and independence" begin
        for T in (Float32, Float64, ComplexF64, Float64x2, Dual64), Ti in (Int32, Int)
            C = SparseMatrixCSC{T, Ti}(sparse([1, 3], [2, 4], T[2, 3], 4, 5))
            expected = Matrix(C)
            expected[2, 1] = T(4)
            A = copy(C)
            updateindex!(A, +, T(4), 2, 1)
            check_copy(A, expected)
            for Text in (SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict)
                A = Text(C)
                rawupdateindex!(A, +, T(4), 2, 1)
                check_copy(A, expected)
                A = GenericExtendableSparseMatrixCSC{Text, T, Ti}(copy(C))
                rawupdateindex!(A, +, T(4), 2, 1)
                check_copy(A, expected)
                for dims in ((0, 0), (0, 5), (4, 0))
                    check_copy(Text{T, Ti}(dims...), zeros(T, dims...))
                end
            end
            for Text in (SparseMatrixDILNKC, SparseMatrixDict)
                A = GenericMTExtendableSparseMatrixCSC{Text{T, Ti}, T, Ti}(5, 4, 2)
                for col in 1:size(C, 2)
                    for k in nzrange(C, col)
                        rawupdateindex!(A, +, C.nzval[k], C.rowval[k], col)
                    end
                end
                rawupdateindex!(A, +, T(4), 2, 1, 2)
                check_copy(A, expected)
            end
        end
    end
end

test()

end
