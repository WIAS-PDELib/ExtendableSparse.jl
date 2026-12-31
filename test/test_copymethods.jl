module test_copymethods

using Test
using ExtendableSparse
using ExtendableSparse: AbstractExtendableSparseMatrixCSC, AbstractSparseMatrixExtension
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

function copy_fixture(Backend, C::SparseMatrixCSC{T, Ti}) where {T, Ti}
    if Backend == SparseMatrixCSC
        return copy(C)
    elseif Backend <: AbstractSparseMatrixExtension
        return Backend(C)
    elseif Backend <: GenericExtendableSparseMatrixCSC
        return Backend{T, Ti}(copy(C))
    end
    A = Backend{T, Ti}(size(C, 2), size(C, 1), 2)
    for (i, j, v) in zip(findnz(C)...)
        rawupdateindex!(A, +, v, i, j)
    end
    return A
end

function test()
    return @testset "Copy values, pending entries and independence" begin
        backends = (
            SparseMatrixCSC, SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict,
            GenericExtendableSparseMatrixCSC{SparseMatrixLNK},
            GenericExtendableSparseMatrixCSC{SparseMatrixDILNKC},
            GenericExtendableSparseMatrixCSC{SparseMatrixDict},
            GenericMTExtendableSparseMatrixCSC{SparseMatrixDILNKC},
            GenericMTExtendableSparseMatrixCSC{SparseMatrixDict},
        )
        alternate_types = (Float32, ComplexF64, Float64x2, Dual64, Dual64, Float64x2, ComplexF64, Float32, Dual64)
        # All nine storage paths, each with one standard and one generic-number
        # case: 18 cases rather than the full value/index/backend product.
        for (i, Backend) in enumerate(backends),
                (T, Ti) in ((Float64, Int), (alternate_types[i], Int32))
            C = SparseMatrixCSC{T, Ti}(sparse([1, 3], [2, 4], T[2, 3], 4, 5))
            expected = Matrix(C)
            expected[2, 1] = T(4)
            A = copy_fixture(Backend, C)
            if A isa GenericMTExtendableSparseMatrixCSC
                rawupdateindex!(A, +, T(4), 2, 1, 2)
            else
                updateindex!(A, +, T(4), 2, 1)
            end
            check_copy(A, expected)
        end
        for Text in (SparseMatrixLNK, SparseMatrixDILNKC, SparseMatrixDict),
                dims in ((0, 0), (0, 5), (4, 0))
            check_copy(Text{Float64, Int32}(dims...), zeros(dims...))
        end
    end
end

test()

end
