module test_mt_flush

using Test
using LinearAlgebra
using SparseArrays
using StaticArrays
using ExtendableSparse
using ExtendableSparse: AbstractSparseMatrixExtension, GenericMTExtendableSparseMatrixCSC
using ExtendableSparse: SparseMatrixDILNKC, SparseMatrixDict, partitioning!

storage(A::SparseMatrixDILNKC) = (A.colptr, A.rowval, A.nzval, A.colstart)
storage(A::SparseMatrixDict) = (A.values,)
capacity(A::SparseMatrixDILNKC) = length.((A.colptr, A.rowval, A.nzval))
capacity(A::SparseMatrixDict) = ()

function checkstorage(A, extensions, buffers)
    @test all(t -> t[1] === t[2], zip(A.xmatrices, extensions))
    @test all(zip(A.xmatrices, buffers)) do (x, arrays)
        all(t -> t[1] === t[2], zip(storage(x), arrays))
    end
    return nothing
end

# An external backend need not implement reset! to support MT flush.
struct ConstructorOnlyExtension{Tv, Ti} <: AbstractSparseMatrixExtension{Tv, Ti}
    data::SparseMatrixDILNKC{Tv, Ti}
end

ConstructorOnlyExtension{Tv, Ti}(m, n) where {Tv, Ti} =
    ConstructorOnlyExtension(SparseMatrixDILNKC{Tv, Ti}(m, n))
Base.size(A::ConstructorOnlyExtension) = size(A.data)
SparseArrays.nnz(A::ConstructorOnlyExtension) = nnz(A.data)
ExtendableSparse.rawupdateindex!(A::ConstructorOnlyExtension, op, v, i, j) =
    rawupdateindex!(A.data, op, v, i, j)
Base.sum(xs::Vector{ConstructorOnlyExtension{Tv, Ti}}, A::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti} =
    sum([x.data for x in xs], A)

function test()
    return @testset "MT flush storage reuse" begin
        # Eight representative cases, each with two assembly/flush cycles.
        Block = SMatrix{2, 2, Float64, 4}
        for (Backend, T, Ti, p) in (
                (SparseMatrixDILNKC, Float64, Int, 1),
                (SparseMatrixDILNKC, Float32, Int32, 3),
                (SparseMatrixDILNKC, ComplexF64, Int, 3),
                (SparseMatrixDILNKC, Block, Int32, 1),
                (SparseMatrixDict, Float64, Int, 3),
                (SparseMatrixDict, Float32, Int32, 1),
                (SparseMatrixDict, ComplexF64, Int32, 3),
                (SparseMatrixDict, Block, Int, 3),
            )
            # The existing MT constructor reverses dimensions (item #20).
            A = GenericMTExtendableSparseMatrixCSC{Backend{T, Ti}, T, Ti}(5, 16, p)
            xs = A.xmatrices
            extensions = copy(xs)
            buffers = storage.(xs)
            csc = A.cscmatrix
            cp, pn = A.colparts, A.partnodes
            @test flush!(A) === A
            @test sparse(A) === csc
            @test A.xmatrices === xs
            checkstorage(A, extensions, buffers)
            expected = spzeros(T, Ti, 16, 5)
            for cycle in 1:2
                for part in 1:p
                    for row in 1:12
                        value = row * one(T)
                        rawupdateindex!(A, +, value, row, cycle, part)
                        expected[row, cycle] += value
                    end
                    # Reuse an old column head for a newly inserted row.
                    rawupdateindex!(A, +, one(T), 12 + cycle, 1, part)
                    expected[12 + cycle, 1] += one(T)
                end
                # Stored zeros, including cross-partition cancellation, survive.
                rawupdateindex!(A, +, zero(T), 16, 5, p)
                rawupdateindex!(A, +, one(T), 15, 4, 1)
                rawupdateindex!(A, +, -one(T), 15, 4, p)
                lengths = capacity.(xs)
                @test nnznew(A) > 0
                @test flush!(A) === A
                @test A.cscmatrix == expected
                @test nnz(A) == 12 * cycle + cycle + 2
                @test nnznew(A) == 0
                @test eltype(A.cscmatrix) == T
                @test eltype(A.cscmatrix.rowval) == Ti
                @test size(A) == (16, 5)
                @test A.xmatrices === xs
                @test A.colparts === cp
                @test A.partnodes === pn
                checkstorage(A, extensions, buffers)
                @test capacity.(xs) == lengths
                @test all(x -> isempty(last(storage(x))), xs)
                @test all(iszero ∘ nnz, xs)
                csc = A.cscmatrix
                @test flush!(A) === A
                @test sparse(A) === csc
                @test nnz(A) == nnz(csc)
                @test nonzeros(A) === nonzeros(csc)
                @test A.xmatrices === xs
                checkstorage(A, extensions, buffers)
            end
        end
        for (m, n) in ((0, 0), (0, 5), (4, 0)), p in (1, 4)
            A = MTExtendableSparseMatrixCSC(n, m, p)
            xs, csc = A.xmatrices, A.cscmatrix
            @test flush!(A) === A
            @test A.xmatrices === xs
            @test sparse(A) === csc
            @test size(A) == (m, n)
        end
        @testset "Clean reads and multiplication" begin
            A = MTExtendableSparseMatrixCSC(6, 6, 3)
            for i in 1:6
                rawupdateindex!(A, +, Float64(i), i, i, mod1(i, 3))
            end
            partitioning!(A, [1, 4], [1, 3, 5, 7]; check = true)
            xs = A.xmatrices
            extensions, buffers = copy(xs), storage.(xs)
            csc = A.cscmatrix
            x, y = ones(6), zeros(6)
            for _ in 1:3
                @test mul!(y, A, x) == collect(1.0:6.0)
                @test sparse(A) === csc
                @test A.xmatrices === xs
                checkstorage(A, extensions, buffers)
            end
            rawupdateindex!(A, +, 3.0, 2, 2, 2)
            @test nnznew(A) == 0
            @test mul!(y, A, x) == [1, 5, 3, 4, 5, 6]
            @test A.cscmatrix === csc
            rawupdateindex!(A, +, 10.0, 1, 2, 2)
            @test nnznew(A) == 1
            @test mul!(y, A, x) == [11, 5, 3, 4, 5, 6]
            @test nnznew(A) == 0
            @test A.cscmatrix !== csc
            @test A.xmatrices === xs
            checkstorage(A, extensions, buffers)
        end
        @testset "Constructor-only backend fallback" begin
            A = GenericMTExtendableSparseMatrixCSC{ConstructorOnlyExtension{Float64, Int}, Float64, Int}(5, 5, 3)
            xs, old = A.xmatrices, copy(A.xmatrices)
            @test !hasmethod(reset!, Tuple{typeof(xs[2])})
            @test flush!(A) === A
            @test A.xmatrices === xs
            @test all(t -> t[1] === t[2], zip(xs, old))
            for cycle in 1:3
                rawupdateindex!(A, +, 2.0, cycle, 4, 2)
                @test flush!(A) === A
                @test A[cycle, 4] == 2.0
                @test A.xmatrices === xs
                @test xs[1] === old[1]
                @test xs[2] !== old[2]
                @test xs[3] === old[3]
                @test all(iszero ∘ nnz, xs)
                old = copy(xs)
            end
        end
    end
end

test()

end
