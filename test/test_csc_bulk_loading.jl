module test_csc_bulk_loading

using Test
using SparseArrays
using SparseArrays: getcolptr, getrowval, getnzval
using StaticArrays
using MultiFloats
using ForwardDiff
using ExtendableSparse
using ExtendableSparse: SparseMatrixLNK, SparseMatrixDILNKC

const Dual64 = ForwardDiff.Dual{Nothing, Float64, 1}
buffers(C) = (getcolptr(C), getrowval(C), getnzval(C))
snapshot(C) = map(copy, buffers(C))

function fixture(::Type{T}, ::Type{Ti}) where {T, Ti}
    values = T[zero(T), 2one(T), 3one(T), 4one(T), zero(T), 5one(T)]
    if T == Dual64
        values[2] = ForwardDiff.Dual{Nothing}(2.0, 1.0)
    end
    return SparseMatrixCSC(
        6, 5, Ti[1, 4, 4, 6, 6, 7], Ti[1, 3, 6, 2, 5, 4], values
    )
end

function check_conversion(Backend, C)
    before = snapshot(C)
    stop = getcolptr(C)[end] - 1
    expected = dropzeros!(
        SparseMatrixCSC(
            size(C)..., copy(getcolptr(C)), copy(getrowval(C)[1:stop]),
            copy(getnzval(C)[1:stop]),
        ),
    )
    L = Backend(C)
    result = SparseMatrixCSC(L)
    @test size(L) == size(C)
    @test eltype(L) == eltype(C)
    @test eltype(L.rowval) == eltype(getrowval(C))
    @test nnz(L) == nnz(expected)
    @test isequal(buffers(result), buffers(expected))
    @test all(t -> t[1] !== t[2], zip((L.colptr, L.rowval, L.nzval), buffers(C)))
    @test isequal(buffers(C), before)
    nonempty = count(j -> !isempty(nzrange(expected, j)), 1:size(C, 2))
    entries = Backend == SparseMatrixLNK ? size(C, 2) + nnz(expected) - nonempty : nnz(expected)
    @test L.nentries == entries
    @test length(L.colptr) == length(L.rowval) == length(L.nzval) >= entries
    return L
end

function check_updates(L, C)
    T = eltype(C)
    before = snapshot(C)
    count = nnz(L)
    expected = Matrix(dropzeros!(copy(C)))
    updateindex!(L, +, one(T), 3, 1)
    expected[3, 1] += one(T)
    L[1, 1] = zero(T)
    @test nnz(L) == count
    rawupdateindex!(L, +, zero(T), 1, 1)
    @test nnz(L) == count + 1
    result = SparseMatrixCSC(L)
    head = first(nzrange(result, 1))
    @test getrowval(result)[head] == 1 && iszero(getnzval(result)[head])
    L[2, 2] = one(T) # Fill an empty column head.
    L[4, 1] = -one(T) # Append an out-of-order row after bulk loading.
    L[3, 1] = zero(T) # Existing stored entries are not removed by assignment.
    expected[2, 2], expected[4, 1], expected[3, 1] = one(T), -one(T), zero(T)
    @test nnz(L) == count + 3
    @test Matrix(L) == expected
    @test isequal(buffers(C), before)
    return nothing
end

function incremental(Backend, C)
    T, Ti = eltype(C), eltype(getrowval(C))
    L = Backend{T, Ti}(size(C)...)
    for j in 1:size(C, 2), k in nzrange(C, j)
        L[getrowval(C)[k], j] = getnzval(C)[k]
    end
    return L
end

function head_capacity_fixture(n)
    pointers = fill(Int8(28), n + 1)
    for j in 1:14
        pointers[j] = 2j - 1
    end
    rows = vcat(repeat(Int8[1, 2], 13), Int8[1])
    return SparseMatrixCSC(2, n, pointers, rows, ones(27))
end

function test()
    return @testset "CSC linked-list bulk loading" begin
        # Twelve representative backend/value/index combinations.
        for Backend in (SparseMatrixLNK, SparseMatrixDILNKC),
                (T, Ti) in (
                    (Float32, Int32), (Float64, Int), (ComplexF64, UInt16),
                    (SMatrix{2, 2, Float64, 4}, Int32), (Float64x2, Int), (Dual64, Int16),
                )
            C = fixture(T, Ti)
            check_updates(check_conversion(Backend, C), C)
        end

        for Backend in (SparseMatrixLNK, SparseMatrixDILNKC),
                dims in ((0, 0), (0, 5), (4, 0), (3, 5))
            check_conversion(Backend, spzeros(Float64, Int32, dims...))
        end

        @testset "Long, skewed and wide columns" begin
            long = sparse(collect(1:18), ones(Int, 18), ones(18), 20, 1)
            skewed = sparse(vcat(collect(1:18), [2, 4]), vcat(ones(Int, 18), [3, 5]), ones(20), 20, 6)
            wide = sparse([1, 3], [2, 6], [1.0, 2.0], 3, 6)
            for Backend in (SparseMatrixLNK, SparseMatrixDILNKC), C in (long, skewed, wide)
                L = check_conversion(Backend, C)
                L[20 <= size(C, 1) ? 20 : 2, 1] = 3.0
                @test L[size(C, 1) == 3 ? 2 : 20, 1] == 3.0
            end
        end

        @testset "Zeros, special values and spare buffers" begin
            zeros_only = SparseMatrixCSC(3, 5, [1, 3, 3, 4, 4, 4], [1, 3, 2], zeros(3))
            special = SparseMatrixCSC(3, 1, [1, 4], [1, 2, 3], [NaN, Inf, -0.0])
            spare = SparseMatrixCSC(3, 2, [1, 2, 2], [1], [2.0])
            resize!(getrowval(spare), 2)
            resize!(getnzval(spare), 2)
            getrowval(spare)[2] = 99
            getnzval(spare)[2] = 7.0
            derivative = SparseMatrixCSC(
                1, 1, [1, 2], [1], [ForwardDiff.Dual{Nothing}(0.0, 1.0)]
            )
            for Backend in (SparseMatrixLNK, SparseMatrixDILNKC),
                    C in (zeros_only, special, spare, derivative)
                check_conversion(Backend, C)
            end
        end

        @testset "Noncanonical compatibility fallback" begin
            unsorted = SparseMatrixCSC(3, 1, [1, 4], [1, 2, 3], [1.0, 2.0, 3.0])
            getrowval(unsorted) .= [3, 1, 2]
            duplicate = SparseMatrixCSC(3, 1, [1, 4], [1, 2, 3], [3.0, 0.0, 4.0])
            getrowval(duplicate) .= [1, 1, 2]
            for Backend in (SparseMatrixLNK, SparseMatrixDILNKC), C in (unsorted, duplicate)
                before = snapshot(C)
                expected = SparseMatrixCSC(incremental(Backend, C))
                result = SparseMatrixCSC(Backend(C))
                @test isequal(buffers(result), buffers(expected))
                @test nnz(result) == nnz(expected)
                @test isequal(buffers(C), before)
            end
        end

        @testset "Index capacity" begin
            C = head_capacity_fixture(114)
            L = SparseMatrixLNK(C)
            @test L.nentries == typemax(Int8)
            @test nnz(L) == 27
            @test_throws OverflowError setindex!(L, 1.0, 2, 14)
            L[1, 15] = 2.0
            @test L[1, 15] == 2.0
            C = head_capacity_fixture(115)
            before = snapshot(C)
            @test_throws OverflowError SparseMatrixLNK(C)
            @test isequal(buffers(C), before)
            # Boundary data, not repeated test cases: 126 entries fill all
            # representable CSC slots while leaving one linked-list slot free.
            C = SparseMatrixCSC(127, 2, Int8[1, 127, 127], Int8.(1:126), ones(126))
            D = SparseMatrixDILNKC(C)
            @test D.nentries == 126
            D[127, 1] = 2.0
            @test D.nentries == typemax(Int8)
            @test D[127, 1] == 2.0
            @test_throws OverflowError setindex!(D, 3.0, 1, 2)
            @test nnz(D) == 127 && !haskey(D.colstart, Int8(2))
        end

        @testset "Malformed input" begin
            for Backend in (SparseMatrixLNK, SparseMatrixDILNKC), kind in 1:6
                C = fixture(Float64, Int)
                exception = ArgumentError
                if kind == 1
                    getcolptr(C)[1] = 0
                elseif kind == 2
                    getcolptr(C)[3] = 2
                elseif kind == 3
                    getcolptr(C)[end] = 100
                elseif kind == 4
                    resize!(getnzval(C), 2)
                elseif kind == 5
                    getrowval(C)[1] = 0 # Invalid even for a stored zero.
                    exception = BoundsError
                else
                    resize!(getcolptr(C), 2)
                end
                before = snapshot(C)
                @test_throws exception Backend(C)
                @test isequal(buffers(C), before)
            end
        end
    end
end

test()

end
