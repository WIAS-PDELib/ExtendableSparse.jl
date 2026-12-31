"""
    $(TYPEDEF)


Extendable sparse matrix parametrized by sparse matrix extension allowing multithreaded assembly and
parallel matrix-vector multiplication.

Fields:
- `cscmatrix`: a SparseMatrixCSC  containing existing matrix entries
- `xmatrices`: vector of instances of [`AbstractSparseMatrixExtension`](@ref) used to collect new entries
- `colparts`: vector describing colors of the partitions of the unknowns
- `partnodes`: vector describing partition of the unknowns

It is assumed that the set of unknowns is partitioned, and the partitioning is colored in such a way that
several partitions of the same color can be handled by different threads, both during matrix assembly (which
in general would use a partition of e.g. finite elements compatible to the partitioning of the nodes) and during
matrix-vector multiplication. This approach is compatible with the current choice of the standard Julia
sparse  ecosystem which prefers compressed column storage (CSC) over compressed row storage (CSR).

Updates to existing CSC entries are not atomic: concurrent assembly must use a
conflict-free schedule. Distinct extension partition IDs only separate new-entry
storage; they do not protect existing entries.

"""
mutable struct GenericMTExtendableSparseMatrixCSC{Tm <: AbstractSparseMatrixExtension, Tv, Ti <: Integer} <: AbstractExtendableSparseMatrixCSC{Tv, Ti}
    cscmatrix::SparseMatrixCSC{Tv, Ti}
    xmatrices::Vector{Tm}
    colparts::Vector{Ti}
    partnodes::Vector{Ti}
end

function GenericMTExtendableSparseMatrixCSC{Tm, Tv, Ti}(n, m, p::Integer = 1) where {Tm <: AbstractSparseMatrixExtension, Tv, Ti}
    p > 0 || throw(ArgumentError("the number of extension partitions must be positive"))
    return GenericMTExtendableSparseMatrixCSC(
        spzeros(Tv, Ti, m, n),
        [_new_extension(Tm, Tv, Ti, m, n) for i in 1:p],
        Ti[1, 2],
        Ti[1, n + 1],
    )
end

"""
    $(TYPEDSIGNATURES)

Set node partitioning, checking boundary ordering and complete column/partition
coverage. The boundary vectors are copied.

With `check=true`, flush pending entries and additionally reject same-color
partitions whose columns share stored rows. Repeat this structural check after
adding entries, since a previously conflict-free coloring may become invalid.
"""
function partitioning!(ext::GenericMTExtendableSparseMatrixCSC{Tm, Tv, Ti}, colparts, partnodes; check = false) where {Tm, Tv, Ti}
    colparts = Vector{Ti}(colparts)
    partnodes = Vector{Ti}(partnodes)
    _check_partition_boundaries(size(ext, 2), colparts, partnodes)
    if check
        _check_partition_rows(sparse(ext), colparts, partnodes)
    end
    ext.partnodes = partnodes
    ext.colparts = colparts
    return ext
end


"""
    $(TYPEDSIGNATURES)
"""
function Base.similar(M::GenericMTExtendableSparseMatrixCSC{Tm, Tv, Ti}) where {Tm, Tv, Ti}
    return similar(M, Tv)
end

"""
    $(TYPEDSIGNATURES)
"""
function Base.similar(M::GenericMTExtendableSparseMatrixCSC{Tm, Tv, Ti}, ::Type{T}) where {Tm, Tv, Ti, T}
    (m, n) = size(M)
    p = length(M.xmatrices)
    xmatrices = [_new_extension(Tm, T, Ti, m, n) for i in 1:p]
    colparts = copy(M.colparts)
    partnodes = copy(M.partnodes)
    return GenericMTExtendableSparseMatrixCSC(
        spzeros(T, Ti, m, n),
        xmatrices,
        colparts,
        partnodes
    )
end


"""
    $(TYPEDSIGNATURES)
"""
function reset!(ext::GenericMTExtendableSparseMatrixCSC{Tm, Tv, Ti}, p::Integer) where {Tm, Tv, Ti}
    p > 0 || throw(ArgumentError("the number of extension partitions must be positive"))
    m, n = size(ext.cscmatrix)
    ext.cscmatrix = spzeros(Tv, Ti, m, n)
    ext.xmatrices = [_new_extension(Tm, Tv, Ti, m, n) for i in 1:p]
    ext.colparts = Ti[1, 2]
    ext.partnodes = Ti[1, n + 1]
    return ext
end

"""
    $(TYPEDSIGNATURES)
"""
function reset!(ext::GenericMTExtendableSparseMatrixCSC)
    return reset!(ext, length(ext.xmatrices))
end


"""
    $(TYPEDSIGNATURES)

Merge pending entries into CSC storage. A clean flush leaves all storage
unchanged. After a merge, built-in MT extensions retain their buffers for reuse.
"""
function flush!(ext::GenericMTExtendableSparseMatrixCSC{Tm, Tv, Ti}) where {Tm, Tv, Ti}
    nnznew(ext) == 0 && return ext
    ext.cscmatrix = Base.sum(ext.xmatrices, ext.cscmatrix)
    for i in eachindex(ext.xmatrices)
        xmatrix = ext.xmatrices[i]
        if nnz(xmatrix) > 0
            ext.xmatrices[i] = _reset_extension!(xmatrix)
        end
    end
    return ext
end


"""
    $(TYPEDSIGNATURES)
"""
function SparseArrays.sparse(ext::GenericMTExtendableSparseMatrixCSC)
    flush!(ext)
    return ext.cscmatrix
end

"""
    $(TYPEDSIGNATURES)
"""
function Base.setindex!(
        ext::GenericMTExtendableSparseMatrixCSC,
        v::Any,
        i::Integer,
        j::Integer
    )
    k = findindex(ext.cscmatrix, i, j)
    return if k > 0
        ext.cscmatrix.nzval[k] = v
    else
        error("use rawupdateindex! for new entries into GenericMTExtendableSparseMatrixCSC")
    end
end

# to resolve ambiguity
function Base.setindex!(
        ext::GenericMTExtendableSparseMatrixCSC,
        v::AbstractVecOrMat,
        i::Integer,
        j::Integer
    )
    k = findindex(ext.cscmatrix, i, j)
    return if k > 0
        ext.cscmatrix.nzval[k] = v
    else
        error("use rawupdateindex! for new entries into GenericMTExtendableSparseMatrixCSC")
    end
end


"""
    $(TYPEDSIGNATURES)
"""
function Base.getindex(
        ext::GenericMTExtendableSparseMatrixCSC,
        i::Integer,
        j::Integer
    )
    k = findindex(ext.cscmatrix, i, j)
    if k > 0
        return ext.cscmatrix.nzval[k]
    elseif sum(nnz, ext.xmatrices) == 0
        return zero(eltype(ext.cscmatrix))
    else
        error("flush! GenericMTExtendableSparseMatrixCSC before using getindex")
    end
end

"""
    $(TYPEDSIGNATURES)
"""
nnznew(ext::GenericMTExtendableSparseMatrixCSC) = sum(nnz, ext.xmatrices)


"""
    $(TYPEDSIGNATURES)
"""
function rawupdateindex!(
        ext::GenericMTExtendableSparseMatrixCSC,
        op::Op,
        v,
        i,
        j,
        tid = 1
    ) where {Op}
    checkbounds(ext.xmatrices, tid)
    k = findindex(ext.cscmatrix, i, j)
    return if k > 0
        ext.cscmatrix.nzval[k] = op(ext.cscmatrix.nzval[k], v)
    else
        rawupdateindex!(ext.xmatrices[tid], op, v, i, j)
    end
end


"""
    $(TYPEDSIGNATURES)
"""
function updateindex!(
        ext::GenericMTExtendableSparseMatrixCSC,
        op::Op,
        v,
        i,
        j,
        tid = 1
    ) where {Op}
    checkbounds(ext.xmatrices, tid)
    k = findindex(ext.cscmatrix, i, j)
    return if k > 0
        ext.cscmatrix.nzval[k] = op(ext.cscmatrix.nzval[k], v)
    else
        updateindex!(ext.xmatrices[tid], op, v, i, j)
    end
end


# Needed in 1.9
function Base.:*(ext::GenericMTExtendableSparseMatrixCSC{Tm, TA} where {Tm <: AbstractSparseMatrixExtension}, x::Union{StridedVector, BitVector}) where {TA}
    product = zero(TA) * zero(eltype(x))
    return mul!(similar(x, typeof(product + product), size(ext, 1)), ext, x)
end

"""
    $(TYPEDSIGNATURES)
"""
function LinearAlgebra.mul!(r::AbstractVecOrMat, ext::GenericMTExtendableSparseMatrixCSC, x::AbstractVecOrMat)
    return mul!(r, sparse(ext), x)
end

function LinearAlgebra.mul!(r::AbstractMatrix, ext::GenericMTExtendableSparseMatrixCSC, x::AbstractMatrix, α::Number, β::Number)
    return mul!(r, sparse(ext), x, α, β)
end

function LinearAlgebra.mul!(r::SparseArrays.AbstractSparseMatrixCSC, ext::GenericMTExtendableSparseMatrixCSC, x::Diagonal, α::Number, β::Number)
    return mul!(r, sparse(ext), x, α, β)
end

function LinearAlgebra.mul!(r::AbstractMatrix, ext::GenericMTExtendableSparseMatrixCSC, x::Union{LinearAlgebra.Bidiagonal, LinearAlgebra.Diagonal, LinearAlgebra.SymTridiagonal, LinearAlgebra.Tridiagonal}, α::Number, β::Number)
    return mul!(r, sparse(ext), x, α, β)
end

function LinearAlgebra.mul!(r::AbstractMatrix, ext::GenericMTExtendableSparseMatrixCSC, x::LinearAlgebra.AbstractTriangular, α::Number, β::Number)
    return mul!(r, sparse(ext), x, α, β)
end

function LinearAlgebra.mul!(r::AbstractVector, ext::GenericMTExtendableSparseMatrixCSC, x::AbstractVector)
    return mul!(r, ext, x, true, false)
end

function LinearAlgebra.mul!(r::AbstractVector, ext::GenericMTExtendableSparseMatrixCSC, x::AbstractVector, α::Number, β::Number)
    Base.require_one_based_indexing(r, x)
    m, n = size(ext)
    length(x) == n && length(r) == m || throw(DimensionMismatch("vectors must match the matrix dimensions"))
    _check_partition_boundaries(n, ext.colparts, ext.partnodes)
    flush!(ext)
    A = ext.cscmatrix
    colparts = ext.colparts
    partnodes = ext.partnodes
    rows = getrowval(A)
    vals = getnzval(A)
    if iszero(β)
        fill!(r, zero(eltype(r)))
    elseif !isone(β)
        r .*= β
    end
    iszero(α) && return r
    for icol in 1:(length(colparts) - 1)
        Threads.@threads for ip in colparts[icol]:(colparts[icol + 1] - 1)
            @inbounds for inode in partnodes[ip]:(partnodes[ip + 1] - 1)
                @inbounds for i in nzrange(A, inode)
                    r[rows[i]] += α * (vals[i] * x[inode])
                end
            end
        end
    end
    return r
end

# to resolve ambiguity
function LinearAlgebra.mul!(::SparseArrays.AbstractSparseMatrixCSC, ::GenericMTExtendableSparseMatrixCSC, ::LinearAlgebra.Diagonal)
    throw(MethodError("mul!(::AbstractSparseMatrixCSC, ::GenericMTExtendableSparseMatrixCSC,::Diagonal) is impossible"))
    return nothing
end

function LinearAlgebra.mul!(::AbstractMatrix, ::GenericMTExtendableSparseMatrixCSC, ::LinearAlgebra.AbstractTriangular)
    throw(MethodError("mul!(::AbstractMatrix, ::GenericMTExtendableSparseMatrixCSC, ::AbstractTriangular) is impossible"))
    return nothing
end
