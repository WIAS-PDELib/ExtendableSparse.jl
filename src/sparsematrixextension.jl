# Preserve backend identity when selecting new value and index types.
# Backends with additional type parameters can specialize this hook.
_extension_family(::Type{Tm}) where {Tm <: AbstractSparseMatrixExtension} = Tm
_extension_family(::Type{<:SparseMatrixLNK}) = SparseMatrixLNK
_extension_family(::Type{<:SparseMatrixDILNKC}) = SparseMatrixDILNKC
_extension_family(::Type{<:SparseMatrixDict}) = SparseMatrixDict

function _new_extension(::Type{Tm}, ::Type{Tv}, ::Type{Ti}, m, n) where {Tm <: AbstractSparseMatrixExtension, Tv, Ti <: Integer}
    if Tm <: AbstractSparseMatrixExtension{Tv, Ti}
        return Tm(m, n)
    end
    family = _extension_family(Tm)
    return family{Tv, Ti}(m, n)
end

# Reuse storage for the supplied MT backends without requiring reset! from
# external extensions. Other backends keep the constructor-based fallback.
function _reset_extension!(extension::AbstractSparseMatrixExtension{Tv, Ti}) where {Tv, Ti}
    return _new_extension(typeof(extension), Tv, Ti, size(extension)...)
end

function _reset_extension!(extension::Union{SparseMatrixDILNKC, SparseMatrixDict})
    reset!(extension)
    return extension
end

function _extension_dimensions(::Type{Ti}, m, n) where {Ti <: Integer}
    m isa Integer && n isa Integer && m >= 0 && n >= 0 ||
        throw(ArgumentError("extension dimensions must be nonnegative integers"))
    return convert(Ti, m), convert(Ti, n)
end

function _check_extension_indices(A, i, j)
    m, n = size(A)
    i isa Integer && j isa Integer && !(i isa Bool) && !(j isa Bool) &&
        1 <= i <= m && 1 <= j <= n || throw(BoundsError(A, (i, j)))
    return nothing
end

function _next_linked_count(x::Ti) where {Ti <: Integer}
    next = x + one(Ti)
    next > x || throw(OverflowError("linked-list capacity exhausted; use a wider index type"))
    return convert(Ti, next)
end

function _new_linked_entry!(
        lnk::Union{SparseMatrixLNK{Tv, Ti}, SparseMatrixDILNKC{Tv, Ti}},
        value, i
    ) where {Tv, Ti}
    entry = _next_linked_count(lnk.nentries)
    count = _next_linked_count(lnk.nnz)
    row = convert(Ti, i)
    value = convert(Tv, value)
    needed = Int(entry)
    if length(lnk.nzval) < needed
        extra = cld(needed, 4)
        capacity = needed <= typemax(Int) - extra ? needed + extra : needed
        resize!(lnk.nzval, capacity)
        resize!(lnk.rowval, capacity)
        resize!(lnk.colptr, capacity)
    end
    lnk.nzval[entry] = value
    lnk.rowval[entry] = row
    lnk.colptr[entry] = 0
    return entry, count
end

function _set_linked_head!(lnk::SparseMatrixLNK{Tv, Ti}, value, i, j) where {Tv, Ti}
    count = _next_linked_count(lnk.nnz)
    row = convert(Ti, i)
    value = convert(Tv, value)
    lnk.nzval[j] = value
    lnk.rowval[j] = row
    lnk.nnz = count
    return lnk
end
