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

"""
    _linked_csc_layout(csc::SparseMatrixCSC) -> (retained, nonempty, canonical)

Validate the column-pointer and entry buffers and all stored row indices of `csc`.
Return the number of retained nonzero entries, the number of columns containing at
least one retained entry, and whether each column's stored rows are strictly
increasing (`canonical`). Explicit stored zeros are validated but not counted, and
spare trailing row/value buffer capacity is ignored.
"""
function _linked_csc_layout(csc::SparseMatrixCSC)
    m, n = size(csc)
    pointers, rows, values = getcolptr(csc), getrowval(csc), getnzval(csc)
    length(pointers) > n || throw(ArgumentError("CSC column pointer buffer is too short"))
    pointers[1] == 1 || throw(ArgumentError("CSC column pointers must start at 1"))
    available = min(length(rows), length(values))
    retained, nonempty = 0, 0
    canonical = true
    for j in 1:n
        lo, hi = pointers[j], pointers[j + 1]
        1 <= lo <= hi && hi - 1 <= available ||
            throw(ArgumentError("invalid CSC column pointers or entry buffers"))
        previous = zero(eltype(rows))
        hasentry = false
        for k in Int(lo):Int(hi - 1)
            row = rows[k]
            _check_extension_indices(csc, row, j)
            canonical &= row > previous
            previous = row
            if !iszero(values[k])
                retained += 1
                hasentry = true
            end
        end
        nonempty += hasentry
    end
    return retained, nonempty, canonical
end

"""
    _linked_bulk_count(::Type{Ti}, count::Int) -> Ti

Convert a validated bulk-loading entry count to index type `Ti`. Raise
`OverflowError` instead of `InexactError` when the count is not representable by
the linked-list index type.
"""
function _linked_bulk_count(::Type{Ti}, count::Int) where {Ti <: Integer}
    return try
        convert(Ti, count)
    catch error
        error isa InexactError || rethrow()
        throw(OverflowError("linked-list capacity exhausted; use a wider index type"))
    end
end

"""
    _fill_linked_csc!(lnk, csc) -> lnk

Populate a preallocated `SparseMatrixLNK` or `SparseMatrixDILNKC` from canonical
`csc` in linear time, skipping explicit stored zeros. The input layout must already
be validated by `_linked_csc_layout`, and `lnk` must have sufficient capacity.
"""
function _fill_linked_csc!(lnk, csc)
    pointers, rows, values = getcolptr(csc), getrowval(csc), getnzval(csc)
    next = lnk isa SparseMatrixLNK ? Int(lnk.n) : 0
    for j in 1:size(csc, 2)
        previous = 0
        for k in Int(pointers[j]):Int(pointers[j + 1] - 1)
            value = values[k]
            iszero(value) && continue
            if previous == 0
                entry, next = _bulk_column_head!(lnk, j, next)
            else
                next += 1
                entry = next
                lnk.colptr[previous] = entry
            end
            lnk.rowval[entry] = rows[k]
            lnk.nzval[entry] = value
            previous = entry
        end
    end
    @assert next == lnk.nentries
    return lnk
end

"""
    _linked_from_csc(::Type{Tm}, csc::SparseMatrixCSC{Tv, Ti}) -> Tm{Tv, Ti}

Convert `csc` to the linked-list extension backend `Tm` (`SparseMatrixLNK` or
`SparseMatrixDILNKC`), preserving dimensions and value/index types. Canonical
columns are validated and bulk-loaded in linear time; unsorted or duplicate rows
fall back to incremental assignment semantics. Canonical bulk-loading capacity
overflow raises `OverflowError` before allocation.
"""
function _linked_from_csc(::Type{Tm}, csc::SparseMatrixCSC{Tv, Ti}) where {Tm, Tv, Ti}
    m, n = _extension_dimensions(Ti, size(csc)...)
    retained, nonempty, canonical = _linked_csc_layout(csc)
    if !canonical
        # Preserve the old assignment semantics for unsorted/duplicate rows,
        # including a zero overwriting a previously inserted duplicate.
        lnk = Tm{Tv, Ti}(m, n)
        rows, values = getrowval(csc), getnzval(csc)
        for j in 1:size(csc, 2), k in nzrange(csc, j)
            lnk[rows[k], j] = values[k]
        end
        return lnk
    end
    count = _linked_bulk_count(Ti, retained)
    entries = _linked_bulk_count(Ti, _linked_csc_slots(Tm, Int(n), retained, nonempty))
    lnk = _linked_csc_storage(Tm, Tv, m, n, count, entries, nonempty)
    return retained == 0 ? lnk : _fill_linked_csc!(lnk, csc)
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
