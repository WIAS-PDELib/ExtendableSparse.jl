"""
$(TYPEDEF)

[`AbstractSparseMatrixExtension`](@ref)  where entries are organized in the linked list
sparse matrix format. This was the standard structure in ExtendableSparse v1.x.

Modeled after the linked list sparse matrix format described in 
the  [whitepaper](https://www-users.cs.umn.edu/~saad/software/SPARSKIT/paper.ps)
and the  [SPARSEKIT2 source code](https://www-users.cs.umn.edu/~saad/software/SPARSKIT/SPARSKIT2.tar.gz)
by Y. Saad. He writes "This is one of the oldest data structures used for sparse matrix computations."

The relevant source [formats.f](https://salsa.debian.org/science-team/sparskit/blob/master/FORMATS/formats.f)
is also available in the debian/science gitlab.

The advantage of the linked list structure is the fact that upon insertion
of a new entry, the arrays describing the structure can grow at their respective ends and
can be conveniently updated via `push!`.  No copying of existing data is necessary.

Via the type aliases [`STExtendableSparseMatrixCSC`](@ref), [`ExtendableSparseMatrixCSC`](@ref),
and [`ExtendableSparseMatrix`](@ref) this extension is used as default for handling
sequential assembly.

The index type must represent the dimensions, nonzero count, and internal list
slots. Slots include all column heads, even empty ones, so narrow index types may
run out of slots before reaching their maximum nonzero count. Capacity exhaustion
raises `OverflowError` before changing the logical matrix.


$(TYPEDFIELDS)
"""
mutable struct SparseMatrixLNK{Tv, Ti <: Integer} <: AbstractSparseMatrixExtension{Tv, Ti}
    """
    Number of rows
    """
    m::Ti

    """
    Number of columns
    """
    n::Ti

    """
    Number of nonzeros
    """
    nnz::Ti

    """
    Length of arrays
    """
    nentries::Ti

    """
    Linked list of column entries. Initial length is n,
    it grows with each new entry.

    colptr[index] contains the next
    index in the list or zero, in the later case terminating the list which
    starts at index 1<=j<=n for each column j.
    """
    colptr::Vector{Ti}

    """
    Row numbers. For each index it contains the zero (initial state)
    or the row numbers corresponding to the column entry list in colptr.

    Initial length is n,
    it grows with each new entry.
    """
    rowval::Vector{Ti}

    """
    Nonzero entry values corresponding to each pair
    (colptr[index],rowval[index])

    Initial length is n,  it grows with each new entry.
    """
    nzval::Vector{Tv}
end

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
function SparseMatrixLNK{Tv, Ti}(m, n) where {Tv, Ti <: Integer}
    m, n = _extension_dimensions(Ti, m, n)
    return SparseMatrixLNK{Tv, Ti}(m, n, 0, n, zeros(Ti, n), zeros(Ti, n), zeros(Tv, n))
end

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
function SparseMatrixLNK(
        valuetype::Type{Tv}, indextype::Type{Ti}, m,
        n
    ) where {Tv, Ti <: Integer}
    return SparseMatrixLNK{Tv, Ti}(m, n)
end

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
SparseMatrixLNK(valuetype::Type{Tv}, m, n) where {Tv} = SparseMatrixLNK(Tv, Int, m, n)

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
SparseMatrixLNK(m, n) = SparseMatrixLNK(Float64, m, n)

"""
$(TYPEDSIGNATURES)
    
Constructor from SparseMatrixCSC, preserving value/index types and dimensions.
For canonical input, explicit stored zeros are omitted, as by incremental insertion.
Canonical CSC columns are bulk-loaded in linear time; noncanonical row order or
duplicates retain the incremental assignment semantics.

"""
function SparseMatrixLNK(csc::SparseArrays.SparseMatrixCSC{Tv, Ti}) where {
        Tv, Ti <:
        Integer,
    }
    return _linked_from_csc(SparseMatrixLNK, csc)
end

"""
    _linked_csc_slots(::Type{SparseMatrixLNK}, n, retained, nonempty) -> Int

Return the number of linked-list slots required to bulk-load `retained` nonzero
entries into `nonempty` columns: `n` column-head slots plus one slot per retained
entry after the first in each column. Raise `OverflowError` if the slot count
exceeds `typemax(Int)`.
"""
function _linked_csc_slots(::Type{SparseMatrixLNK}, n, retained, nonempty)
    extra = retained - nonempty
    n <= typemax(Int) - extra ||
        throw(OverflowError("linked-list capacity exhausted; use a wider index type"))
    return n + extra
end

"""
    _linked_csc_storage(
        ::Type{SparseMatrixLNK}, ::Type{Tv}, m::Ti, n::Ti, count::Ti, entries::Ti, nonempty
    ) -> SparseMatrixLNK{Tv, Ti}

Allocate a `SparseMatrixLNK{Tv, Ti}` with dimensions `m × n`, `count` nonzero
entries, and `entries` zero-initialized linked-list slots. The `nonempty` count is
ignored because LNK already reserves one head slot per column.
"""
function _linked_csc_storage(::Type{SparseMatrixLNK}, ::Type{Tv}, m::Ti, n::Ti, count::Ti, entries::Ti, nonempty) where {Tv, Ti}
    capacity = Int(entries)
    return SparseMatrixLNK{Tv, Ti}(
        m, n, count, entries, zeros(Ti, capacity), zeros(Ti, capacity), zeros(Tv, capacity)
    )
end

"""
    _bulk_column_head!(lnk::SparseMatrixLNK, j, next) -> (entry, next)

Start bulk-loading column `j` in `lnk` by reusing its preallocated head slot, and
return the first entry index together with the unchanged entry counter.
"""
_bulk_column_head!(lnk::SparseMatrixLNK, j, next) = (j, next)

function findindex(lnk::SparseMatrixLNK{Tv, Ti}, i, j) where {Tv, Ti}
    _check_extension_indices(lnk, i, j)

    k::Ti = j
    k0::Ti = j
    while k > 0
        if lnk.rowval[k] == i
            return k, 0
        end
        k0 = k
        k = lnk.colptr[k]
    end
    return 0, k0
end

"""
$(TYPEDSIGNATURES)
    
Return value stored for entry or zero if not found
"""
function Base.getindex(lnk::SparseMatrixLNK{Tv, Ti}, i, j) where {Tv, Ti}
    k, k0 = findindex(lnk, i, j)
    if k == 0
        return zero(Tv)
    else
        return lnk.nzval[k]
    end
end

function addentry!(lnk::SparseMatrixLNK, i, j, k, k0, value)
    entry, count = _new_linked_entry!(lnk, value, i)
    lnk.colptr[k0] = entry
    lnk.nentries = entry
    lnk.nnz = count
    return entry
end

"""
$(TYPEDSIGNATURES)
    
Update value of existing entry, otherwise extend matrix if v is nonzero.
"""
function Base.setindex!(lnk::SparseMatrixLNK, v, i, j)
    _check_extension_indices(lnk, i, j)

    # Set the first  column entry if it was not yet set.
    if lnk.rowval[j] == 0 && !iszero(v)
        return _set_linked_head!(lnk, v, i, j)
    end

    k, k0 = findindex(lnk, i, j)
    if k > 0
        lnk.nzval[k] = v
        return lnk
    end
    if !iszero(v)
        addentry!(lnk, i, j, k, k0, v)
    end
    return lnk
end

"""
$(TYPEDSIGNATURES)

Update element of the matrix  with operation `op`. 
It assumes that `op(0,0)==0`. If `v` is zero, no new 
entry is created.
"""
function updateindex!(lnk::SparseMatrixLNK{Tv, Ti}, op::Op, v, i, j) where {Tv, Ti, Op}
    _check_extension_indices(lnk, i, j)
    # Set the first  column entry if it was not yet set.
    if lnk.rowval[j] == 0 && !iszero(v)
        return _set_linked_head!(lnk, op(zero(Tv), v), i, j)
    end
    k, k0 = findindex(lnk, i, j)
    if k > 0
        lnk.nzval[k] = op(lnk.nzval[k], v)
        return lnk
    end
    if !iszero(v)
        addentry!(lnk, i, j, k, k0, op(zero(Tv), v))
    end
    return lnk
end

"""
$(TYPEDSIGNATURES)

Update element of the matrix  with operation `op`. 
It assumes that `op(0,0)==0`. If `v` is zero a new entry
is created nevertheless.
"""
function rawupdateindex!(lnk::SparseMatrixLNK{Tv, Ti}, op::Op, v, i, j) where {Tv, Ti, Op}
    _check_extension_indices(lnk, i, j)
    # Set the first  column entry if it was not yet set.
    if lnk.rowval[j] == 0
        return _set_linked_head!(lnk, op(zero(Tv), v), i, j)
    end
    k, k0 = findindex(lnk, i, j)
    if k > 0
        lnk.nzval[k] = op(lnk.nzval[k], v)
    else
        addentry!(lnk, i, j, k, k0, op(zero(Tv), v))
    end
    return lnk
end

"""
$(TYPEDSIGNATURES)

Return tuple containing size of the matrix.
"""
Base.size(lnk::SparseMatrixLNK) = (lnk.m, lnk.n)

"""
$(TYPEDSIGNATURES)

Return number of nonzero entries.
"""
SparseArrays.nnz(lnk::SparseMatrixLNK) = lnk.nnz


# Struct holding pair of value and row
# number, for sorting
struct ColEntry{Tv, Ti <: Integer}
    rowval::Ti
    nzval::Tv
end

# Comparison method for sorting
Base.isless(x::ColEntry{Tv, Ti}, y::ColEntry{Tv, Ti}) where {Tv, Ti} = (x.rowval < y.rowval)

"""
$(TYPEDSIGNATURES)

Add SparseMatrixCSC matrix and [`SparseMatrixLNK`](@ref)  lnk, returning a SparseMatrixCSC
"""
function Base.:+(
        lnk::SparseMatrixLNK{Tv, Ti},
        csc::SparseMatrixCSC
    )::SparseMatrixCSC where {Tv, Ti <: Integer}
    @assert(csc.m == lnk.m)
    @assert(csc.n == lnk.n)

    # overallocate arrays in order to avoid
    # presumably slower push!
    xnnz = nnz(csc) + nnz(lnk)
    colptr = Vector{Ti}(undef, csc.n + 1)
    rowval = Vector{Ti}(undef, xnnz)
    nzval = Vector{Tv}(undef, xnnz)

    # Detect the maximum column length of lnk
    lnk_maxcol = 0
    for j in 1:(csc.n)
        lcol = zero(Ti)
        k = j
        while k > 0
            lcol += 1
            k = lnk.colptr[k]
        end
        lnk_maxcol = max(lcol, lnk_maxcol)
    end

    # pre-allocate column  data
    col = [ColEntry{Tv, Ti}(0, zero(Tv)) for i in 1:lnk_maxcol]

    inz = 1 # counts the nonzero entries in the new matrix

    in_csc_col(jcsc, j) = (nnz(csc) > zero(Ti)) && (jcsc < csc.colptr[j + 1])

    in_lnk_col(jlnk, l_lnk_col) = (jlnk <= l_lnk_col)

    # loop over all columns
    for j in 1:(csc.n)
        # Copy extension entries into col and sort them
        k = j
        l_lnk_col = 0
        while k > 0
            if lnk.rowval[k] > 0
                l_lnk_col += 1
                col[l_lnk_col] = ColEntry(lnk.rowval[k], lnk.nzval[k])
            end
            k = lnk.colptr[k]
        end
        sort!(col, 1, l_lnk_col, Base.QuickSort, Base.Forward)

        # jointly sort lnk and csc entries  into new matrix data
        # this could be replaced in a more transparent manner by joint sorting:
        # make a joint array for csc and lnk col, sort them.
        # Will this be faster?

        colptr[j] = inz
        jlnk = one(Ti) # counts the entries in col
        jcsc = csc.colptr[j]  # counts entries in csc

        while true
            if in_csc_col(jcsc, j) &&
                    (
                    in_lnk_col(jlnk, l_lnk_col) && csc.rowval[jcsc] < col[jlnk].rowval ||
                        !in_lnk_col(jlnk, l_lnk_col)
                )
                # Insert entries from csc into new structure
                rowval[inz] = csc.rowval[jcsc]
                nzval[inz] = csc.nzval[jcsc]
                jcsc += 1
                inz += 1
            elseif in_csc_col(jcsc, j) &&
                    (in_lnk_col(jlnk, l_lnk_col) && csc.rowval[jcsc] == col[jlnk].rowval)
                # Add up entries from csc and lnk
                rowval[inz] = csc.rowval[jcsc]
                nzval[inz] = csc.nzval[jcsc] + col[jlnk].nzval
                jcsc += 1
                inz += 1
                jlnk += 1
            elseif in_lnk_col(jlnk, l_lnk_col)
                # Insert entries from lnk res. col into new structure
                rowval[inz] = col[jlnk].rowval
                nzval[inz] = col[jlnk].nzval
                jlnk += 1
                inz += 1
            else
                break
            end
        end
    end
    colptr[csc.n + 1] = inz
    # Julia 1.7 wants this correct
    resize!(rowval, inz - 1)
    resize!(nzval, inz - 1)
    return SparseMatrixCSC{Tv, Ti}(csc.m, csc.n, colptr, rowval, nzval)
end

Base.:+(csc::SparseMatrixCSC, lnk::SparseMatrixLNK) = lnk + csc

"""
$(TYPEDSIGNATURES)
    
Constructor from SparseMatrixLNK.

"""
function SparseArrays.SparseMatrixCSC(lnk::SparseMatrixLNK)::SparseMatrixCSC
    csc = spzeros(lnk.m, lnk.n)
    return lnk + csc
end

function Base.copy(S::SparseMatrixLNK)
    return SparseMatrixLNK(
        size(S, 1),
        size(S, 2),
        S.nnz,
        S.nentries,
        copy(S.colptr),
        copy(S.rowval),
        copy(S.nzval)
    )
end
