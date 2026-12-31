"""
        $(TYPEDEF)
    
[`AbstractSparseMatrixExtension`](@ref)  where entries are stored as linked list, but
where  -- in difference to [`SparseMatrixLNK`](@ref) -- the pointer to first index
of column j is stored in a dictionary.

Thus this format -- similar to [`SparseMatrixDict`](@ref) --  avoids to store a vector of the length of unknowns
indicating the first column indices, avoiding storage overhead during parallel assembly.

Via the type alias [`MTExtendableSparseMatrixCSC`](@ref), this extension is used as default for handling
parallel assembly.

The index type must represent the dimensions, nonzero count, and list slots.
Capacity exhaustion raises `OverflowError` before changing the logical matrix.

$(TYPEDFIELDS)
"""
mutable struct SparseMatrixDILNKC{Tv, Ti <: Integer} <: AbstractSparseMatrixExtension{Tv, Ti}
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
    Dictionary to store start indices of columns
    """
    colstart::Dict{Ti, Ti}

    """
    Row numbers. For each index it contains the zero (initial state)
    or the row numbers corresponding to the column entry list in colptr.
    """
    rowval::Vector{Ti}

    """
    Nonzero entry values corresponding to each pair
    (colptr[index],rowval[index])
    """
    nzval::Vector{Tv}
end

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
function SparseMatrixDILNKC{Tv, Ti}(m, n) where {Tv, Ti <: Integer}
    m, n = _extension_dimensions(Ti, m, n)
    return SparseMatrixDILNKC{Tv, Ti}(m, n, 0, 0, zeros(Ti, 10), Dict{Ti, Ti}(), zeros(Ti, 10), zeros(Tv, 10))
end

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
function SparseMatrixDILNKC(
        valuetype::Type{Tv}, indextype::Type{Ti}, m,
        n
    ) where {Tv, Ti <: Integer}
    return SparseMatrixDILNKC{Tv, Ti}(m, n)
end

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
SparseMatrixDILNKC(valuetype::Type{Tv}, m, n) where {Tv} = SparseMatrixDILNKC(Tv, Int, m, n)

"""
$(TYPEDSIGNATURES)
    
Constructor of empty matrix.
"""
SparseMatrixDILNKC(m, n) = SparseMatrixDILNKC(Float64, m, n)

"""
$(TYPEDSIGNATURES)
    
Constructor from SparseMatrixCSC, preserving value/index types and dimensions.
For canonical input, explicit stored zeros are omitted, as by incremental insertion.
Canonical CSC columns are bulk-loaded in linear time; noncanonical row order or
duplicates retain the incremental assignment semantics.

"""
function SparseMatrixDILNKC(csc::SparseArrays.SparseMatrixCSC{Tv, Ti}) where {
        Tv, Ti <:
        Integer,
    }
    return _linked_from_csc(SparseMatrixDILNKC, csc)
end

"""
    _linked_csc_slots(::Type{SparseMatrixDILNKC}, n, retained, nonempty) -> Int

Return the number of linked-list slots required to bulk-load `retained` nonzero
entries into `SparseMatrixDILNKC`; every retained entry occupies one slot.
Dimensions and the `nonempty` column count do not consume slots in this backend.
"""
_linked_csc_slots(::Type{SparseMatrixDILNKC}, n, retained, nonempty) = retained

"""
    _linked_csc_storage(
        ::Type{SparseMatrixDILNKC}, ::Type{Tv}, m::Ti, n::Ti, count::Ti, entries::Ti, nonempty
    ) -> SparseMatrixDILNKC{Tv, Ti}

Allocate a `SparseMatrixDILNKC{Tv, Ti}` with dimensions `m × n`, `count` nonzero
entries, and zero-initialized linked-list buffers of capacity `max(10, entries)`.
Pre-size its column-start dictionary for `nonempty` columns.
"""
function _linked_csc_storage(::Type{SparseMatrixDILNKC}, ::Type{Tv}, m::Ti, n::Ti, count::Ti, entries::Ti, nonempty) where {Tv, Ti}
    capacity = max(10, Int(entries))
    heads = Dict{Ti, Ti}()
    sizehint!(heads, nonempty)
    return SparseMatrixDILNKC{Tv, Ti}(
        m, n, count, entries, zeros(Ti, capacity), heads, zeros(Ti, capacity), zeros(Tv, capacity)
    )
end

"""
    _bulk_column_head!(lnk::SparseMatrixDILNKC, j, next) -> (entry, next)

Allocate the first bulk-loaded entry for column `j` at the next linked-list slot,
record it in `lnk.colstart[j]`, and return its index together with the updated
entry counter.
"""
function _bulk_column_head!(lnk::SparseMatrixDILNKC, j, next)
    next += 1
    lnk.colstart[j] = next
    return next, next
end

"""
$(TYPEDSIGNATURES)
    
Find index in matrix.
"""
function findindex(lnk::SparseMatrixDILNKC, i, j)
    _check_extension_indices(lnk, i, j)

    k = get(lnk.colstart, j, 0)
    if k == 0
        return 0, 0
    end
    k0 = k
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
function Base.getindex(lnk::SparseMatrixDILNKC{Tv, Ti}, i, j) where {Tv, Ti}
    k, k0 = findindex(lnk, i, j)
    if k == 0
        return zero(Tv)
    else
        return lnk.nzval[k]
    end
end

"""
    $(TYPEDSIGNATURES)

Add entry.
"""
function addentry!(lnk::SparseMatrixDILNKC{Tv, Ti}, i, j, k, k0, value) where {Tv, Ti}
    column = convert(Ti, j)
    entry, count = _new_linked_entry!(lnk, value, i)
    if k0 == 0
        lnk.colstart[column] = entry
    else
        lnk.colptr[k0] = entry
    end
    lnk.nentries = entry
    lnk.nnz = count
    return entry
end

"""
$(TYPEDSIGNATURES)
    
Update value of existing entry, otherwise extend matrix if v is nonzero.
"""
function Base.setindex!(lnk::SparseMatrixDILNKC, v, i, j)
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
function updateindex!(lnk::SparseMatrixDILNKC{Tv, Ti}, op::Op, v, i, j) where {Tv, Ti, Op}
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
function rawupdateindex!(lnk::SparseMatrixDILNKC{Tv, Ti}, op::Op, v, i, j) where {Tv, Ti, Op}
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
Base.size(lnk::SparseMatrixDILNKC) = (lnk.m, lnk.n)

"""
$(TYPEDSIGNATURES)

Return number of nonzero entries.
"""
SparseArrays.nnz(lnk::SparseMatrixDILNKC) = lnk.nnz


"""
    $(TYPEDSIGNATURES)
Add lnk and csc via interim COO (coordinate) format, i.e. arrays I,J,V.
"""
function add_via_COO(
        lnk::SparseMatrixDILNKC{Tv, Ti},
        csc::SparseMatrixCSC
    )::SparseMatrixCSC where {Tv, Ti <: Integer}
    (; colptr, nzval, rowval, m, n) = csc
    l = nnz(lnk) + nnz(csc)
    I = Vector{Ti}(undef, l)
    J = Vector{Ti}(undef, l)
    V = Vector{Tv}(undef, l)
    i = 1
    if nnz(csc) > 0
        for icsc in 1:(length(colptr) - 1)
            for j in colptr[icsc]:(colptr[icsc + 1] - 1)
                I[i] = icsc
                J[i] = rowval[j]
                V[i] = nzval[j]
                i = i + 1
            end
        end
    end
    for (j, k) in lnk.colstart
        while k > 0
            I[i] = lnk.rowval[k]
            J[i] = j
            V[i] = lnk.nzval[k]
            k = lnk.colptr[k]
            i = i + 1
        end
    end
    @static if VERSION >= v"1.10"
        return SparseArrays.sparse!(I, J, V, m, n, +)
    else
        return SparseArrays.sparse(I, J, V, m, n, +)
    end
end


"""
    $(TYPEDSIGNATURES)
Add lnk and csc without creation of intermediate data.
(to be fixed)
"""
function add_directly(
        lnk::SparseMatrixDILNKC{Tv, Ti},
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
    for (j, k) in lnk.colstart
        lcol = zero(Ti)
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
        k = get(lnk.colstart, j, 0)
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
    resize!(rowval, inz - 1)
    resize!(nzval, inz - 1)
    return SparseMatrixCSC{Tv, Ti}(csc.m, csc.n, colptr, rowval, nzval)
end


"""
    $(TYPEDSIGNATURES)

Add SparseMatrixCSC matrix and [`SparseMatrixDILNKC`](@ref)  lnk, returning a SparseMatrixCSC
"""
#Base.:+(lnk::SparseMatrixDILNKC, csc::SparseMatrixCSC) = add_directly(lnk, csc)
Base.:+(lnk::SparseMatrixDILNKC, csc::SparseMatrixCSC) = sum([lnk], csc)

function Base.sum(lnkdictmatrices::Vector{SparseMatrixDILNKC{Tv, Ti}}, cscmatrix::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
    lnew = sum(nnz, lnkdictmatrices)
    if lnew > 0
        (; colptr, nzval, rowval, m, n) = cscmatrix
        l = lnew + nnz(cscmatrix)
        I = Vector{Ti}(undef, l)
        J = Vector{Ti}(undef, l)
        V = Vector{Tv}(undef, l)
        i = 1

        for icsc in 1:(length(colptr) - 1)
            for j in colptr[icsc]:(colptr[icsc + 1] - 1)
                I[i] = rowval[j]
                J[i] = icsc
                V[i] = nzval[j]
                i = i + 1
            end
        end

        for lnk in lnkdictmatrices
            for (j, k) in lnk.colstart
                while k > 0
                    I[i] = lnk.rowval[k]
                    J[i] = j
                    V[i] = lnk.nzval[k]
                    k = lnk.colptr[k]
                    i = i + 1
                end
            end
        end
        @assert l == i - 1
        return SparseArrays.sparse!(I, J, V, m, n, +)
    end
    return cscmatrix
end

"""
    $(TYPEDSIGNATURES)

Clear all entries while retaining the allocated arrays and column dictionary.
"""
function reset!(m::SparseMatrixDILNKC{Tv, Ti}) where {Tv, Ti}
    m.nnz = 0
    m.nentries = 0
    fill!(m.colptr, zero(Ti))
    empty!(m.colstart)
    fill!(m.rowval, zero(Ti))
    fill!(m.nzval, zero(Tv))
    return m
end


"""
$(TYPEDSIGNATURES)
    
Constructor from SparseMatrixDILNKC.

"""
function SparseArrays.SparseMatrixCSC(lnk::SparseMatrixDILNKC)::SparseMatrixCSC
    return sparse(lnk)
end

function SparseArrays.sparse(lnk::SparseMatrixDILNKC{Tv, Ti}) where {Tv, Ti}
    return lnk + spzeros(Tv, Ti, lnk.m, lnk.n)
end

function Base.copy(S::SparseMatrixDILNKC)
    return SparseMatrixDILNKC(
        size(S, 1),
        size(S, 2),
        S.nnz,
        S.nentries,
        copy(S.colptr),
        copy(S.colstart),
        copy(S.rowval),
        copy(S.nzval)
    )
end
