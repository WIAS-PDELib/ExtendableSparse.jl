"""
$(TYPEDSIGNATURES)

Return index corresponding to entry [i,j] in the array of nonzeros,
if the entry exists, otherwise, return 0.
"""
function findindex(csc::SparseMatrixCSC{T}, i, j) where {T}
    if !(1 <= i <= csc.m && 1 <= j <= csc.n)
        throw(BoundsError())
    end
    r1 = Int(csc.colptr[j])
    r2 = Int(csc.colptr[j + 1] - 1)
    if r1 > r2
        return 0
    end

    # See sparsematrix.jl
    r1 = searchsortedfirst(csc.rowval, i, r1, r2, Base.Forward)
    if (r1 > r2 || csc.rowval[r1] != i)
        return 0
    end
    return r1
end

"""
$(TYPEDSIGNATURES)

Update element of the matrix  with operation `op` without
introducing new nonzero elements.

This can replace the following code and save one index
search during access:

```@example
using ExtendableSparse # hide
using SparseArrays # hide
A=spzeros(3,3)
A[1,2]+=0.1
A
```

```@example
using ExtendableSparse # hide
using SparseArrays # hide
A=spzeros(3,3)
updateindex!(A,+,0.1,1,2)
A
```

"""
function updateindex!(csc::SparseMatrixCSC{Tv, Ti}, op::Op, v, i, j) where {Tv, Ti <: Integer, Op}
    k = findindex(csc, i, j)
    if k > 0 # update existing value
        csc.nzval[k] = op(csc.nzval[k], v)
    else # insert new value
        csc[i, j] = op(zero(Tv), v)
    end
    return csc
end

"""
$(TYPEDSIGNATURES)

Trivial flush! method for allowing to run the code with both `ExtendableSparseMatrix` and
`SparseMatrixCSC`.
"""
flush!(csc::SparseMatrixCSC) = csc

"""
$(TYPEDSIGNATURES)

Hash of csc matrix pattern. 
"""
phash(csc::SparseMatrixCSC) = hash((hash(csc.colptr), hash(csc.rowval)))
# probably no good idea to add two hashes, so we hash them together.

"""
    pattern_equal(a::SparseMatrixCSC,b::SparseMatrixCSC)

Check if sparsity patterns of two SparseMatrixCSC objects are equal.
This is generally faster than comparing hashes.
"""
function pattern_equal(a::SparseMatrixCSC, b::SparseMatrixCSC)
    return a.colptr == b.colptr && a.rowval == b.rowval
end


function pointblock(A::SparseMatrixCSC, blocksize)
    return SparseMatrixCSC(pointblock(ExtendableSparseMatrix(A), blocksize))
end

"""
   mark_dirichlet(A; penalty=1.0e20)

Return boolean vector marking Dirichlet nodes, known by `A[i,i]>=penalty`
"""
function mark_dirichlet(A::SparseMatrixCSC; penalty = 1.0e20)
    colptr = A.colptr
    rowval = A.rowval
    nzval = A.nzval
    n = A.n
    dirichlet = zeros(Bool, n)
    for i in 1:n
        for j in colptr[i]:(colptr[i + 1] - 1)
            if rowval[j] == i && nzval[j] >= penalty
                dirichlet[i] = true
            end
        end
    end
    return dirichlet
end

"""
    eliminate_dirichlet!(A,dirichlet_marker)

Eliminate dirichlet nodes in matrix by setting 
```julia
    A[:,i]=0; A[i,:]=0; A[i,i]=1
```
for a node `i` marked as Dirichlet. Missing marked diagonal entries are inserted.
The matrix must be square and the marker length must match its size.

Returns A.
"""
function eliminate_dirichlet!(A::SparseMatrixCSC, dirichlet)
    marked, missing = _dirichlet_data(A, dirichlet)
    return _eliminate_dirichlet!(A, marked, missing)
end

function _dirichlet_data(A, dirichlet)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Dirichlet elimination requires a square matrix"))
    length(dirichlet) == n || throw(DimensionMismatch("Dirichlet marker length must match the matrix size"))
    Base.require_one_based_indexing(dirichlet)
    marked = [!iszero(dirichlet[i]) for i in 1:n]
    missing = [i for i in 1:n if marked[i] && findindex(A, i, i) == 0]
    return marked, missing
end

function _eliminate_dirichlet!(A, marked, missing)
    unit = one(eltype(A))
    z = zero(eltype(A))
    for i in missing
        A[i, i] = unit
    end
    colptr = A.colptr
    rowval = A.rowval
    nzval = A.nzval
    n = A.n
    for i in 1:n
        for j in colptr[i]:(colptr[i + 1] - 1)
            row = rowval[j]
            if marked[i] || marked[row]
                nzval[j] = row == i ? unit : z
            end
        end
    end
    return A
end

"""
    eliminate_dirichlet(A,dirichlet_marker)

Create a copy B of A sharing the sparsity pattern unless missing marked diagonal
entries must be inserted, in which case the pattern is copied as well.
Eliminate dirichlet nodes in B by setting 
```julia
    B[:,i]=0; B[i,:]=0; B[i,i]=1
```
for a node `i` marked as Dirichlet.

Returns B.
"""
function eliminate_dirichlet(A::SparseMatrixCSC, dirichlet)
    marked, missing = _dirichlet_data(A, dirichlet)
    B = if isempty(missing)
        SparseMatrixCSC(A.m, A.n, A.colptr, A.rowval, copy(A.nzval))
    else
        copy(A)
    end
    return _eliminate_dirichlet!(B, marked, missing)
end
