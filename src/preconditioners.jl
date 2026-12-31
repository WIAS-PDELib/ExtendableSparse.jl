#
# This file defines a number of preconditioners uses by the preconbuilders.
#


"""
    allow_views(::preconditioner)

Factorizations on matrix partitions within a block preconditioner may or may not work with array views.
E.g. the umfpack factorization cannot work with views, while ILUZeroPreconditioner can.
Implementing a method for `allow_views` returning `false` resp. `true` allows to dispatch to the proper case.
"""
allow_views(::Any) = false
allow_views(::ILUZero.ILU0Precon) = true

#################################################################################
mutable struct JacobiPreconditioner{Tb, BSize}
    invdiag::Vector{Tb}
end

function _check_blocksize(A, blocksize)
    blocksize isa Integer && blocksize > 0 || throw(ArgumentError("blocksize must be a positive integer"))
    n, m = size(A)
    n == m || throw(DimensionMismatch("point-block preconditioners require a square matrix"))
    n % blocksize == 0 || throw(ArgumentError("matrix size $(n) must be divisible by blocksize=$(blocksize)"))
    return n
end

"""
    JacobiPreconditioner(A; blocksize=1)

Create a Jacobi preconditioner. If `blocksize>1` it is a point block preconditioner with blocks of
type of `StaticArrays.SMatrix`
"""
function JacobiPreconditioner(A::AbstractSparseMatrixCSC; blocksize = 1)
    n = _check_blocksize(A, blocksize)
    A = sparse(A)
    if blocksize == 1
        Tv = eltype(A)
        invdiag = Array{Tv, 1}(undef, n)
        @inbounds for i in 1:n
            invdiag[i] = one(Tv) / A[i, i]
        end
        return JacobiPreconditioner{Tv, blocksize}(invdiag)
    else
        Tb = SMatrix{blocksize, blocksize, eltype(A), blocksize^2}
        nblock = n ÷ blocksize
        invdiag = Vector{Tb}(undef, nblock)
        Threads.@threads for iblock in 1:nblock
            offset = (iblock - 1) * blocksize
            block = Tb(
                ntuple(blocksize^2) do k
                    i = offset + (k - 1) % blocksize + 1
                    j = offset + (k - 1) ÷ blocksize + 1
                    return A[i, j]
                end
            )
            invdiag[iblock] = inv(block)
        end
        return JacobiPreconditioner{Tb, blocksize}(invdiag)
    end
end

function LinearAlgebra.ldiv!(u::AbstractVector{Tu}, p::JacobiPreconditioner{Tb, BSize}, v::AbstractVector{Tv}) where {Tu, Tv, Tb, BSize}
    n = length(p.invdiag)
    Base.require_one_based_indexing(u, v)
    length(u) == length(v) == n * BSize || throw(DimensionMismatch("vectors must match the Jacobi preconditioner size"))
    if BSize == 1
        for i in 1:n
            @inbounds u[i] = p.invdiag[i] * v[i]
        end
    else
        bu = reinterpret(SVector{BSize, Tu}, u)
        bv = reinterpret(SVector{BSize, Tv}, v)
        Threads.@threads for i in 1:n
            @inbounds bu[i] = p.invdiag[i] * bv[i]
        end
    end
    return u
end

LinearAlgebra.ldiv!(p::JacobiPreconditioner, v) = ldiv!(v, p, v)

allow_views(::JacobiPreconditioner{T, 1}) where {T} = true
allow_views(::JacobiPreconditioner{T, BSize}) where {T, BSize} = false

############################################################################
"""
        pointblock(A,blocksize)

Create a pointblock matrix with entries of type `StaticArrays.SMatrix` of size `blocksize x blocksize` from A.
"""
function pointblock(A0::ExtendableSparseMatrixCSC{Tv, Ti}, blocksize) where {Tv, Ti}
    n = _check_blocksize(A0, blocksize)
    A = SparseMatrixCSC(A0)
    colptr = A.colptr
    rowval = A.rowval
    nzval = A.nzval
    block = zeros(Tv, blocksize, blocksize)
    nblock = n ÷ blocksize
    b = SMatrix{blocksize, blocksize, Tv, blocksize^2}(block)
    Tb = typeof(b)
    Ab = ExtendableSparseMatrixCSC{Tb, Ti}(nblock, nblock)
    for j in 1:n
        for k in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[k]
            iblock = (i - 1) ÷ blocksize + 1
            jblock = (j - 1) ÷ blocksize + 1
            ii = (i - 1) % blocksize + 1
            jj = (j - 1) % blocksize + 1
            block[ii, jj] = nzval[k]
            rawupdateindex!(Ab, +, SMatrix{blocksize, blocksize}(block), iblock, jblock)
            block[ii, jj] = zero(Tv)
        end
    end
    return flush!(Ab)
end

"""
    ILU0BlockPrecon

Point-block preconditioner based on ILUZero.ilu0
"""
struct ILU0BlockPrecon{BSize, BSquare, Tv, Ti}
    ilu0::ILUZero.ILU0Precon{SMatrix{BSize, BSize, Tv, BSquare}, Ti, SVector{BSize, Tv}}
end

function LinearAlgebra.ldiv!(
        Y::Vector{Tv},
        A::ILU0BlockPrecon{BSize, BSquare, Tv, Ti},
        B::Vector{Tv}
    ) where {BSize, BSquare, Tv, Ti}
    BY = reinterpret(SVector{BSize, Tv}, Y)
    BB = reinterpret(SVector{BSize, Tv}, B)
    ldiv!(BY, A.ilu0, BB)
    return Y
end

#######################################################################################
struct BlockPreconditioner
    partitioning::Vector{AbstractVector}
    factorizations::Vector{Any}
end

"""
     BlockPreconditioner(A;partitioning, factorizations)
    
Create a block preconditioner from partition of unknowns given by `partitioning`, a vector of AbstractVectors describing the
indices of the partitions of the matrix. For a matrix of size `n x n`, e.g. partitioning could be `[ 1:n÷2, (n÷2+1):n]`
or [ 1:2:n, 2:2:n].

`factorizations` is a thread safe callable `factorizations(A)` (Function or struct) which allows to create a factorization (with `ldiv!` methods)
from a submatrix of A, or a vector thereof.

Partitions must cover each unknown exactly once. They are copied at construction
and must not be mutated while the preconditioner is in use.
"""
function BlockPreconditioner(
        A::AbstractSparseMatrixCSC;
        partitioning = [1:size(A, 1)],
        factorizations = (A) -> nothing
    )
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("block preconditioners require a square matrix"))
    partitioning = [copy(part) for part in partitioning]
    _check_block_partitioning(n, partitioning)
    np = length(partitioning)

    if !isa(factorizations, AbstractVector)
        factorizations = fill(factorizations, np)
    end
    length(factorizations) == np || throw(DimensionMismatch("one factorization builder is required per partition"))

    A = sparse(A)
    facts = Vector{Any}(undef, np)
    Threads.@threads for ipart in 1:np
        AP = A[partitioning[ipart], partitioning[ipart]]
        facts[ipart] = factorizations[ipart](AP)
    end

    return BlockPreconditioner(partitioning, facts)
end

function LinearAlgebra.ldiv!(p::BlockPreconditioner, v)
    (; factorizations, partitioning) = p
    np = length(partitioning)
    Base.require_one_based_indexing(v)
    length(v) == sum(length, partitioning; init = 0) || throw(DimensionMismatch("vector must match the preconditioner size"))

    Threads.@threads for ipart in 1:np
        if allow_views(factorizations[ipart])
            ldiv!(factorizations[ipart], view(v, partitioning[ipart]))
        else
            vv = v[partitioning[ipart]]
            ldiv!(factorizations[ipart], vv)
            view(v, partitioning[ipart]) .= vv
        end
    end
    return v
end

function LinearAlgebra.ldiv!(u, p::BlockPreconditioner, v)
    (; factorizations, partitioning) = p
    np = length(partitioning)
    Base.require_one_based_indexing(u, v)
    length(u) == length(v) == sum(length, partitioning; init = 0) || throw(DimensionMismatch("vectors must match the preconditioner size"))
    Threads.@threads  for ipart in 1:np
        if allow_views(factorizations[ipart])
            ldiv!(view(u, partitioning[ipart]), factorizations[ipart], view(v, partitioning[ipart]))
        else
            uu = u[partitioning[ipart]]
            ldiv!(uu, factorizations[ipart], v[partitioning[ipart]])
            view(u, partitioning[ipart]) .= uu
        end
    end
    return u
end

Base.eltype(p::BlockPreconditioner) = eltype(p.factorizations[1])


#######################################################################################

struct _ProductWorkspace{T}
    first::Vector{T}
    residual::Vector{T}
end

function _product_workspace(::Type{T}, n::Integer) where {T}
    # Reuse the matvec output for subtraction only when this preserves the
    # allocating expression's result type, including custom numeric types.
    if isconcretetype(T) && Base.promote_op(-, Vector{T}, Vector{T}) === Vector{T}
        return _ProductWorkspace(Vector{T}(undef, n), Vector{T}(undef, n))
    end
    return nothing
end

_product_workspace(A, ::Nothing) = nothing
_product_workspace(A::AbstractMatrix, ::Nothing) = _product_workspace(eltype(A), size(A, 1))
_product_workspace(A, prototype::AbstractVector{T}) where {T} = _product_workspace(T, length(prototype))

"""
    ProductPreconditioner(A, M1, M2; prototype=nothing)

Product M of two left preconditioning steps using `M1` and `M2`, respectively.

The operation ``u=M^{-1}v`` is defined by two simple iteration steps
with two different preconditioners ``M_1`` and ``M_2``:

Let ``u_0=0``. Then calculate
```math    
 \\begin{align*}
   u_1&= u_0 - M_1^{-1}(Au_0 - v) = M_1^{-1}v\\\\
   u  &= u_1 - M_2^{-1}(Au_1 - v)
   \\end{align*}
```

When matrix metadata and subtraction types permit, each product owns two reusable
work vectors, selected from the matrix's element type and row count.
Pass an optional vector `prototype` to select a different
element type and length, for example for complex vectors with a real matrix.
Matching dense-vector applications reuse this storage; other array/type
combinations retain the allocating implementation and its promotion behavior.

Both `ldiv!(u, p, v)` (including `u === v`) and `ldiv!(p, v)` are supported.
Factors receive distinct input and output buffers; they need not support
in-place aliasing. Calls on the same product are serialized by a lock, so the
cached workspace introduces no task-sharing race. Construct separate products
for parallel applications, and do not mutate their matrix/factors while in use.
"""
struct ProductPreconditioner{TA, TM1, TM2, TW}
    A::TA
    M1::TM1
    M2::TM2
    workspace::TW
    lock::ReentrantLock
end

function ProductPreconditioner{TA, TM1, TM2}(A, M1, M2; prototype = nothing) where {TA, TM1, TM2}
    A, M1, M2 = convert(TA, A), convert(TM1, M1), convert(TM2, M2)
    workspace = _product_workspace(A, prototype)
    return ProductPreconditioner{TA, TM1, TM2, typeof(workspace)}(A, M1, M2, workspace, ReentrantLock())
end

ProductPreconditioner(A, M1, M2; prototype = nothing) =
    ProductPreconditioner{typeof(A), typeof(M1), typeof(M2)}(A, M1, M2; prototype)
ProductPreconditioner(; A, M1, M2, prototype = nothing) = ProductPreconditioner(A, M1, M2; prototype)
ProductPreconditioner{TA, TM1, TM2}(; A, M1, M2, prototype = nothing) where {TA, TM1, TM2} =
    ProductPreconditioner{TA, TM1, TM2}(A, M1, M2; prototype)

_product_workspace_compatible(workspace, u, v) = false

function _product_workspace_compatible(workspace::_ProductWorkspace{T}, u::Vector{T}, v::Vector{T}) where {T}
    return length(u) == length(v) == length(workspace.first) &&
        u !== workspace.first && u !== workspace.residual &&
        v !== workspace.first && v !== workspace.residual
end

_product_residual!(u2, v, ::Val{true}) = (u2 .= v .- u2)
_product_residual!(u2, v, ::Val{false}) = v - u2

function _apply_product!(u, p, v, u1, u2, reuse_residual)
    ldiv!(u1, p.M1, v)
    mul!(u2, p.A, u1)
    residual = _product_residual!(u2, v, reuse_residual)
    ldiv!(u, p.M2, residual)
    u .+= u1
    return u
end

function _ldiv_product!(u, p, v)
    workspace = p.workspace
    if _product_workspace_compatible(workspace, u, v)
        return _apply_product!(u, p, v, workspace.first, workspace.residual, Val(true))
    end
    return _apply_product!(u, p, v, similar(u), similar(u), Val(false))
end

function LinearAlgebra.ldiv!(u, p::ProductPreconditioner, v)
    return lock(p.lock) do
        _ldiv_product!(u, p, v)
    end
end

function LinearAlgebra.ldiv!(p::ProductPreconditioner, v)
    return lock(p.lock) do
        if _product_workspace_compatible(p.workspace, v, v)
            return _ldiv_product!(v, p, v)
        end
        # Preserve copy(v)'s output container for factors that reject views.
        u = _ldiv_product!(copy(v), p, v)
        v .= u
        return v
    end
end
