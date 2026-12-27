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
