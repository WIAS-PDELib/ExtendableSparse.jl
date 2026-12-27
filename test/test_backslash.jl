module test_backslash
using Test
using ExtendableSparse, SparseArrays
using ForwardDiff
using MultiFloats
using LinearAlgebra
f64(x::ForwardDiff.Dual{T}) where {T} = Float64(ForwardDiff.value(x))
f64(x::Number) = Float64(x)
Base.zero(TT::Type{ForwardDiff.Dual{T, T, N}}) where {T, N} = TT(zero(T))

function test_bslash(Tv, Tm, k, l, m)
    A = fdrand(Tv, k, l, m; rand = () -> one(Tv), matrixtype = Tm)
    x = ones(Tv, size(A, 1))
    b = A * x
    @time x1 = A \ b
    nm = norm(f64.(x1 - x))
    return nm
end

function test_bslash(Tv, Tm = ExtendableSparseMatrix)
    @info "$Tv, $Tm:"
    atol = 10.0 * sqrt(f64(eps(Tv)))
    @test isapprox(test_bslash(Tv, Tm, 100, 1, 1), 0.0; atol)
    @test isapprox(test_bslash(Tv, Tm, 20, 20, 1), 0.0; atol)
    @test isapprox(test_bslash(Tv, Tm, 10, 10, 10), 0.0; atol)
    return
end

for Tm in (ExtendableSparseMatrix, SparseMatrixCSC)
    # Julia 1.10's SparseArrays cannot solve Float32 SparseMatrixCSC systems
    # through the Hermitian path.
    if !(Tm == SparseMatrixCSC && VERSION < v"1.11.0")
        test_bslash(Float32, Tm)
    end
    test_bslash(Float64, Tm)
    @static if VERSION ≥ v"1.15.0-DEV.0"
        test_bslash(Float64x1, Tm)
        test_bslash(Float64x2, Tm)
        test_bslash(ForwardDiff.Dual{Float64, Float64, 1}, Tm)
        test_bslash(ForwardDiff.Dual{Float64, Float64, 2}, Tm)
    end
end
end
