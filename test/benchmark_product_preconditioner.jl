module BenchmarkProductPreconditioner

using BenchmarkTools
using IterativeSolvers
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using ExtendableSparse: JacobiPreconditioner, ProductPreconditioner

# Reference implementation before #16, kept only for opt-in comparisons.
struct AllocatingProduct{TA, TM1, TM2}
    A::TA
    M1::TM1
    M2::TM2
end

function LinearAlgebra.ldiv!(u, p::AllocatingProduct, v)
    u1, u2 = similar(u), similar(u)
    ldiv!(u1, p.M1, v)
    mul!(u2, p.A, u1)
    ldiv!(u, p.M2, v - u2)
    u .+= u1
    return u
end

function LinearAlgebra.ldiv!(p::AllocatingProduct, v)
    u = ldiv!(copy(v), p, v)
    v .= u
    return v
end

function estimate(trial)
    best = minimum(trial)
    return (time_ns = best.time, bytes = best.memory, allocations = best.allocs)
end

function measure(p, A, b)
    u, v, x = similar(b), copy(b), zeros(length(b))
    application = @benchmark ldiv!($u, $p, $b) samples = 20 evals = 1
    inplace = @benchmark ldiv!($p, $v) setup = (copyto!($v, $b)) samples = 20 evals = 1
    solve = @benchmark cg!($x, $A, $b; Pl = $p, reltol = 1.0e-8, maxiter = 20) setup = (fill!($x, 0.0)) samples = 20 evals = 1
    @assert norm(A * x - b) <= 1.0e-8 * norm(b)
    return (; application = estimate(application), inplace = estimate(inplace), solve = estimate(solve))
end

"""
    main(; sizes = (1000, 10000))

Compare warmed product application, in-place application, and complete CG solves
against the allocating implementation before #16. Construction is excluded.
Each timing uses at most 20 samples; vector resets occur outside the timings.
Requires the test environment's BenchmarkTools and IterativeSolvers.
"""
function main(; sizes = (1000, 10000))
    return map(sizes) do n
        A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
        M = JacobiPreconditioner(A)
        p = ProductPreconditioner(A, M, M)
        reference = AllocatingProduct(A, M, M)
        b = A * ones(n)
        u, expected = similar(b), similar(b)
        @assert ldiv!(u, p, b) == ldiv!(expected, reference, b)
        before = measure(reference, A, b)
        after = measure(p, A, b)
        (; n, before, after)
    end
end

end
