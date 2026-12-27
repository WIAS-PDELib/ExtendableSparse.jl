module test_linearsolve

using Test
using ExtendableSparse
using SparseArrays
using LinearAlgebra
using LinearSolve
using ForwardDiff
using MultiFloats

using AMGCLWrap
using ILUZero, IncompleteLU, AlgebraicMultigrid

f64(x::ForwardDiff.Dual{T}) where {T} = Float64(ForwardDiff.value(x))
f64(x::Number) = Float64(x)
const Dual64 = ForwardDiff.Dual{Float64, Float64, 1}

function test_ls1(T, k, l, m; linsolver = SparspakFactorization())
    A = fdrand(k, l, m; matrixtype = ExtendableSparseMatrix)
    b = A * ones(k * l * m)
    x0 = A \ b
    p = LinearProblem(T.(A), T.(b))
    x1 = solve(p, linsolver, abstol = 1.0e-12)
    return x0 ≈ x1
end

function test_ls2(T, k, l, m; linsolver = SparspakFactorization())
    A = fdrand(T, k, l, m; rand = () -> 1, matrixtype = ExtendableSparseMatrix)
    b = T.(rand(k * l * m))
    p = LinearProblem(A, b)
    cache = init(p, linsolver)
    x0 = copy(solve!(cache))
    SparseArrays.getnzval(A) .-= 1.0e-4
    for i in 1:(k * l * m)
        A[i, i] += 1.0e-4
    end

    reinit!(cache; A, reuse_precs = true)
    x1 = solve!(cache, linsolver)
    return all(x0 .< x1)
end


@testset "Sparspak" begin
    for T in [Float32, Float64, Float64x1, Float64x2, Dual64]
        @test test_ls1(T, 10, 10, 10, linsolver = SparspakFactorization())
        @test test_ls1(T, 25, 40, 1, linsolver = SparspakFactorization())
        @test test_ls1(T, 100, 1, 1, linsolver = SparspakFactorization())

        @test test_ls2(T, 10, 10, 10, linsolver = SparspakFactorization())
        @test test_ls2(T, 25, 40, 1, linsolver = SparspakFactorization())
        @test test_ls2(T, 100, 1, 1, linsolver = SparspakFactorization())
    end

end

factorizations = [
    UMFPACKFactorization(),
    SparspakFactorization(),
    KLUFactorization(reuse_symbolic = false),
]


@testset "Factorizations" begin

    for factorization in factorizations

        @test test_ls1(Float64, 10, 10, 10, linsolver = factorization)
        @test test_ls1(Float64, 25, 40, 1, linsolver = factorization)
        @test test_ls1(Float64, 100, 1, 1, linsolver = factorization)

        @test test_ls2(Float64, 10, 10, 10, linsolver = factorization)
        @test test_ls2(Float64, 25, 40, 1, linsolver = factorization)
        @test test_ls2(Float64, 100, 1, 1, linsolver = factorization)
    end
end

allprecs = [
    AMGCLWrap.AMGPreconBuilder(),
    AMGCLWrap.AMGPreconBuilder(; blocksize = 2),
    AMGCLWrap.RLXPreconBuilder(),
    AMGCLWrap.RLXPreconBuilder(; blocksize = 2),
    ExtendableSparse.ILUZeroPreconBuilder(),
    ExtendableSparse.ILUZeroPreconBuilder(; blocksize = 2),
    ExtendableSparse.ILUTPreconBuilder(),
    ExtendableSparse.JacobiPreconBuilder(),
    ExtendableSparse.JacobiPreconBuilder(; blocksize = 2),
    SmoothedAggregationPreconBuilder(),
    RugeStubenPreconBuilder(),
]

@testset "iterations" begin
    for precs in allprecs
        iteration = KrylovJL_GMRES(precs)

        @test test_ls1(Float64, 10, 10, 10, linsolver = iteration)
        @test test_ls1(Float64, 25, 40, 1, linsolver = iteration)
        @test test_ls1(Float64, 100, 1, 1, linsolver = iteration)

        @test test_ls2(Float64, 10, 10, 10, linsolver = iteration)
        @test test_ls2(Float64, 25, 40, 1, linsolver = iteration)
        @test test_ls2(Float64, 100, 1, 1, linsolver = iteration)
    end
end


luprecs = [ExtendableSparse.LinearSolvePreconBuilder(factorization) for  factorization in factorizations]

@testset "block preconditioning" begin
    n = 20
    blocksize = 4
    A = fdrand(n, n)
    N = n^2
    partitions = [i:blocksize:N for i in 1:blocksize]
    sol0 = ones(n^2)
    b = A * ones(n^2)

    for precs in vcat(allprecs, luprecs)
        builds = Ref(0)
        partitioning = A -> begin
            builds[] += 1
            return partitions
        end
        iteration = KrylovJL_CG(precs = BlockPreconBuilder(; precs, partitioning))
        p = LinearProblem(A, b)
        sol = solve(p, iteration, abstol = 1.0e-12)
        @test builds[] > 0
        @test isapprox(sol, sol0, atol = 1.0e-6)
    end
end

end
