module test_preconbuilders

using Test
using LinearAlgebra
using SparseArrays
using ExtendableSparse
using LinearSolve

function checksolve(P, b, expected)
    original = copy(b)
    @test ldiv!(similar(b), P, b) ≈ expected
    @test b == original
    x = copy(b)
    @test ldiv!(P, x) === x
    @test x ≈ expected
    @test ldiv!(similar(b), P, 2 * b) ≈ 2 * expected
    return nothing
end

function test()
    return @testset "Preconditioner-builder defaults and solve interfaces" begin
        A = sparse([5.0 1.0 0.5 0.0; 2.0 6.0 0.0 0.25; 0.125 0.0 7.0 1.5; 0.0 0.75 0.5 8.0])
        b = [1.0, 2.0, 3.0, 4.0]
        @test isnothing(LinearSolvePreconBuilder().method)
        @test BlockPreconBuilder().precs isa LinearSolvePreconBuilder
        for builder in (
                LinearSolvePreconBuilder(),
                LinearSolvePreconBuilder(; method = UMFPACKFactorization()),
                LinearSolvePreconBuilder(SparspakFactorization()),
            )
            P, R = builder(A, nothing)
            @test R === I
            checksolve(P, b, A \ b)
        end
        partitioning = A -> [1:2, 3:4]
        for builder in (
                BlockPreconBuilder(),
                BlockPreconBuilder(; partitioning),
                BlockPreconBuilder(; precs = LinearSolvePreconBuilder(SparspakFactorization()), partitioning),
            )
            P, R = builder(A, nothing)
            @test R === I
            expected = zeros(4)
            for indices in builder.partitioning(A)
                expected[indices] = A[indices, indices] \ b[indices]
            end
            checksolve(P, b, expected)
        end
        # Exercise the documented even/odd block-preconditioning example.
        A = fdrand(4, 4; rand = () -> 1.0, matrixtype = ExtendableSparseMatrix)
        b = A * ones(16)
        partitioning = A -> [1:2:size(A, 1), 2:2:size(A, 1)]
        builder = BlockPreconBuilder(; partitioning)
        sol = solve(
            LinearProblem(A, b), KrylovJL_CG(; precs = builder);
            abstol = 1.0e-12, reltol = 1.0e-12
        )
        @test sol.u ≈ ones(16)
    end
end

test()

end
