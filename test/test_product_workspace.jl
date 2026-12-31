module test_product_workspace

using Test
using LinearAlgebra
using SparseArrays
using ForwardDiff
using MultiFloats
using ExtendableSparse
using ExtendableSparse: JacobiPreconditioner, ProductPreconditioner

const Dual64 = ForwardDiff.Dual{Nothing, Float64, 1}
input(::Type{T}, i) where {T} = T(i)
input(::Type{ComplexF64}, i) = ComplexF64(i, 0.25)
input(::Type{Dual64}, i) = ForwardDiff.Dual{Nothing}(Float64(i), 1.0)

function reference(p, u, v)
    result, u1, u2 = similar(u), similar(u), similar(u)
    ldiv!(u1, p.M1, v)
    mul!(u2, p.A, u1)
    ldiv!(result, p.M2, v - u2)
    result .+= u1
    return result
end

# Output views and input/output aliasing are deliberately unsupported.
struct VectorOutputScale{T}
    scale::T
end

function LinearAlgebra.ldiv!(u::Vector, p::VectorOutputScale, v::AbstractVector)
    u === v && error("factor requires distinct buffers")
    yield()
    u .= p.scale .* v
    yield()
    return u
end

struct FailOnce{T}
    factor::T
    fail::Base.RefValue{Bool}
end

function LinearAlgebra.ldiv!(u, p::FailOnce, v)
    if p.fail[]
        p.fail[] = false
        error("expected factor failure")
    end
    return ldiv!(u, p.factor, v)
end

# The pre-existing product interface needs only mul!, not size or eltype.
struct MatvecOnly
    matrix::Matrix{Float64}
end
LinearAlgebra.mul!(u, A::MatvecOnly, v) = mul!(u, A.matrix, v)

struct IntegerResidualIdentity end
LinearAlgebra.ldiv!(u::Vector{Bool}, ::IntegerResidualIdentity, v::Vector{Int}) = copyto!(u, v)

function test()
    return @testset "Product workspace and compatibility" begin
        for T in (Float32, Float64, ComplexF64, Float64x2, Dual64)
            A = spdiagm(-1 => fill(-one(T), 3), 0 => fill(T(4), 4), 1 => fill(-one(T), 3))
            M1 = JacobiPreconditioner(A)
            M2 = JacobiPreconditioner(spdiagm(0 => fill(T(5), 4)))
            p = ProductPreconditioner(A, M1, M2)
            v = [input(T, i) for i in 1:4]
            original = copy(v)
            u = similar(v)
            expected = reference(p, u, v)
            @test p.workspace !== nothing
            workspace = p.workspace
            first, residual = workspace.first, workspace.residual
            @test ldiv!(u, p, v) === u
            @test u ≈ expected
            @test v == original
            @test ldiv!(p, v) === v
            @test v ≈ expected
            v .= original
            @test ldiv!(v, p, v) === v
            @test v ≈ expected
            @test p.workspace === workspace
            @test workspace.first === first
            @test workspace.residual === residual
        end

        A = [4.0 -1 0 0; -1 4 -1 0; 0 -1 4 -1; 0 0 -1 4]
        M1, M2 = VectorOutputScale(0.25), VectorOutputScale(0.2)
        p = ProductPreconditioner(; A, M1, M2)
        Typed = ProductPreconditioner{typeof(A), typeof(M1), typeof(M2)}
        for q in (Typed(A, M1, M2), Typed(; A, M1, M2))
            @test q isa Typed
            @test q.workspace !== p.workspace
            @test q.workspace.first !== p.workspace.first
            @test q.lock !== p.lock
        end

        @testset "Mixed types and optional prototype" begin
            for (Tu, Tv) in ((Float32, Float64), (Float64, Float32), (ComplexF64, ComplexF64))
                v = [input(Tv, i) for i in 1:4]
                u = zeros(Tu, 4)
                expected = reference(p, u, v)
                @test ldiv!(u, p, v) === u
                @test u ≈ expected
            end
            v = ComplexF64[1 + im, 2 - im, 3 + im, 4 - im]
            q = ProductPreconditioner(A, M1, M2; prototype = v)
            @test eltype(q.workspace.first) == ComplexF64
            u = similar(v)
            @test ldiv!(u, q, v) ≈ reference(q, u, v)
        end

        @testset "Subtraction promotion" begin
            q = ProductPreconditioner(Matrix{Bool}(I, 4, 4), I, IntegerResidualIdentity())
            v = Bool[true, false, true, false]
            @test q.workspace === nothing
            @test ldiv!(similar(v), q, v) == v
            @test ldiv!(q, copy(v)) == v
        end

        @testset "Views, overlap and matrix right-hand sides" begin
            v = view(collect(1.0:6.0), 2:5)
            expected = reference(p, copy(v), v)
            @test ldiv!(p, v) === v
            @test v ≈ expected
            q = ProductPreconditioner(A, Diagonal(fill(4.0, 4)), Diagonal(fill(5.0, 4)))
            parent = collect(1.0:6.0)
            u, v = view(parent, 2:5), view(parent, 1:4)
            expected = reference(q, u, v)
            @test ldiv!(u, q, v) === u
            @test u ≈ expected
            v = reshape(collect(1.0:8.0), 4, 2)
            u = similar(v)
            expected = reference(q, u, v)
            @test ldiv!(u, q, v) === u
            @test u ≈ expected
            @test ldiv!(q, v) === v
            @test v ≈ expected
        end

        @testset "Matrix-free operator and empty inputs" begin
            q = ProductPreconditioner(MatvecOnly(A), M1, M2)
            @test q.workspace === nothing
            v, u = ones(4), zeros(4)
            @test ldiv!(u, q, v) ≈ reference(q, u, v)
            q = ProductPreconditioner(MatvecOnly(A), M1, M2; prototype = v)
            @test q.workspace !== nothing
            @test ldiv!(u, q, v) ≈ reference(q, u, v)
            q = ProductPreconditioner(spzeros(0, 0), I, I)
            @test isempty(ldiv!(Float64[], q, Float64[]))
            @test isempty(ldiv!(q, Float64[]))
        end

        @testset "Failure releases the workspace lock" begin
            q = ProductPreconditioner(A, M1, FailOnce(M2, Ref(true)))
            v, u = ones(4), fill(7.0, 4)
            @test_throws ErrorException ldiv!(u, q, v)
            @test u == fill(7.0, 4)
            @test !islocked(q.lock)
            @test ldiv!(u, q, v) ≈ reference(p, u, v)
            @test_throws DimensionMismatch ldiv!(zeros(3), q, v)
            @test !islocked(q.lock)
        end

        @testset "Shared product across yielding tasks" begin
            inputs = [fill(Float64(i), 4) for i in 1:4]
            expected = [reference(p, v, v) for v in inputs]
            results = Vector{Vector{Float64}}(undef, 4)
            @sync for i in 1:4
                Threads.@spawn begin
                    v = inputs[i]
                    results[i] = if isodd(i)
                        ldiv!(similar(v), p, v)
                    else
                        ldiv!(p, copy(v))
                    end
                end
            end
            @test results ≈ expected
            @test !islocked(p.lock)
        end
    end
end

test()

end
