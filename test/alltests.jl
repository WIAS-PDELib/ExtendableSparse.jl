using Aqua, ExplicitImports

using LinearAlgebra
using SparseArrays
using ExtendableSparse
using Printf
using MultiFloats
using ForwardDiff
using Random

function Random.rand(
        rng::AbstractRNG,
        ::Random.SamplerType{ForwardDiff.Dual{T, V, N}}
    ) where {T, V, N}
    return ForwardDiff.Dual{T, V, N}(rand(rng, T))
end

Random.seed!(1234)


@testset "ExplicitImports" begin
    @test ExplicitImports.check_no_implicit_imports(ExtendableSparse) === nothing
    @test ExplicitImports.check_all_explicit_imports_via_owners(ExtendableSparse) === nothing
    @static if VERSION >= v"1.11.0"
        @test ExplicitImports.check_all_explicit_imports_are_public(
            ExtendableSparse,
            ignore = (
                :AbstractSparseMatrixCSC,
                :getcolptr,
                :getrowval,
                :getnzval,
                :indtype,
            )
        ) === nothing
    end
    @test ExplicitImports.check_no_stale_explicit_imports(ExtendableSparse) === nothing
    @test ExplicitImports.check_all_qualified_accesses_via_owners(ExtendableSparse) === nothing
    @test ExplicitImports.check_all_qualified_accesses_are_public(
        ExtendableSparse,
        ignore = (
            :AbstractSparseMatrixCSC,
            :AbstractTriangular,
            :getcolptr,
            :getrowval,
            :getnzval,
            :Forward,
            :USE_GPL_LIBS,
            :_checkbuffers,
            :print_array,
            :sparse!,
            :indtype,
            :AbstractFactorization,
            :require_one_based_indexing,
            # Base's output-type inference helper is not marked public.
            :promote_op,
        )
    ) === nothing
    @test ExplicitImports.check_no_self_qualified_accesses(ExtendableSparse) === nothing
end

@testset "Aqua" begin
    Aqua.test_all(ExtendableSparse)
end

@testset "UndocumentedNames" begin
    if isdefined(Docs, :undocumented_names) # >=1.11
        @test isempty(Docs.undocumented_names(ExtendableSparse))
    else
        @test_skip isempty(Docs.undocumented_names(ExtendableSparse))
    end
end


@testset "Parallel" begin
    include("test_parallel.jl")

    for Tm in (STExtendableSparseMatrixCSC, MTExtendableSparseMatrixCSC)
        for N in (64, 256)
            test_parallel.test_correctness_build_seq(N, Tm, dim = 2)
        end
    end

    for N in (64, 256)
        Tm = MTExtendableSparseMatrixCSC
        test_parallel.test_correctness_update(N, Tm; dim = 2, allnp = (2, 4))
        test_parallel.test_correctness_build(N, Tm; dim = 2, allnp = (2, 4))
        test_parallel.test_correctness_mul(N, Tm; dim = 2, allnp = (2, 4))
    end
end

@testset "MT multiplication" begin
    include("test_mt_multiplication.jl")
end

@testset "MT flush" begin
    include("test_mt_flush.jl")
end

@testset "Partition validation" begin
    include("test_partition_validation.jl")
end

@testset "Constructors" begin
    include("test_constructors.jl")
end

@testset "CSC bulk loading" begin
    include("test_csc_bulk_loading.jl")
end

@testset "Storage accessors" begin
    include("test_storage_accessors.jl")
end

@testset "Extension types" begin
    include("test_extension_types.jl")
end

@testset "Copy-Methods" begin
    include("test_copymethods.jl")
end

@testset "Updates" begin
    include("test_updates.jl")
end

@testset "Dictionary extension" begin
    include("test_dictionary_extension.jl")
end

@testset "DILNKC reset" begin
    include("test_dilnkc_reset.jl")
end

@testset "Extension safety" begin
    include("test_extension_safety.jl")
end

@testset "Assembly" begin
    include("test_assembly.jl")
end

@testset "Operations" begin
    include("test_operations.jl")
end

@testset "Matrix sums" begin
    include("test_sum.jl")
end

@testset "fdrand" begin
    include("test_fdrand.jl")
end

@testset "fdrand numeric refresh" begin
    include("test_fdrand_reset.jl")
end

@testset "Backslash" begin
    include("test_backslash.jl")
end

@testset "Dirichlet" begin
    include("test_dirichlet.jl")
end

@testset "Dirichlet missing diagonals" begin
    include("test_dirichlet_missing.jl")
end

@testset "LinearSolve" begin
    include("test_linearsolve.jl")
end

@testset "Preconditioner builders" begin
    include("test_preconbuilders.jl")
end

@testset "Symmetric" begin
    include("test_symmetric.jl")
end

@testset "Block" begin
    include("test_block.jl")
end

@testset "Jacobi" begin
    include("test_jacobi.jl")
end

@testset "Point blocks" begin
    include("test_pointblock.jl")
end

@testset "Product" begin
    include("test_prod.jl")
end

@testset "Product workspace" begin
    include("test_product_workspace.jl")
end
