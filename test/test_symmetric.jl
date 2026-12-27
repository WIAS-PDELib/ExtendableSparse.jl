module test_symmetric
using Test
using ExtendableSparse
using ExtendableSparse: sprand_sdd!
using LinearAlgebra

##############################################
function test_symm(n, uplo)
    A = ExtendableSparseMatrix(n, n)
    sprand_sdd!(A)
    b = rand(n)
    flush!(A)
    SA = Symmetric(A, uplo)
    Scsc = Symmetric(A.cscmatrix, uplo)

    return SA \ b ≈ Scsc \ b
end

##############################################
function test_hermitian(n, uplo)
    A = ExtendableSparseMatrix{ComplexF64, Int64}(n, n)
    sprand_sdd!(A)
    flush!(A)
    A.cscmatrix.nzval .= (1.0 + 0.01im) * A.cscmatrix.nzval
    b = rand(n)
    HA = Hermitian(A, uplo)
    Hcsc = Hermitian(A.cscmatrix, uplo)
    return HA \ b ≈ Hcsc \ b
end

function test(; gpl = ExtendableSparse.USE_GPL_LIBS)
    return @testset "Symmetric and Hermitian solver support" begin
        for n in (3, 30, 300), uplo in (:U, :L)
            if gpl
                @test test_symm(n, uplo)
                @test test_hermitian(n, uplo)
            else
                # SuiteSparse solvers are unavailable in non-GPL Julia builds.
                @test_skip test_symm(n, uplo)
                @test_skip test_hermitian(n, uplo)
            end
        end
    end
end

test()

end
