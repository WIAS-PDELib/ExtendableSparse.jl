# Tests and benchmarks

The default `Pkg.test()` suite runs small correctness and regression fixtures.
Limit repetition loops and parameter sweeps to **20 cases**, including Cartesian
combinations. Sample value/index types across backends instead of multiplying
every option. This limits cases, not the number of assertions in a case.

Keep the checks for distinct behavior: empty and rectangular matrices, generic
number/index types, pending entries, storage independence, structural and
fixed-pattern updates, and single-/multithreaded operation. An overflow fixture
may need more data entries (127 for Int8); that is not 127 repeated tests.

Timing workloads are opt-in and are not included by `alltests.jl`:

```julia
# In an environment with the package and its test dependencies:
include("test/benchmark_construction.jl")
BenchmarkConstruction.main()

include("test/benchmark_mt_flush.jl")
BenchmarkMTFlush.main()

include("test/benchmark_product_preconditioner.jl")
BenchmarkProductPreconditioner.main()

include("test/benchmark_csc_bulk_loading.jl")
BenchmarkCSCBulkLoading.main()
```

The construction benchmark retains the larger 1D/2D/3D problems, with at most
20 samples per timing. The MT-flush benchmark intentionally uses many repeated
calls for measuring very short operations. Benchmarks report measurements;
wall-clock ratios are not correctness assertions.
The product-preconditioner benchmark uses at most 20 samples to compare both
`ldiv!` forms and complete CG solves with the allocating implementation before #16.
The CSC bulk-loading benchmark compares both linked-list backends with incremental
insertion on six distributions, at most 20 samples per timing.
