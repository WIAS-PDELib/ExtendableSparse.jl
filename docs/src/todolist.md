# Prioritized correctness and performance improvements

Review date: **2026-12-27**. Source baseline: **`bfc8618`**, package version
2.5.1. Completed fixes are marked **Solved** below; other items remain a review
backlog.

The review covers `src/`, `ext/`, the tests, and CI configuration, and
re-evaluates [the older suggestions](../../quarry/suggestions.md).
Other quarry material was not reviewed.

## Evidence and priorities

- **P1:** incorrect numerical results, unsafe array access, or broken common API.
- **P2:** additional correctness gaps and worthwhile performance improvements.
- **P3:** benchmark-dependent optimization or lower-impact interface cleanup.
- **Verified:** reproduced with focused Julia executions.
- **Inspection:** supported by source inspection, but not separately reproduced.
- **Benchmark:** a candidate requiring comparative measurement, not an established speedup.

At the review baseline, the existing suite **passed all 492 checks** on Julia
**1.14.0-rc2**.
Focused checks used a Kaimon session with **20 threads** and exposed cases missing
from that suite. Allocation observations below are warmed measurements in that
session, not portable performance guarantees. Other Julia versions and a
documentation build were not run.

Items are ordered by importance, considering severity, affected code paths, and
the strength of the evidence. Keep fixes non-breaking where possible.
Problem descriptions and source line numbers refer to the review baseline;
**Solved** notices describe the implemented changes.

P1 completion checks: **1,709 full-suite checks passed** on Julia 1.14.0-rc2 with
20 threads. Focused regressions for items 1–5 also passed with one thread, and
default-builder construction was checked without loading LinearSolve.

## Remaining-backlog assessment — 2026-12-28

The remaining unsolved items were reassessed with source inspection and warmed
microbenchmarks in a 20-thread Julia 1.14.0-rc2 session. The timing and
allocation observations below are relative measurements, not portable
thresholds.

- **Item 18 is now fixed** (2026-12-31). A linear bulk CSC loader removes the
  quadratic per-column lookup in both LNK and DILNKC constructors; its shared
  validation and benchmark comparing both backends with incremental insertion
  are recorded below.
- **Item 16 is now fixed** (2026-12-30). Product-owned, lock-protected scratch
  vectors remove hot-path allocations; compatibility fallbacks and complete
  Krylov-solve measurements are recorded below.
- **Item 15 is now fixed** (2026-12-30). Clean MT flushes allocate zero bytes,
  and real merges reuse built-in extension storage; measurements are below.
- **Item 19 has the largest unmeasured broad upside.** Enabling a correct direct
  DILNKC merge has ~2.4–3.2× flush-time potential based on comparison with the
  existing ST direct merge; sort and lookup tuning still need profiling.
- **Item 17 is useful but moderate.** Avoiding partition copies can improve
  cheap factors by ~1.4–2× and greatly reduce allocations; for block Jacobi
  `BSize=4`, nested threading in `JacobiPreconditioner` dominates the measured
  cost.
- **Item 14 is now fixed** (2026-12-28). It was a trivial immediate cleanup
  with little runtime impact compared to its user-visible unwanted timing
  output.
- **Items 20–23 have no direct production performance gain.** Item 20 is an
  experimental API correctness issue; item 22 should precede item 19 tuning.

Recommended remaining priority order: **19, 17, 20, 21–23**
(items 14–16 and 18 are solved).

## P1 — solved

### 1. Remove the shared scratch matrix from threaded block Jacobi construction

**Solved — 2026-12-27.** Each iteration constructs an immutable block; matrix,
block-size, and vector dimensions are checked. Regression: `test/test_jacobi.jl`.

**Correctness · Verified**

Location: `src/preconditioners.jl:27-51`.

The mutable `block` array is allocated outside `Threads.@threads`. Every iteration
writes to it while other iterations may be filling or inverting it. Consequently,
the stored inverse can belong to another block or combine several blocks.
A focused check with 2,000 distinct diagonal blocks of size four produced **1,954
incorrect inverse blocks** in one run.

- [x] Construct each small block directly as an immutable `SMatrix`, or give each
      task its own scratch storage. Do not share scratch by an assumed stable
      thread ID.
- [x] Compare every inverse against its independently computed reference for
      many *different* blocks with one and multiple threads.
- [x] Validate square shape and positive block size before entering unchecked
      loops; add dimension checks to Jacobi `ldiv!` as well.

### 2. Make multithreaded multiplication dimension-safe and correct for its advertised inputs

**Solved — 2026-12-27.** Vector multiplication checks dimensions, promotes output
storage, and supports scaled `mul!`; matrix right-hand sides use the CSC kernels.
Regression: `test/test_mt_multiplication.jl`.

**Correctness and safety · Verified; unsafe-access risk from inspection**

Location: `src/genericmtextendablesparsematrixcsc.jl:204-230`.

The `AbstractVecOrMat` method uses vector-style linear indexing even for matrix
right-hand sides. For `A = diagm([0.5, 2.0])` and
`X = [1.0 3.0; 2.0 4.0]`, it returns `[0.5 0.0; 4.0 0.0]`, not
`[0.5 1.5; 4.0 8.0]`. There are no shape checks before `@inbounds` accesses.
An oversized output is silently accepted; undersized arrays can lead to unsafe
access and were deliberately not tested.

The allocating `*` method also uses `similar(x)`, giving the input's length and
element type rather than the result's. Multiplying a floating-point matrix by an
integer vector can therefore raise `InexactError`.

- [x] Check input/output axes and dimensions before mutating the output.
- [x] Separate vector and matrix methods. Implement all right-hand sides, or
      delegate matrix multiplication to the flushed CSC implementation.
- [x] Allocate an output of length `size(A, 1)` with the appropriate promoted
      multiplication/accumulation type, following SparseArrays conventions.
- [x] Test rectangular matrices, several right-hand sides, mixed numeric types,
      invalid dimensions, and the five-argument `mul!` interface.

### 3. Correct the row/column reversal in point-block conversion

**Solved — 2026-12-27.** CSC coordinates retain their orientation inside and
between blocks; invalid shapes and block sizes are rejected. Nonsymmetric real
and complex round trips and block-ILU application are tested in
`test/test_pointblock.jl`.

**Correctness · Verified**

Locations: `src/preconditioners.jl:81-105`,
`src/preconbuilders.jl:29-35`.

`pointblock` treats CSC column `i` as a row and stored row `j` as a column, both
within blocks and in the block matrix. A nonsymmetric matrix
`[0.0 2.0; 3.0 0.0]` becomes the single block `[0.0 3.0; 2.0 0.0]`.
This also affects `ILUZeroPreconBuilder(blocksize > 1)`. Symmetric test matrices
hide the error.

- [x] Map CSC rows to block rows and CSC columns to block columns.
- [x] Validate square shape, positive block size, and exact divisibility.
- [x] Round-trip a nonsymmetric matrix with several blocks and compare block-ILU
      application with a correctly constructed block reference.

### 4. Preserve matrix dimensions and validate shapes in `sum`

**Solved — 2026-12-27.** Summation validates a common shape and passes it explicitly
to CSC construction; empty collections raise a documented `ArgumentError`.
Regression: `test/test_sum.jl`.

**Correctness · Verified**

Location: `src/abstractextendablesparsematrixcsc.jl:376-401`.

`_sum` calls `sparse!(I, J, V)` without explicit matrix dimensions. Summing two
`4 × 5` matrices containing only entry `(1, 1)` returns a `1 × 1` matrix;
summing two empty `4 × 5` matrices returns `0 × 0`. Incompatible matrix sizes
are accepted when their stored coordinates happen to fit.

- [x] Establish a common `(m, n)`, reject incompatible shapes with
      `DimensionMismatch`, and pass dimensions explicitly to `sparse!`.
- [x] Define and test the behavior of an empty vector of matrices; do not infer
      a matrix shape from coordinates or element type alone.
- [x] Cover trailing empty rows/columns, rectangular inputs, all-zero inputs,
      stored zeros, duplicate coordinates, and mixed value/index types.

### 5. Preserve requested value/index types in `similar` and generic constructors

**Solved — 2026-12-27.** Shared typed extension construction preserves backend
identity across ST/MT allocation paths, including type-changing `similar`.
All three supplied backends are covered by `test/test_extension_types.jl`.

**Correctness · Verified**

Location: `src/genericextendablesparsematrixcsc.jl:22-54`.

`similar(A, T)` reuses `Tm`, which can already be a concrete extension type with
the *old* value type. For example, `similar(ExtendableSparseMatrix(2, 2),
ComplexF64)` has complex CSC storage but a `SparseMatrixLNK{Float64, Int64}`
extension; inserting `1 + im` raises `InexactError`.

Likewise, constructing
`GenericExtendableSparseMatrixCSC{SparseMatrixLNK, ComplexF64, Int32}(2, 2)`
creates a default Float64/Int extension instead of the requested types.

- [x] Introduce a shared extension-construction/retyping interface that preserves
      the backend while consistently selecting value and index types.
- [x] Use it in constructors, `similar`, reset, and flush allocation paths.
- [x] Test inserting and flushing values after a type-changing `similar`, not
      just the reported `eltype`.

### 6. Repair preconditioner-builder defaults and complete the solve interface

**Solved — 2026-12-27.** Defaults defer UMFPACK selection to the optional
LinearSolve extension, and the wrapper supports both `ldiv!` interfaces.
Regression: `test/test_preconbuilders.jl`, including the documented block-builder
example. Construction without LinearSolve was also checked separately.

**Correctness · Defaults and solve interfaces verified**

Locations: `src/preconbuilders.jl:7-16,50-79`,
`ext/ExtendableSparseLinearSolveExt.jl:8-23`,
`src/preconditioners.jl:168-197`.

`LinearSolvePreconBuilder()` raises `UndefVarError` for
`UMFPACKFactorization`; `BlockPreconBuilder()` references the removed/undefined
`UMFPACKPreconBuilder`. A caller importing LinearSolve does not introduce those
bindings inside ExtendableSparse.

The LinearSolve extension defines only three-argument `ldiv!` for its wrapper,
whereas the two-argument block-preconditioner path calls `ldiv!(factor, v)`.
This needs an explicit compatibility check and, where absent, an implementation.
At review time, LinearSolve was not available in the focused REPL environment.
The new regression test exercises the extension in the optional-dependency test
environment.

- [x] Resolve optional-package defaults through the extension without making
      LinearSolve a mandatory dependency. Keep explicit-method construction.
- [x] Provide/test both `ldiv!(u, P, v)` and `ldiv!(P, v)` for supported wrappers.
- [x] Test default constructors, the documented block-builder example, and
      in-place block application in the optional-dependency test environment.

## P2 — correctness and regression coverage

Items **7–13 are solved**. Items 7–12 passed 2,981 full-suite checks and their
1,272 focused regressions also passed with one thread. Item 13 strengthens the
suite further; verification details are recorded below. Items 14–16 are also
solved; the remaining P2/P3 work starts at item 17.

### 7. Validate partition invariants before parallel work

**Solved — 2026-12-27.** Boundary and block partitions are validated, caller-owned
partition vectors are copied, and invalid extension IDs are rejected.
`partitioning!(...; check=true)` checks row conflicts in the current structure;
repeat it after structural additions. Regression: `test/test_partition_validation.jl`.

**Correctness and safety · Invalid partitions verified; race risks from inspection**

Locations: `src/genericmtextendablesparsematrixcsc.jl:28-45,167-230`,
`src/preconditioners.jl:143-197`.

`partitioning!` accepts incomplete, nonmonotone, or out-of-range boundaries.
A two-column diagonal matrix with `colparts = [1, 2]`, `partnodes = [1, 2]`
silently omits the second column during multiplication.

`BlockPreconditioner` checks only the sum of partition lengths, merely logs an
error on a mismatch, and does not check duplicates or coverage. For a three-row
matrix it accepts `[[1, 2], [2]]`: one unknown is omitted and two threads can
write the same output entry.

- [x] Validate partition counts, coverage, ranges, uniqueness, and factorization
      vector lengths; throw informative exceptions instead of continuing.
- [x] Document that MT updates to existing CSC entries are not atomic and require
      conflict-free scheduling; extension partition IDs alone do not ensure it.
- [x] Provide an optional structural check that same-color column partitions do
      not write common output rows. Define how structural changes invalidate it.
- [x] Avoid accidental mutable partition sharing in `similar`, or document it.

### 8. Fix dictionary-extension cancellation and CSC coordinate copying

**Solved — 2026-12-27.** Existing dictionary entries receive zero results, CSC
merge coordinates retain row/column orientation, and all merge inputs must have
matching dimensions. Regression: `test/test_dictionary_extension.jl`.

**Correctness · Verified**

Location: `src/sparsematrixdict.jl:97-104,179-212`.

`updateindex!` does not write a zero result back over an existing entry:
setting `(1, 1)` to `1.0` and updating by `-1.0` leaves it at `1.0`.
The multi-extension `sum` method copies existing CSC coordinates as
`I = column`, `J = row`, transposing that contribution. Nonsymmetric square
inputs give wrong values; rectangular inputs can fail bounds validation.

- [x] Update existing dictionary entries even when the new value is zero,
      while retaining the documented zero-insertion policy.
- [x] Correct the CSC coordinate mapping and validate extension dimensions.
- [x] Test cancellation and mixed old/new entries across multiple flushes in both
      single-threaded and MT wrappers using the dictionary backend.

### 9. Repair DILNKC reset and typed conversion

**Solved — 2026-12-27.** Reset clears column heads and initializes values with
their value type; both CSC conversions use matching value/index types.
Regression: `test/test_dilnkc_reset.jl`, including matrix-valued entries.

**Correctness · Verified**

Location: `src/sparsematrixdilnkc.jl:70-72,451-475`.

`reset!` evaluates a type assertion on `m.colstart` but never clears the
dictionary. Old column pointers survive while their backing arrays are replaced.
Resetting and reinserting into a one-entry matrix reproducibly creates a
self-referencing list link, making later traversal liable to hang.
The value buffer is also initialized as `zeros(Ti, 10)` rather than `zeros(Tv, 10)`.

Standalone `sparse`/`SparseMatrixCSC` conversion creates a Float64/Int CSC operand
with `spzeros(m, n)`, but the active merge method requires matching value/index
types. Conversion of a `SparseMatrixDILNKC{Float32, Int}` already fails.

- [x] Clear `colstart` and consistently initialize value storage with `Tv`.
- [x] Create empty CSC storage with the extension's value/index types.
- [x] Test reset–reinsert–lookup–conversion cycles, including more than ten
      original entries and nondefault numeric/index types.
- [x] Fix reset before reusing extension objects as a performance optimization.

### 10. Handle missing diagonal entries in Dirichlet elimination

**Solved — 2026-12-27.** Missing unit diagonals are inserted after shape/marker
validation. The copying variant preserves shared patterns only when no insertion
is needed. Regression: `test/test_dirichlet_missing.jl`.

**Correctness · Verified**

Location: `src/sparsematrixcsc.jl:124-165`.

The implementation only replaces *existing* diagonal entries. A marked row with
no stored diagonal is zeroed without inserting the promised unit diagonal.
For a `2 × 2` matrix containing only entry `(1, 2)`, marking node 1 produces the
zero matrix rather than a matrix with `(1, 1) == 1`.

- [x] Either insert missing unit diagonals or explicitly validate/document a
      stored-diagonal precondition and fail before mutation.
- [x] Validate square shape and marker length before any writes.
- [x] Preserve the documented shared-pattern behavior of the copying variant:
      detach the structure if insertion is needed, rather than altering the
      original matrix through shared index arrays.
- [x] Test missing diagonals, invalid markers, and all/none marked.

### 11. Check low-level linked-list bounds before mutation and clarify capacity limits

**Solved — 2026-12-27.** All supplied extensions check logical indices. Shared
linked-list insertion helpers validate counts and convert values before linking
entries; exhausted narrow-index capacity raises `OverflowError` without changing
the logical matrix. Regression: `test/test_extension_safety.jl`.

**Correctness · Verified**

Location: `src/sparsematrixlnk.jl:160-178,219-260`;
also review DILNKC counters and dictionary accessors.

LNK `updateindex!`/`rawupdateindex!` inspect and modify the first-column slot
before calling the bounds-checking `findindex`. A first insertion with row zero
can increase `nnz` while leaving an invisible entry. Default ST wrapper access
checks the CSC bounds first, but direct extension access remains broken.

Small index types constrain both nonzero counts and internal list slots. In a
`2 × 100` Int8 LNK matrix, insertion fails at only 55 stored entries because
the head slots also consume index space. This is unrelated to allocating ten
zeros.

- [x] Check logical row/column bounds before fast paths or dictionary writes.
- [x] Check representability/counter capacity before changing list metadata;
      document internal-slot limits for narrow index types.
- [x] Test failure atomicity, first insertion, zero-sized matrices, and explicit
      Int32/Int8 cases. Do not remove checks speculatively.

### 12. Make repeated `fdrand!` obey a consistent reset contract

**Solved — 2026-12-27.** Numeric refresh zeros stored values without discarding
patterns or partitioning; wrapper entries are flushed first. The default additive
update supports unflushed MT assembly. Regression: `test/test_fdrand_reset.jl`,
covering dense/CSC/tridiagonal matrices, all supplied extensions, and ST/MT wrappers.

An illustrative warmed ten-sample check with 1,000 unknowns measured first ST
assembly separately from fixed-pattern refresh, checking numerical equality after
each. First assembly allocated 214,544 bytes; refresh allocated zero. Fastest
observations were 54.682 µs and 15.697 µs respectively; these are workload/session
observations, not portable performance guarantees or timing-test thresholds.

**Correctness and performance · Verified**

Location: `src/sprand.jl:58-87`.

The docstring promises to zero entries before assembly, but the
`AbstractSparseMatrixExtension` branch does nothing. Two deterministic calls on
the same LNK extension double its values instead of reproducing the matrix.
Conversely, the extendable-wrapper branch calls `reset!`, discarding a reusable
sparsity pattern even when only a numeric refresh is intended.

- [x] Distinguish an empty-structure reset from zeroing existing values and apply
      the documented operation consistently across supported backends.
- [x] Test two consecutive calls on CSC, each extension, and each wrapper.
- [x] Benchmark first assembly and fixed-pattern updates separately; do not
      accidentally benchmark accumulation on uncleared extension storage.

### 13. Close tests that currently exercise the wrong path or no correctness property

**Solved — 2026-12-27.** Block solves use the configured block iteration and assert
that its builder ran. MT updates retain the existing CSC object/pattern, check
that no entries are pending before flush, and compare complete matrices in the
correct node order. Small deterministic copy tests assert values, pending-entry
inclusion, storage independence, and independent mutations.

CI explicitly includes Julia 1.10 and one/four-thread jobs. Non-GPL solver cases
and the unavailable pre-1.11 documentation API report skips rather than passes.
The non-GPL skip branch was checked separately (12 skips, zero passes).
The full suite passed **4,912 checks** on Julia 1.14.0-rc2 with both one and 20
threads.
Julia 1.10 CI jobs are configured, not locally executed.

**Regression coverage · Verified**

Locations: `test/test_linearsolve.jl:109-123`,
`test/test_parallel.jl:39-65,75-98`, `test/test_copymethods.jl:13-33`,
`test/alltests.jl`, `.github/workflows/ci.yml`.

- [x] In the block-preconditioning test, use the constructed block-preconditioned
      `iteration`; the actual `solve` currently uses the unwrapped `precs`.
- [x] In the MT update test, do not call `reset!` immediately before the purported
      existing-pattern update: that removes the pattern being tested.
- [x] Compare complete matrices after accounting for node permutations, not only
      sorted nonzero values, which can hide incorrect coordinate placement.
- [x] Test copy equality and independence. The current copy test always returns
      `true` and checks no copy semantics.
- [x] Add the regressions above and a one-thread/multithread test matrix. Retain
      testing of the actual minimum supported Julia version (1.10), rather than
      relying exclusively on the moving `lts` label.
- [x] Report genuine unsupported cases with `@test_skip`, not passing `true`.

## P2 — performance improvements

Items **14–16 and 18 are solved**. Item 17 remains open.

### 14. Remove unconditional timing from production summation

**Solved — 2026-12-28.** Removed the production `@time` from `_sum`; summation is
now silent, with timing left to benchmarks. Regression: `test/test_sum.jl`.

**Performance and output behavior · Verified**

Location: `src/abstractextendablesparsematrixcsc.jl:404`.

Every `_sum` ran an `@time` loop and printed timing output. The macro has been
removed from library code; timing belongs in a separate benchmark workload.

### 15. Make a clean MT flush cheap and reuse extension capacity

**Solved — 2026-12-30.** Clean flushes return immediately without replacing CSC,
extension objects, or the extension vector. After a successful merge, only
nonempty extensions are cleared. DILNKC retains its arrays and column dictionary;
the dictionary backend clears its dictionary in place. Custom backends retain
the constructor-based fallback, without a new required `reset!` method.
Retained capacity follows the assembly high-water mark; `reset!(A)` still
recreates storage and discards the CSC pattern as before.
Regressions: `test/test_mt_flush.jl`, `test/test_dilnkc_reset.jl`.

Verification: **7,216 full-suite checks passed** on Julia 1.14.0-rc2.
The MT flush, DILNKC reset, and MT multiplication regressions also passed
**2,624 checks** on Julia 1.10.14 with one thread.

**Performance · Correctness and warmed allocations verified**

Location: `src/genericmtextendablesparsematrixcsc.jl:114-127`.

At the review baseline, even when no entries were pending, `flush!`
reconstructed every extension and the extension vector. Since `sparse`, `nnz`,
`nonzeros`, and each MT multiplication can invoke it, this penalized reads and
iterative solves. A clean three-partition `10 × 10` matrix allocated
**2,192 bytes** per warmed flush in the focused check; the ST clean flush
allocated zero.

- [x] Return immediately when all extensions are empty.
- [x] After a real merge, reset/reuse correctly implemented extension storage
      rather than replacing every buffer and dictionary.
- [x] Measure allocations and repeated matvec time at several partition counts,
      with no pending entries and with intermittent structural additions.

**2026-12-28 benchmark:** with 20 partitions, a clean `flush!` allocated
**12,064 bytes** and took ~1.7 µs; a clean `mul!` allocated **19,442 bytes** and
took ~37–42 µs. Thus the clean flush accounts for ~4% of matvec time and about
60% of its allocations; the immediate-return guard is the high-value first step.

**2026-12-30 before/after measurements:** baseline `4cb6a8f` versus this fix,
Julia 1.14.0-rc2 with 20 threads, `1000 × 1000` block-tridiagonal matrices.
Values are the minima of five warmed batches, not CI limits or portable
speedup guarantees. Clean kernels use 1000 calls per batch.

| Partitions | Clean flush bytes, before → after | Clean matvec bytes, before → after | Clean matvec µs, before → after | Intermittent matvec bytes, before → after | Intermittent matvec µs, before → after |
| --- | --- | --- | --- | --- | --- |
| 1 | 656 → 0 | 8032 → 7376 | 23.7 → 22.7 | 22314 → 21621 | 30.3 → 26.6 |
| 4 | 2464 → 0 | 9840 → 7376 | 25.7 → 22.6 | 24270 → 21658 | 28.5 → 28.5 |
| 20 | 12064 → 0 | 19440 → 7376 | 30.0 → 24.8 | 34677 → 21877 | 33.7 → 29.2 |

Clean `sparse(A)` likewise allocates zero bytes at every partition count.
The remaining clean-matvec allocations come from threaded task scheduling.
Intermittent batches add ten distinct structural entries per partition, each
followed by ten matvecs (one merging and nine clean). Their per-matvec figures
include one baseline CSC copy per 100 matvecs; five such workloads form a batch.
Timing changes, especially at four partitions, should not be overinterpreted.

Reproduce without extra dependencies:
`include("test/benchmark_mt_flush.jl"); BenchmarkMTFlush.main()`.
This standalone workload checks the resulting matrix and matvec, but is not
included in ordinary CI tests.

### 16. Reuse product-preconditioner work vectors

**Solved — 2026-12-30.** Products own two reusable dense vectors and a lock.
The matvec buffer is overwritten by the residual only when subtraction preserves
its container/element type. Both `ldiv!` forms reuse this storage for matching
vectors; factors still receive distinct input and output buffers.
An optional `prototype` selects a different workspace type/size. Mixed types,
views, matrix right-hand sides, and metadata-free operators retain the allocating
fallback, including its residual promotion and copied two-argument output.
Existing positional, keyword, and three-type-parameter constructors are retained.
Calls sharing one product are serialized; separate products own independent
workspaces. Regression: `test/test_product_workspace.jl` (96 checks; sweeps
remain below 20 cases).

Verification: **2,643 full-suite checks passed** on Julia 1.14.0-rc2.
Julia 1.10.14 with one thread passed **2,638 checks**, with one
unsupported-documentation skip.

**Performance · Correctness, allocations, and complete Krylov solves verified**

Location: `src/preconditioners.jl:226-240`.

At the review baseline, each three-argument `ldiv!` allocated `u1`, `u2`, and
`v - u2`; the two-argument variant added copying. A warmed application to a
1,000-entry Float64 vector with
Jacobi factors allocated **24,216 bytes**.

- [x] Provide reusable workspaces and form the residual in place.
- [x] Preserve supported aliasing, numeric-type behavior, and the meaning of
      two-argument `ldiv!`.
- [x] Keep workspace ownership explicit so sharing a preconditioner across tasks
      does not introduce a new race.
- [x] Track allocations and end-to-end Krylov solve time, not just kernel time.

**2026-12-28 benchmark:** for 1k–10k vectors, current application allocated
**24–240 KB** and took roughly **4–40 µs**; a two-workspace reuse prototype
allocated ~0 bytes and took roughly **1.8–21 µs**, an isolated **~2–4×**
improvement. This kernel runs every Krylov iteration, so end-to-end gains are
worth measuring carefully.

**2026-12-30 benchmark:** Julia 1.10.14, four threads, Float64 tridiagonal CSC
matrices with diagonal 4 and off-diagonals -1, two scalar Jacobi factors.
`test/benchmark_product_preconditioner.jl` compares the original allocating
implementation with this fix in one process. It validates the application and
CG residual, and uses the minimum of at most 20 warmed samples per timing.
Construction and input resets are excluded; construction now retains two
work vectors. These measurements are not CI thresholds or speedup guarantees.

| Vector length | Three-argument bytes, before → after | Two-argument bytes, before → after | Complete CG bytes, before → after |
| --- | --- | --- | --- |
| 1000 | 24384 → 0 | 32512 → 0 | 195840 → 25184 |
| 10000 | 240144 → 0 | 320192 → 0 | 1681776 → 240944 |

After both test runs completed, a separate benchmark run without concurrent
test jobs measured these minimum times:

| Vector length | Three-argument µs, before → after | Two-argument µs, before → after | Complete CG µs, before → after |
| --- | --- | --- | --- |
| 1000 | 5.42 → 3.85 | 6.14 → 3.89 | 57.7 → 48.4 |
| 10000 | 41.2 → 29.3 | 48.9 → 29.4 | 643 → 432 |

The complete solve still allocates its own Krylov vectors; only the product's
per-application temporaries disappear. Unmatched array/type combinations may
still allocate through the compatibility fallback.

### 17. Reduce copying and dynamic dispatch in block-preconditioner application

**Performance · Inspection; benchmark required**

Location: `src/preconditioners.jl:128-197`.

For factors that do not support views, every application allocates copies of
partition vectors; the three-argument path also copies the old output just to
overwrite it. Abstract partition storage and `Vector{Any}` factor storage can
add dynamic dispatch in a repeated solver operation.

- [ ] Reuse per-partition input/output buffers without assuming all factorization
      backends accept views.
- [ ] Use concrete storage or function barriers for homogeneous factors while
      preserving support for heterogeneous factor vectors.
- [ ] Measure contiguous and interleaved partitions, homogeneous and mixed
      factors, and small/large blocks. Include task-scheduling overhead.

**2026-12-28 benchmark:** with cheap `Diagonal` factors, current block
application allocated **89–170 KB** and took ~29–46 µs, compared with ~7 KB and
~23 µs for pre-sliced direct application (**~1.4–2×**). For block Jacobi with
`BSize=4`, nested `Threads.@threads` in `JacobiPreconditioner` dominated the
measured cost, leaving only ~10–20% attributable to copying/dispatch.

### 18. Avoid quadratic CSC-to-linked-list construction

**Solved — 2026-12-31.** Both constructors share a validated linear bulk loader
that preserves dimensions, value/index types, and independent buffers. Canonical
inputs omit explicit stored zeros as incremental insertion does; unsorted rows
or duplicates retain incremental assignment semantics, including a later zero
overwriting a duplicate. Capacity is checked before allocation. Regressions:
`test/test_csc_bulk_loading.jl` (431 checks across both backends, 12 representative
backend/value/index combinations, empty/wide/skewed inputs, spare buffers,
noncanonical and malformed inputs, and narrow-index boundaries).

Verification: **3,074 full-suite checks passed** on Julia 1.14.0-rc2.
Julia 1.10.14 with one thread passed **3,070 checks**, with one
unsupported-documentation broken check.

**Performance · Correctness and benchmark verified**

Locations: `src/sparsematrixlnk.jl:116-126`,
`src/sparsematrixdilnkc.jl:106-116`.

These constructors insert each known CSC entry through `setindex!`, searching
the growing column list repeatedly. A column with `k` stored entries can take
quadratic lookup work even though its complete structure is already known.

- [x] Build column links and values directly in a shared, validated bulk-loading
      helper, targeting linear work in dimensions plus stored entries.
- [x] Decide/test how explicit stored zeros are preserved.
- [x] Benchmark long/skewed columns as well as short FEM-like columns; retain the
      incremental insertion path for ordinary assembly.

**2026-12-28 benchmark:** a linear bulk-loader prototype matched the existing
constructors numerically and reduced `fdrand` CSC conversion from **0.75 ms to
0.33 ms** (2.3×, allocations 4.60 MB → 1.20 MB) for a `100 × 100` 2D grid and
from **0.706 ms to 0.175 ms** (4×, allocations 5.39 MB → 1.29 MB) for a
`20 × 20 × 20` 3D grid. On synthetic columns, `k=4, 16, 64, 256` entries per
column improved by **5.9×, 5.8×, 15×, and 58×**; a single 5000-entry column
improved from **19.7 ms to 17.9 µs** (>1000×). DILNKC showed similar scaling.

**2026-12-31 benchmark:** `test/benchmark_csc_bulk_loading.jl` compares both
backends with the original incremental constructor in one process on Julia
1.10.14 with one thread. Inputs are deterministic, construction is warmed, and
each figure is the minimum of at most 20 samples after isolated execution.
These are local observations, not CI thresholds or portable guarantees.

| Input | Backend | Time before → after | Allocated bytes before → after | Speedup |
| --- | --- | --- | --- | --- |
| short (20 cols × 4) | LNK | 2.72 µs → 0.561 µs | 12,912 → 2,320 | 4.8× |
| short (20 cols × 4) | DILNKC | 3.27 µs → 0.887 µs | 9,232 → 4,320 | 3.7× |
| medium (100 cols × 64) | LNK | 426 µs → 27.0 µs | 711,152 → 153,856 | 15.8× |
| medium (100 cols × 64) | DILNKC | 437 µs → 33.6 µs | 582,560 → 158,912 | 13.0× |
| single long column | LNK | 19.5 ms → 20.1 µs | 526,688 → 120,256 | 970× |
| single long column | DILNKC | 19.8 ms → 23.2 µs | 626,032 → 120,816 | 853× |
| skewed columns | LNK | 19.5 ms → 20.0 µs | 654,752 → 121,792 | 976× |
| skewed columns | DILNKC | 19.8 ms → 24.3 µs | 628,224 → 123,792 | 812× |
| 2D grid | LNK | 1.58 ms → 0.402 ms | 3,835,568 → 1,190,656 | 3.9× |
| 2D grid | DILNKC | 2.07 ms → 0.383 ms | 5,506,352 → 1,470,000 | 5.4× |
| 3D grid | LNK | 1.80 ms → 0.462 ms | 5,454,888 → 1,286,656 | 3.9× |
| 3D grid | DILNKC | 2.18 ms → 0.367 ms | 5,678,448 → 1,566,000 | 5.9× |

The 2D grid has 49,600 stored entries; the 3D grid has 53,600. In all cases
both backends produced matching CSC structure and values before timing.

## P3 — benchmark candidates and interface cleanup

### 19. Tune merge/sort and lookup kernels only after profiling

**Performance · Benchmark**

Locations: `src/sparsematrixlnk.jl:129-144,294-386`,
`src/sparsematrixdilnkc.jl:124-142,267-449`,
`src/genericextendablesparsematrixcsc.jl:145-178`.

- [ ] Benchmark the current QuickSort against Julia's default and a small-column
      strategy on realistic column-length distributions. Do not assume
      InsertionSort or MergeSort is universally faster.
- [ ] Compare the COO merge with a repaired direct merge before enabling the
      currently unused DILNKC direct path. The unused `add_via_COO` path currently
      also swaps old CSC row/column coordinates.
- [ ] Profile lookup cost. Prefer `updateindex!` over `A[i,j] += v` when suitable;
      existing update methods already avoid a separate get/set search.
- [ ] Consider an opt-in fixed-pattern position cache only with a clear
      invalidation rule for flush, reset, insertion, and `dropzeros!`.
- [ ] Add narrowly scoped `@inbounds` only after index/list invariants are checked
      and tests establish safety; measure the gain.

**2026-12-28 benchmark:** on identical patterns, the existing ST direct merge
`lnk + csc` took **0.44 ms / 1.67 MB** for a `100 × 100` 2D grid and
**0.37 ms / 1.78 MB** for a `20 × 20 × 20` 3D grid. The DILNKC COO `sum` path
took **1.04 ms / 4.14 MB** and **1.18 ms / 4.43 MB**, respectively. A correct
direct DILNKC merge therefore has roughly **2.4–3.2×** flush-time and **~2.5×**
allocation potential before sort/lookup tuning.

### 20. Complete or explicitly limit the experimental MT matrix API

**Correctness/interface · Verified**

Locations: `src/genericmtextendablesparsematrixcsc.jl:28-35,110-156`,
`src/abstractextendablesparsematrixcsc.jl:316-345`,
`src/typealiases.jl:8-9`.

The MT `(m, n)` constructor reverses dimensions: requesting `(2, 3)` produces
`(3, 2)`. Generic arithmetic also assumes a constructor from CSC that MT does not
provide: `A + A` raises `MethodError`.

- [ ] Bring rectangular construction into line with Julia's `(rows, columns)`
      convention, with a compatibility note for users relying on the old order.
- [ ] Supply the CSC construction path required by supported arithmetic methods,
      or deliberately narrow/document the experimental interface.
- [ ] Treat refusal to insert with `setindex!` and the requirement to flush before
      some reads as explicit API choices, not automatically as bugs. If relaxed,
      define serial versus concurrent access semantics first.
- [ ] Standardize partition terminology without removing supported positional
      calls. `part`/`tid` here are positional optional arguments, not keywords.

### 21. Tighten extension contracts and share invariant-sensitive code

**Maintainability and correctness prevention · Inspection**

Locations: `src/abstractsparsematrixextension.jl:6-17`,
`src/genericextendablesparsematrixcsc.jl`,
`src/sparsematrixlnk.jl`, `src/sparsematrixdilnkc.jl`,
`src/sparsematrixdict.jl`.

- [ ] Document the actual contracts used by ST and MT wrappers: typed
      construction, get/set/update operations, merge dimensions/types, explicit
      zeros, reset behavior, and partition ownership.
- [ ] Distinguish wrapper requirements (`sparse`, `flush!`) from extension-backend
      requirements; do not require irrelevant methods merely by analogy.
- [ ] Factor out typed allocation, CSC-to-COO copying, and checked list-growth
      helpers where they genuinely share invariants. Preserve LNK/DILNKC's
      different empty-column representations instead of forcing identical logic.
- [ ] Add a shared backend contract test suite. Prefer small helpers over macros
      that obscure mutation order and bounds checks.

### 22. Make performance tests useful without making ordinary CI timing-sensitive

**Partially addressed — 2026-12-30.** Following the maintainer's request for
faster tests, correctness sweeps use at most 20 representative cases, including
Cartesian combinations. Copy tests retain all nine storage paths in 18 cases;
MT flush uses eight value/index/backend cases with two cycles. Normal CI uses
small 1D/2D/3D solver and partitioned-assembly fixtures. Construction timings
were moved to the opt-in `test/benchmark_construction.jl`; its timing ratios
are no longer counted as correctness tests. The policy and benchmark entry
points are documented in `AGENTS.md` and `test/README.md`.
The 127-entry Int8 capacity fixture is deliberately retained as boundary data,
not repeated test cases.

On Julia 1.14.0-rc2 with the same Kaimon test environment, the unchanged baseline
passed 7,216 checks in **82.6 s**. The reduced suite at `96a7d12` passed **2,547 checks**;
two runs took **44.9 s** and **33.7 s** (roughly 46–59% less time).
These are local subprocess timings, not CI performance limits. All nine copy
storage paths, supported solver/preconditioner families, 1D/2D/3D fixtures,
MT flush/storage reuse, and overflow/error regressions remain represented.
The complete suite also passes on Julia 1.10.14 with one thread:
**2,542 passes and one unsupported-documentation skip**. The standalone
construction benchmark was smoke-tested with Float64 and Dual values there.

**Test performance and reliability · Inspection**

Locations: `test/test_copymethods.jl`,
`test/benchmark_construction.jl` (formerly `test/test_timings.jl`), `test/test_fdrand.jl:10`,
`test/test_backslash.jl:9`, `test/alltests.jl:12-17`.

- [x] Move large timing-only workloads into an opt-in benchmark suite; keep small,
      deterministic correctness tests in normal CI.
- [ ] Warm up kernels, record allocations and distributions, seed workloads, and
      separate compilation, initial assembly, fixed-pattern updates, and flush.
- [x] Do not turn noisy wall-clock ratios into mandatory pass/fail assertions.
      The old copy test's `t0 / t2 < 10` also had the opposite direction from a
      conventional “copy must not be too slow” check.
- [ ] Replace unnecessary broad extensions of external methods with local test
      helpers, or isolate indispensable compatibility shims in subprocesses.
      A module, `let`, or `@eval` does not isolate a global method-table change.
- [ ] Reduce unconditional test diagnostics once useful benchmark reporting exists.

### 23. Make small structural/compatibility contracts precise

**Lower-impact correctness and documentation · Verified/inspection**

Locations: `src/sparsematrixcsc.jl:69-85`,
`src/ExtendableSparse.jl:18-20`,
`src/abstractextendablesparsematrixcsc.jl:157-242`.

- [ ] Include matrix dimensions in `pattern_equal` when equality of sparsity
      patterns includes shape: empty `2 × 3` and `4 × 3` matrices currently compare
      as equal. Align `phash` with the chosen contract.
- [ ] Keep numerical values excluded from a *pattern* hash; that is intentional,
      not a value-hashing defect, and its purpose is already documented.
- [ ] Test stdlib compatibility on supported Julia versions before changing the
      GPL/backslash guards. `Base.USE_GPL_LIBS` exists and is not marked deprecated
      in the tested Julia 1.14 session; the older deprecation assertion is not
      sufficient evidence to replace it.

## Disposition of the older AI suggestions

Numbers below refer to `quarry/suggestions.md`, not to the new ranking.

| Older items | Assessment |
| --- | --- |
| 1 | Confirmed and fixed: production `@time` removed from `_sum`; see item 14. |
| 2–4 | Benchmark candidates, not proven improvements. Bounds-check removal needs the correctness work first; see items 11, 18–19. |
| 5 | The unused direct-merge code remains unfinished. Test/benchmark before enabling it, or remove it in a separate cleanup; see item 19. |
| 6 | Not a defect by itself. DILNKC returns `(0, 0)` for a missing column because no list head exists; LNK has preallocated heads. Both return the last link for a missing row in an existing list. |
| 7 | Rejected: Julia typed local bindings do constrain/convert assigned values. A focused `k::Int8 = 1` check returns `Int8`; replacing it is not inherently a type-stability fix. |
| 8 | The stated ten-element allocation overflow explanation is incorrect. Actual reset/type bugs and index-capacity limits are covered by items 9 and 11. |
| 9 | Retained selectively as shared invariant-sensitive helpers and backend tests; see item 21. |
| 10–11 | Lower priority. Improve meaningful contracts rather than adding documentation or formatting churn for its own sake; retain Runic formatting. |
| 12–13 | No demonstrated deprecation defect. Keep compatibility coverage; deduplication alone is low priority. See item 23. |
| 14 | The arguments are positional, not keywords. Terminology cleanup is reasonable; see item 20. |
| 15 | The MT insertion restriction is explicit and may be intentional. Address documented semantics rather than silently changing concurrency behavior; see item 20. |
| 16 | Confirmed by rectangular construction; see item 20. |
| 17 | The method-table pollution concern is valid, but wrapping the definitions in a module, `let`, or `@eval` does not fix it; see item 22. |
| 18–20 | Retained with corrections: use real correctness assertions, explicit skips, and separate benchmarks, not flaky mandatory timing assertions; see items 13 and 22. |
| 21–22 | No type-instability evidence was supplied. Missing return annotations do not prove instability. Use inference/allocation measurements; do not add annotations as a speculative cure. The real `_sum` problems (items 4 and 14) are fixed. |
| 23 | The interface needs clarification, but extensions do not automatically require every method required by wrappers; see item 21. |
| 24 | The old description is misleading: `mark_dirichlet` does not mutate its input, and `eliminate_dirichlet!` already documents mutation. The actual missing-diagonal defect is item 10. |
| 25 | The two `pointblock` definitions are ordinary dispatch overloads, not an overriding-definition bug. The real numerical defect is item 3. |
| 26 | Excluding values is correct for a pattern hash and is already documented. Shape consistency is a separate, smaller issue; see item 23. |
