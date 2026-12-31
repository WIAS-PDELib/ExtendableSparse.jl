# Changelog
## Unreleased

### Added
- 2026-12-28: Record benchmark measurements and priority assessment for the remaining backlog in `docs/src/todolist.md`.
- 2026-12-27: Prioritized correctness and performance review in `docs/src/todolist.md`.

### Fixed
- 2026-12-28: Remove unconditional `@time` output from production matrix summation (P2 #14).
- 2026-12-28: Handle empty and zero-dimension matrices in `sum` on Julia 1.10.
- 2026-12-28: Resolve Julia 1.10 `mul!` ambiguities with Diagonal/Triangular right-hand factors.
- 2026-12-28: Skip the unsupported Float32 `SparseMatrixCSC` backslash case on Julia 1.10.
- 2026-12-27: Exercise real block/update/copy test paths and pin minimum-version and thread-count CI coverage (P2 #13).
- 2026-12-27: Make `fdrand!` refresh values consistently while retaining sparse structure and partitioning (P2 #12).
- 2026-12-27: Validate extension indices and reserve linked-list counts/values before committing insertions (P2 #11).
- 2026-12-27: Insert missing Dirichlet diagonals, validate inputs, and detach shared patterns when needed (P2 #10).
- 2026-12-27: Clear DILNKC column heads on reset and preserve value/index types in storage and conversion (P2 #9).
- 2026-12-27: Correct dictionary cancellation, CSC merge coordinates, and merge dimension checks (P2 #8).
- 2026-12-27: Validate partition coverage and ownership before parallel work; add optional coloring checks (P2 #7).
- 2026-12-27: Eliminate the block-Jacobi construction race and validate matrix/vector dimensions (P1 #1).
- 2026-12-27: Correct MT multiplication dimensions, result types, multiple right-hand sides, and scaled `mul!` (P1 #2).
- 2026-12-27: Preserve nonsymmetric matrix orientation in point-block conversion and block ILU (P1 #3).
- 2026-12-27: Preserve explicit matrix dimensions in sums and reject incompatible or empty collections (P1 #4).
- 2026-12-27: Preserve backend, value, and index types through constructors, `similar`, reset, and flush (P1 #5).
- 2026-12-27: Repair default preconditioner builders and two-argument LinearSolve preconditioner application (P1 #6).

### Changed
- 2026-12-31: Bulk-load canonical CSC matrices into LNK and DILNKC in linear time while preserving incremental semantics for noncanonical input (P2 #18).
- 2026-12-31: Move backend-specific bulk-loading helpers into LNK and DILNKC and document the loader methods.
- 2026-12-30: Reuse lock-protected product-preconditioner work vectors while preserving aliasing and mixed-type fallbacks (P2 #16).
- 2026-12-30: Bound correctness-test sweeps to 20 cases, shrink fixtures, and move construction timings to an opt-in benchmark.
- 2026-12-30: Make clean MT flushes allocation-free and reuse extension buffers after merges (P2 #15).
- 2026-12-28: Explicitly configure code coverage processing for `src` and `ext`, and add a Codecov badge to the README.
- 2026-12-27: Migrate `AbstractExtendableSparseMatrixCSC` to the `getrowval`/`getnzval`/`getcolptr` storage accessor interface; keep `rowvals`/`nonzeros` as compatibility aliases.
- Prepare for Julia 1.15: 
  - Disable ambiguous methods due on new 1.15 methods for AbstractSparse for 1.15
  - On 1.15, test backslash with multifloats and duals

## [2.5.0] - 2026-07-14
- Add constructor for GenericExtendablSparseMatrixCSC from SparseMatrixCSC data

## [2.4.0] - 2026-07-12
- JacobiPreconBuilder now allows for blocksize
- More tests
- Internal reorganization (simplified BlockPreconditioner etc.)

## [2.3.0] - 2026-06-16
- Product and Identity preconditioners and PreconBuilders
- Block preconditioner and PreconBuilder now allow for vector 
  of preconditioners, possibly different for each block

## [2.2.0] - 2026-06-11
- Base.similar method for GenericSparseMatrix

## [2.1.0] - 2026-06-06
- Base.sum for ExtendableSparse
- fix allocations in lnk+csc matrix addition

## [2.0.0] - 2026-01-06
- Remove solver + precon API which is not based on precs or directly overloading `\`.
  Fully rely on LinearSolve (besides `\`)
- Move AMGBuilder etc to corresponding packages (depending on the PRs)
- Keep ILUZeroPreconBuilder, JacobiPreconBuilder
- ExtendableSparseMatrix is now GenericExtendableSparseMatrix{SparseMatrixLNK}
- Changes should be non-breaking if only ExtendableSparseMatrix was used, and no solvers or preconditioners
  For those, see LinearSolve.jl.

## [1.7.0] - 2025-02-06
- Bump Pardiso to 1.0 and LinearSolve to 3.0

## [1.6.0] - 2024-11-10
- Support precs API of LinearSolve.jl

## [1.5.3] - 2024-11-07
- Moved repo to WIAS-PDELib organization

## [1.5.2] - 2024-10-07

- Bump version of AMGCLWrap

## [1.5.1] - 2024-07-22

- Update changelog
- Remove OhMyThreads dependency

## [1.5.0] - 2024-07-17

- First multithreaded version
## [1.4.1] - 2024-06-23

- Experimenta multihreading

## [1.4.0] - 2024-01-25

- Add dirichlet node elimination

## [1.3.1] - 2024-01-17
* AMGCLWrap extension
* Deprecate AMGPreconditioner
* introduce RS, SA amg preconditioner from AlgebraicMultigrid

## [1.2.1] - 2023-12-16

- Extensions (#27)

Introducd 1.9 extensions

## [1.1.0] - 2023-05-03

- Block preconditioning

* Generic block preconditioner
* Removed element types from factorization wrapper

## [1.0.1] - 2023-02-21

- Implement AbstractSparseMatrixCSC interface.
- Remove extension of LinearSolve methodsa
