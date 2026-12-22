# hwyBLAS benchmarks: Eigen's BLAS/LAPACK comparison on a Ryzen 9 5950X

These are single-thread measurements of hwyBLAS against OpenBLAS, Intel oneMKL and AOCL-BLIS, using the benchmark harness of
[Eigen's BLAS/LAPACK comparison](https://libeigen.gitlab.io/benchmarks/2026-09-xeon-gold-6444y-blas-lapack-avx512/)
(Eigen merge request !2903) on the same operations and the same sizes. Every library run also measures Eigen's own code, which is the
first column of every table. All of it ran on **one machine with AVX2**: an AMD Ryzen 9 5950X (Zen 3).
Nothing here says how the libraries rank on AVX-512 or on other CPUs.

Rates are GFLOP/s per second of wall time, higher is better. Results are for `float` and `double`; complex types are not measured yet.

Measurements on an Intel CPU (i7-14700, gcc and clang, against OpenBLAS and MKL, with hwyBLAS' own benchmark) are on [a separate page](i7-14700/README.md).
The same Eigen harness on that Intel CPU, with gcc and clang, is on [another page](i7-14700-eigen/README.md).

## Summary

![Speed of every library relative to hwyBLAS](overview.png)

The heatmap shows, for each operation and size band, the geometric mean of (other library's rate ÷ hwyBLAS rate).
Blue: hwyBLAS is faster. Red: the other library is faster. The size is the largest dimension of the problem.
[Vector version](overview.svg).

- **Large problems are close to a draw between the BLAS libraries.** Above 1024, GEMM, TRSM, SYRK, GEMV, AXPY and DOT are mostly within about 10% of each other.
  The exceptions are oneMKL (TRSM `float` 0.53 of hwyBLAS, AXPY and DOT 0.7–0.86) and AOCL-BLIS `float` GEMM (0.77). In square `double` GEMM at 1024 hwyBLAS reaches 66.9 GFLOP/s against 61.7 (OpenBLAS), 61.8 (oneMKL),
  66.0 (AOCL-BLIS) and 60.2 (Eigen). In `float` the four libraries are within 4% of each other (131–135 GFLOP/s), Eigen 10% lower (122.4).
- **Small and medium BLAS problems favour hwyBLAS over OpenBLAS and oneMKL.** Up to size 128, OpenBLAS runs at
  roughly 0.4–0.9 of hwyBLAS' rate on the BLAS operations. oneMKL lags more (about 0.4–0.55 for `double` TRSM, AXPY, DOT and SYRK; `float` TRSM at 17–128 only 0.15).
  AOCL-BLIS is close to hwyBLAS on GEMM, TRSM and SYRK above 16 and ahead in some cells (SYRK 17–128),
  but not on AXPY, DOT or the tiniest sizes (0.3–0.45 there).
- **Eigen's inline code beats every library on tiny problems.** At sizes ≤ 16 Eigen is 3.5× faster than hwyBLAS on DOT, 2.7× on GEMM and 1.8× on GEMV
  (`double`). Some of that never matters when Eigen is used with its BLAS backend; see [which Eigen operations reach the library](#which-eigen-operations-reach-the-library).
- **LAPACK-level routines: hwyBLAS is competitive on small and medium sizes and behind on large ones.**
  - Ahead: SYEV against OpenBLAS (2× faster for `double` at 129–1024, 3.4–3.7× for `float`), GEEV 129–1024 against Eigen (1.8–2× faster) and against OpenBLAS.
  - Behind at tiny sizes: GEEV ≤ 16 (Eigen 2.4× faster, oneMKL 1.8×), GEQRF ≤ 16 (oneMKL 2×), GETRF ≤ 16 (oneMKL 1.7×).
  - Behind at large sizes (> 1024, `double`): GEQRF (oneMKL 1.24×, Eigen 1.26×), GETRF (OpenBLAS and oneMKL 1.17×, Eigen 1.12×),
    POTRF (OpenBLAS 1.17×), SYEV (only two sizes: oneMKL 1.6×, Eigen 1.5×).
    Single-size example, `float` 1024: GETRF hwyBLAS 49.8 GFLOP/s, OpenBLAS 88.3, Eigen 93.2.
- **oneMKL is run on an AMD CPU,** where it takes its conservative kernels. That is what a user gets by default, and it is slow in several places
  (for example `float` GEMV at 1024: 30 against 54 GFLOP/s, `float` TRSM 17–128 at 0.15 of hwyBLAS); it says little about oneMKL on an Intel CPU.

Every cell, including the ones where hwyBLAS is slower, is in the charts and in [data/tables.md](data/tables.md).

## Libraries and conditions

| | |
|---|---|
| CPU | AMD Ryzen 9 5950X (16 cores, Zen 3), AVX2 + FMA, no AVX-512. L1d 32 KiB and L2 512 KiB per core, 32 MiB L3 per CCD |
| Memory | DDR4 at **2400 MHz** (below the rated speed) |
| System | Windows 11, power plan "High performance", nothing else running (load average ≤ 0.5 during the runs, except 1.24 at the very start of pass 2) |
| Threads | **One.** Every run is pinned to a single logical CPU with high process priority; all libraries are told to use one thread |
| Compiler | Clang 22.1.2 (`clang-cl`), `-mavx2 -mfma -O3`, `/DNDEBUG`; Eigen with the same flags |
| Eigen | master at merge request !2903, commit `4c724636d` (5.0.1-dev); the "Eigen" arm is Eigen's own code, no BLAS backend |
| hwyBLAS | 0.1.0, commit `241a104` (Google Highway, single-threaded by design, LAPACK 3.12.1 port) |
| OpenBLAS | 0.3.34, `DYNAMIC_ARCH` build (selects its Zen kernels), own LAPACK |
| oneMKL | 2025.3, static, sequential layer, unmodified, run on the AMD CPU. Its own CPU dispatch selects the kernels, which on non-Intel CPUs are its conservative ones |
| AOCL-BLIS | AOCL-BLAS 5.3.2 (DLL), BLAS operations only; AOCL's LAPACK was not measured |

Operations: AXPY, DOT, GEMV, GEMM, TRSM, SYRK (BLAS) and POTRF, GETRF, GEQRF, SYEV, GESDD, GEEV (LAPACK), `float` and `double`,
over the sizes of the Eigen page (square sizes, tall and skinny shapes and others; every size is listed in [data/tables.md](data/tables.md)).

## Method

- The harness is the Eigen comparison harness, one Google Benchmark binary per operation, which calls the BLAS/LAPACK routines **directly**
  (not through Eigen's `EIGEN_USE_BLAS`). Rates are computed from wall-clock time.
- Each (library, operation) pair was measured in **two complete passes**, each a separate process with 5 repetitions of at least 0.2 s per cell.
  Separate processes matter: Eigen's own rates are *bimodal per process* (up to 60% between two processes), while library rates repeat to about 0.3% (median).
- 70 of the 3124 library cells differed by more than 10% between the two passes (mostly short-vector AXPY at the start of pass 2, while another program was using the machine).
  The 12 affected (library, operation) pairs were measured again, once, and the 3 cells still undecided once more.
- **A cell's value** is the median of the repetitions of the runs that agree with each other: runs whose medians are within 5% of each other form a group,
  the largest group (the earliest on a tie) is used. If no two runs agree, all repetitions are pooled and the cell is listed in [data/noisy.md](data/noisy.md) (21 cells; the two runs are 5–10% apart).
  In 3014 of 3124 cells all runs agree, in 89 one run was left out.
- **Eigen's value** is the median over the Eigen measurements of all library processes of the two passes (6 or 8 processes). One process in the first pass showed Eigen
  running 4–5× slow in three GEMM cells for no known reason; the median over processes discards it.
- The raw numbers per cell, with the runs used, are in [data/results.csv](data/results.csv).

## Charts per operation

For each operation: square problems (rate over size, with the cache sizes marked), then the page's other families where they exist.
Every PNG in [charts/](charts/) has the name `<OP>_<f32|f64>_<square|families|shapes>.png`; the tables with every rate and the ratio against Eigen are in [data/tables.md](data/tables.md), the page's summary by size range in [data/summary.md](data/summary.md).

### AXPY, DOT (vector operations)
![AXPY double](charts/AXPY_f64_square.png)
![AXPY float](charts/AXPY_f32_square.png)
![DOT double](charts/DOT_f64_square.png)
![DOT float](charts/DOT_f32_square.png)

### GEMV, GEMM, TRSM, SYRK
![GEMV double](charts/GEMV_f64_square.png)
![GEMM double](charts/GEMM_f64_square.png)
![GEMM float](charts/GEMM_f32_square.png)
![TRSM double](charts/TRSM_f64_square.png)
![SYRK double](charts/SYRK_f64_square.png)

More: [GEMV float](charts/GEMV_f32_square.png), [TRSM float](charts/TRSM_f32_square.png), [SYRK float](charts/SYRK_f32_square.png),
shape families [GEMV](charts/GEMV_f64_families.png), [GEMM](charts/GEMM_f64_families.png), [GEMM shapes](charts/GEMM_f64_shapes.png),
[TRSM](charts/TRSM_f64_families.png), [TRSM shapes](charts/TRSM_f64_shapes.png), [SYRK](charts/SYRK_f64_families.png).

### POTRF, GETRF, GEQRF
![POTRF double](charts/POTRF_f64_square.png)
![GETRF double](charts/GETRF_f64_square.png)
![GEQRF double](charts/GEQRF_f64_square.png)

More: [float](charts/POTRF_f32_square.png) [float](charts/GETRF_f32_square.png) [float](charts/GEQRF_f32_square.png), [GEQRF tall and skinny](charts/GEQRF_f64_families.png).

### SYEV, GESDD, GEEV
![SYEV double](charts/SYEV_f64_square.png)
![GESDD double](charts/GESDD_f64_square.png)
![GEEV double](charts/GEEV_f64_square.png)

More: [SYEV float](charts/SYEV_f32_square.png), [GESDD float](charts/GESDD_f32_square.png), [GESDD families](charts/GESDD_f64_families.png), [GEEV float](charts/GEEV_f32_square.png).

## Which Eigen operations reach the library

hwyBLAS is mainly meant to be the BLAS/LAPACK behind Eigen (`EIGEN_USE_BLAS`, `EIGEN_USE_LAPACKE`). Whether a small operation reaches the library at all depends on the operation.
This table was determined by compiling Eigen master against dummy BLAS/LAPACKE functions that record their calls (`double`, the expression forms `x.dot(y)`, `y += a*x`, `M*v`, `M*N`, `selfadjointView*`, `triangularView*`, `solveInPlace`, `rankUpdate`, and the decompositions).

| Operation | Dynamic-size matrices (`MatrixXd`) | Fixed 4×4 | Fixed 16×16 |
|---|---|---|---|
| Dot product, `y += a*x` | inline | inline | inline |
| Matrix × matrix | inline up to n = 6 (rows + columns + depth below 20), BLAS from n = 7 | inline | BLAS |
| Matrix × vector | **BLAS even at n = 2** | inline | BLAS |
| Rank update, symmetric product, triangular × vector | BLAS | BLAS | BLAS |
| Triangular solve, matrix right-hand side | BLAS | BLAS | BLAS |
| Triangular solve, vector right-hand side | inline | inline | inline |
| Cholesky (`LLT`), `HouseholderQR` | LAPACK | LAPACK | LAPACK |
| `PartialPivLU`, `ColPivHouseholderQR`, eigen/Schur solvers, `BDCSVD` | LAPACK | mostly not | mostly not |

The threshold for inline matrix products is `EIGEN_GEMM_TO_COEFFBASED_THRESHOLD` (default 20). Details differ slightly between Eigen 5.0.1 and master (small triangular × matrix products, small fixed-size SVD).
Consequences for the numbers above: the tiny-GEMM gap (Eigen 2.7×) is mostly bypassed by dynamic matrices, DOT and AXPY never reach the library, but dynamic `M*v` does, and there Eigen's own code is 1.3–2× faster than hwyBLAS for n = 2–24.
A study of Eigen with `EIGEN_USE_BLAS` and `EIGEN_USE_LAPACKE` end to end is not done yet.

## Caveats

- **One CPU model, AVX2 only.** Zen 3 with 2400 MHz memory. Results on Intel CPUs, AVX-512 or faster memory can differ; the memory-bound sizes in particular depend on the memory speed.
- **One thread.** hwyBLAS is single-threaded by design; OpenBLAS, oneMKL and AOCL-BLIS are used with one thread, which is not how they are usually run.
- **oneMKL runs on a non-Intel CPU.** Intel's dispatch picks its conservative kernels there; the numbers show what a user gets by default, not what oneMKL reaches on an Intel CPU.
- **Eigen is its master branch** (merge request head), its rates are noisy from process to process (see Method), and its arm is Eigen's own code, not Eigen calling a BLAS.
- **Small sizes are measured in tight loops** with warm caches and no other work in between; real applications often see colder code and data.
- **Single-size effects**: some cells jump by 10–30% from one size to the next (cache associativity, blocking choices); the charts show every size rather than a smoothed curve.
- **21 cells are noisy** (two runs 5–10% apart, listed in [data/noisy.md](data/noisy.md)). 3 AXPY cells that differed by up to about 45% between the passes were measured twice more, and the two new runs agree.
- **Cache-resident AXPY**: for short vectors the value of a cell can differ between processes by more than the spread inside one process (for example where the vector falls in the cache); a stable-looking run does not guarantee that another process gives the same number.
- hwyBLAS rates for the LAPACK routines come from a line-by-line port of LAPACK 3.12.1 on hwyBLAS' own BLAS; OpenBLAS and oneMKL use their own, optimized LAPACK routines.

## Reproduce

See [reproduce/README.md](reproduce/README.md).
