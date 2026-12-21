# hwyBLAS benchmarks: Eigen's BLAS/LAPACK comparison on an Intel Core i7-14700

Single-thread measurements of hwyBLAS against OpenBLAS and Intel MKL on an Intel CPU under Linux, with the benchmark harness of
[Eigen's BLAS/LAPACK comparison](https://libeigen.gitlab.io/benchmarks/2026-09-xeon-gold-6444y-blas-lapack-avx512/) (Eigen merge request !2903): the same operations and sizes as the
[Ryzen 9 5950X page](../README.md), `float` and `double`. Every run also measures Eigen's own code. hwyBLAS was built with clang and with gcc.

Two other pages complement this one: [hwyBLAS' own benchmark on the same i7](../i7-14700/README.md) (38 routines, four precisions, gcc and clang) and the [Ryzen page](../README.md) (Windows, clang-cl, also with AOCL-BLIS).
The harnesses differ, so numbers should not be compared across pages.

hwyBLAS was measured at commit [`a1cfcb1`](https://github.com/rhiestan/hwyBLAS/commit/a1cfcb1) (0.1.3 plus the compiler fixes).

## Summary

![Speed of Eigen, OpenBLAS and MKL relative to hwyBLAS, per operation and size band](charts/overview.png)

Each cell is the geometric mean of (other library's rate ÷ hwyBLAS' rate) over the sizes of the band (size = the largest dimension of the problem). **Blue: hwyBLAS is faster. Red: the other library is faster.**
The two left panels are the clang build of hwyBLAS, the two right ones the gcc build. The same table per operation, over all sizes: [data/summary.md](data/summary.md).

**All sizes, geometric mean over the 12 operations** (hwyBLAS' rate ÷ the other library's rate; above 1, hwyBLAS is faster):

| | vs Eigen | vs OpenBLAS | vs MKL |
|---|---:|---:|---:|
| BLAS, clang (`float` / `double`) | 0.95 / 0.94 | 1.00 / 1.04 | 1.02 / 0.99 |
| BLAS, gcc | 0.87 / 0.89 | 1.04 / 1.07 | 1.07 / 1.03 |
| LAPACK, clang | 1.03 / 1.02 | 1.26 / 1.17 | 0.91 / 0.83 |
| LAPACK, gcc | 0.95 / 0.98 | 1.27 / 1.16 | 0.92 / 0.82 |

(BLAS: AXPY, DOT, GEMV, GEMM, TRSM, SYRK. LAPACK: POTRF, GETRF, GEQRF, SYEV, GESDD, GEEV. In the gcc rows, OpenBLAS and MKL are the values of the clang run, see [Method](#method).)

## Findings

- **GEMM at medium and large sizes is a three-way draw.** From 17 up to 4097, hwyBLAS is at most 9% behind MKL and level with OpenBLAS or ahead of it (by up to 17% at 17–128); `float` 1024³: 164.4 (hwyBLAS), 164.6 (OpenBLAS) and 163.9 (MKL) GFLOP/s. Eigen's own GEMM reaches about 100 GFLOP/s there.
  Over all sizes hwyBLAS is 6–9% behind MKL (clang), mostly because of the smallest sizes.
- **Tiny problems favour Eigen's inline code.** At sizes ≤ 16 Eigen is 2–4× faster than hwyBLAS on DOT, GEMM and GEMV, and 2–3× on GEEV; GEMM at 2×2×2 runs at 0.29 GFLOP/s (`float`) against 2.0 for Eigen. This is mostly call overhead and is bypassed by Eigen's own dispatch (see [which Eigen operations reach the library](../README.md#which-eigen-operations-reach-the-library)). With gcc, hwyBLAS is up to 2× faster than with clang at 2–8 (GEMM `float` 2×2×2: 0.62; 8×8×8: 21.5 against 12.2).
- **LAPACK against OpenBLAS: hwyBLAS is 15–27% ahead on average,** and far ahead for SYEV (1.8–2.5×; OpenBLAS stays near 14 GFLOP/s for `double` at every size from 500). GEQRF, GESDD and GEEV are about 10–25% ahead.
- **LAPACK against MKL: 8–18% behind on average.** The largest gaps are GEQRF at medium and large sizes (MKL 1.3–1.5× faster), GETRF above 1024 (1.3×), the tiny sizes of GETRF, GEQRF and GEEV (n ≤ 4: MKL 2–5× faster) and SYEV `double` above 1024 (3–4×, see below).
  hwyBLAS is ahead of MKL in POTRF at 17–128 (by 16–32%, `double` and `float`) and, with clang, in SYEV `float` at 129–1024; POTRF below 17 and GESDD at 17–1024 favour MKL (by 40% and 10–15%).
- **BLAS 1 and 2:** AXPY and DOT are level with OpenBLAS and MKL (within 5% above 1024; DOT 5–14% ahead on average). GEMV `double` is level with both; `float` is about 14% behind OpenBLAS on average (level with MKL, 6% ahead). The weakest GEMV shapes are 8×10000 (hwyBLAS 15 GFLOP/s, OpenBLAS and Eigen 43–44), 4096×4096 and 4097×4097 (hwyBLAS 18–19 against 22–23).
  Eigen's own AXPY, DOT and GEMV are faster on average (hwyBLAS at 0.7–0.9 of Eigen), mostly at small sizes.
- **SYEV is slow at powers of two.** hwyBLAS `double` `n` = 1000: 35.1 GFLOP/s; 1024: 26.0; 512: 28.4 (500: 39.4); 2048: 13.9. MKL and Eigen show no such drop. With gcc, the drop is larger (`float` 1024: 39 against 54 with clang; `float` 2048: 33 against 58). The cause has not been investigated; cache aliasing at a leading dimension that is a power of two is a candidate, not a result.
- **gcc and clang give about the same hwyBLAS** (+3% for gcc in BLAS, within ±1% in LAPACK). Differences by operation: gcc is 5–10% faster in GEMM, AXPY and GEMV and 4–6% slower in SYEV; most other operations are within 5% ([chart](charts/gcc-vs-clang.png)).
  **Eigen is faster with gcc** (+12% `float`, +6% `double` over all cells; GEMM +38% / +21%, TRSM +23% / +10%), so hwyBLAS against Eigen looks worse in the gcc panels.

## gcc against clang

![Rate with gcc relative to rate with clang, per operation, for hwyBLAS and Eigen](charts/gcc-vs-clang.png)

Each marker is the geometric mean over all sizes of (rate with gcc ÷ rate with clang). Both hwyBLAS and Eigen are compiled by the compiler in question; OpenBLAS and MKL are prebuilt and were measured only in the clang run.

## Charts per operation

Each chart shows the rate over the size of square problems, for `double` and `float`; the top row is the clang run, the bottom row the gcc run (hwyBLAS and Eigen built with gcc; OpenBLAS and MKL dashed: values of the clang run). Operations with non-square shapes have a second chart with one row per shape.

- Vectors: [AXPY](charts/axpy.png) · [DOT](charts/dot.png)
- BLAS 2 and 3: [GEMV](charts/gemv.png) ([shapes](charts/gemv_shapes.png)) · [GEMM](charts/gemm.png) ([shapes](charts/gemm_shapes.png)) · [TRSM](charts/trsm.png) ([shapes](charts/trsm_shapes.png)) · [SYRK](charts/syrk.png) ([shapes](charts/syrk_shapes.png))
- Factorizations: [POTRF](charts/potrf.png) · [GETRF](charts/getrf.png) · [GEQRF](charts/geqrf.png) ([shapes](charts/geqrf_shapes.png))
- Eigenvalues and SVD: [SYEV](charts/syev.png) · [GESDD](charts/gesdd.png) ([shapes](charts/gesdd_shapes.png)) · [GEEV](charts/geev.png)

Every cell, with the number of runs used: [data/results.csv](data/results.csv).

## Setup and method

| | |
|---|---|
| CPU | Intel Core i7-14700 (hybrid; AVX2, no AVX-512). One performance core (CPU 8), governor `performance` |
| System | Ubuntu 22.04.5 LTS |
| Compilers | gcc 11.4 and clang 14.0 |
| Eigen | master at merge request !2903, commit `4c724636d`; the Eigen arm is Eigen's own code (no BLAS backend), built with `-mavx2`; Google Benchmark 1.8.3 |
| hwyBLAS | commit `a1cfcb1` |
| OpenBLAS | 0.3.34, single-threaded, **with Fortran LAPACK** (the other i7 page uses OpenBLAS with its C LAPACK) |
| MKL | 2024.2, sequential |
| Threads | **One** |

- The harness calls the BLAS/LAPACK routines directly. Rates are GFLOP/s of wall time, from the median of 5 repetitions of at least 0.2 s per cell.
- **Two complete passes** in separate processes per compiler. Cells where the two passes' medians differed by more than 10% were measured again (clang: 10 cells in 4 (library, operation) pairs, 23 minutes; gcc: 13 cells in 6 pairs, and TRSM once more); a rerun repeats the whole pair.
  A cell's value is the median of the runs that agree within 5% of each other; if no two agree, all runs are pooled. Of 2622 clang library cells, 2600 had all runs within 5%, 8 had one run left out and 14 were pooled ([data/noisy.md](data/noisy.md)); the 5 pooled gcc cells are listed there as well.
- **gcc: hwyBLAS and Eigen only.** OpenBLAS and MKL are prebuilt, so the gcc comparisons use their clang-run values. An MKL GEMM pair re-measured under the gcc harness agreed within 1.2% on 100 cells (not checked for other operations or OpenBLAS).
- **Eigen's value** is the median of the process medians: 6 in the clang run (2 passes × 3 libraries), only 2 in the gcc run (2 passes × the hwyBLAS arm). Eigen's own rates vary from process to process, so its gcc values are less well established.
- Load was checked before every pair (fewer than 0.5 busy CPUs over 5 seconds). The 1-minute load average includes the benchmark itself; the profile's limit was 1.5.

## Caveats

- **One machine, one performance core.** Nothing here says how the libraries rank on AVX-512 or on the efficiency cores, and the memory configuration was not recorded. The CPU frequency during the measurements was not recorded either.
- **Buffers are 32-byte aligned** (Eigen's allocator with `-mavx2`; 179 of 476 printed hwyBLAS pointers were 64-byte aligned, the others 32 bytes off). hwyBLAS' vector loops lose speed on data that is only 16-byte aligned ([Data alignment](../i7-14700/README.md#data-alignment)); that case does not occur here. Matrices with an odd leading dimension still have misaligned columns. A 64-byte-aligned build of the harness was prepared but not measured, and the alignment of the OpenBLAS and MKL buffers was not printed.
- **Tiny shapes (2–8):** Eigen is 4–10× faster than the BLAS call; call overhead and inlining are the likely cause, but this was not tested.
- **SYEV `double` at 2048:** hwyBLAS (13.90) and OpenBLAS (13.76) are close, and both have two runs that agree within 5–10% only when pooled. Whether this is memory-bound behaviour was not tested.
- **hwyBLAS TRSM `float` for tall and skinny shapes under gcc is unstable** (for example 64×4096: four runs, no two of them agree; cause not investigated).
- **Best-of-medians in tight loops** have warm caches and no other work in between; applications often see less.
- **hwyBLAS' LAPACK routines are a line-by-line port of LAPACK 3.12.1** on hwyBLAS' own BLAS; OpenBLAS and MKL use optimized LAPACK routines of their own.
- The harness does not check results; the correctness of the libraries is tested separately.

## Data

- [data/results.csv](data/results.csv): all cells (`compiler`, operation, scalar, shape, library, GFLOP/s, runs used and measured, noisy flag). The gcc rows contain hwyBLAS and Eigen only.
- [data/summary.md](data/summary.md): the per-operation table; [data/noisy.md](data/noisy.md): the noisy cells.
- [plot.py](plot.py): regenerates the charts and `summary.md` from the CSV (needs matplotlib).
- The harness changes and tooling of the Ryzen run are in [../reproduce](../reproduce/README.md); the Linux run used the same flow (`full.py`, `rerun.py`, `consolidate.py`) with a `--machine` option and a check of idle CPUs instead of the load average.
