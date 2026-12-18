# hwyBLAS benchmarks: gcc and clang on an Intel Core i7-14700

Single-thread measurements of hwyBLAS against OpenBLAS and Intel MKL on an Intel CPU under Linux, run twice: once built with gcc 11.4 and once with clang 14.0.
38 BLAS and LAPACK routines in all four precisions (`float`, `double`, `complex float`, `complex double`), 1028 measurements per compiler and library.

hwyBLAS was measured at commit `a1cfcb1`, which includes two fixes for compiler-specific slowdowns that an earlier run (hwyBLAS 0.1.3, OpenBLAS 0.3.20) had found ([before and after](#before-and-after-the-compiler-fixes)). All three libraries were measured together in the run shown here.

The measurements on a Ryzen 9 5950X with Eigen's benchmark harness are on [a separate page](../README.md). The two pages use different harnesses, so their numbers should not be compared with each other.

## Summary

![Speed of OpenBLAS and MKL relative to hwyBLAS, per routine and size band, for gcc and clang](charts/overview.png)

Each cell is the geometric mean of (other library's rate ÷ hwyBLAS' rate). **Blue: hwyBLAS is faster. Red: the other library is faster.**
The size bands are:

| | small | medium | large |
|---|---|---|---|
| BLAS 1 (vector length) | 256 | 4096 and 65536 | 1048576 |
| BLAS 2, BLAS 3, LAPACK (n) | up to 64 | 128 to 512 | 1024 and 2048 |

A dash means not measured: GEQP3 and the eigenvalue and SVD routines were run up to n = 512 (GEES up to 256).

By group, hwyBLAS' rate relative to the other library (geometric mean over all routines, precisions and sizes of the group; **above 1, hwyBLAS is faster**):

| | vs OpenBLAS, gcc | vs OpenBLAS, clang | vs MKL, gcc | vs MKL, clang |
|---|---:|---:|---:|---:|
| BLAS 1 | 1.14 | 1.22 | 1.03 | 1.09 |
| BLAS 2 | 1.20 | 1.30 | 0.85 | 0.92 |
| BLAS 3 | 1.08 | 1.12 | 0.85 | 0.89 |
| LAPACK factorizations | 1.09 | 1.11 | 1.00 | 1.02 |
| LAPACK eigenvalues and SVD | 1.89 | 1.92 | 0.92 | 0.95 |

The same per routine: [data/summary.md](data/summary.md).

## Findings

- **Against OpenBLAS, hwyBLAS is level or ahead in all groups.** The largest leads are in SYEV and GESVD (about 2.5–3×), NRM2 (about 2.4×), and many of the triangular, banded and packed matrix-vector routines.
- **Against MKL, hwyBLAS is about 10–15% behind in BLAS 2 and BLAS 3,** level in the LAPACK factorizations and 5–8% behind in eigenvalues and SVD. The gap is mostly at small sizes: from n = 1024, every measured BLAS 2 and BLAS 3 routine is within 10% of MKL (`dgemm` at 2048: hwyBLAS 58.5, MKL 60.5, OpenBLAS 58.7 GFLOP/s).
- **OpenBLAS 0.3.34's GEMMT is about 2× slower than hwyBLAS's** (1.4–3× depending on size). Without GEMMT, the BLAS 3 group is level with OpenBLAS (0.97 with gcc, 1.02 with clang).
- **Large Level 3 BLAS is close to a three-way draw.** At 1024 and 2048, GEMM, SYMM, SYRK, SYR2K, TRMM and TRSM are within 7% of both libraries.
- **Small SYMM and TRMM are weak spots:** up to n = 64, both other libraries are about 1.4–2.1× faster, depending on the compiler. Small SYMV is level with OpenBLAS but about 1.5× behind MKL.
- **GETRF loses about 20% to both libraries at large sizes,** while it is about 1.4–1.5× faster than both at small sizes. GEQRF at medium and large sizes is about 20–30% behind MKL and close to OpenBLAS.
- **SYEV is up to about 1.3× slower than MKL at n = 128 to 512,** level with it at small sizes. GESVD is about 15–20% ahead of MKL.
- **SCAL on data that is only 16-byte aligned runs at half speed** (see [Caveats](#caveats)). MKL aligns the data before its loop and does not lose it.

## Before and after the compiler fixes

An earlier run (hwyBLAS 0.1.3, commit `a75929f`, OpenBLAS 0.3.20) showed two slowdowns that were specific to one compiler. Both had code generation causes and are fixed:

- [`63d7691`](https://github.com/rhiestan/hwyBLAS/commit/63d7691): clang did not inline `std::complex` multiplications in the diagonal blocks of SYMV/HEMV, so each one was a function call.
- [`5e13201`](https://github.com/rhiestan/hwyBLAS/commit/5e13201): gcc 11's loop if-conversion made the NaN fallback of `std::complex` multiplications an unconditional call. The LAPACK sources are now built without that optimization.

| GFLOP/s | earlier run | this run | | MKL | OpenBLAS |
|---|---:|---:|---:|---:|---:|
| `zhemv`, n = 16, clang | 2.13 | 11.45 | **5.4×** | 19.1 | 16.7 |
| `zhemv`, n = 64, clang | 7.66 | 26.10 | **3.4×** | 26.1 | 21.5 |
| `cgees`, n = 32, gcc | 1.54 | 8.72 | **5.7×** | 14.4 | 8.3 |
| `cgees`, n = 64, gcc | 1.69 | 11.74 | **6.9×** | 22.4 | 11.3 |

The earlier run also showed BLAS 1 results that moved between the two builds without a code change (SCAL and DOT about 20% slower, AXPY and ASUM about 25% faster). **These were an artifact of the benchmark, not of the library:** its buffers come from `std::vector`, which guarantees only 16-byte alignment, and where the buffers fall depends on the heap layout, which changes with the build and with the libraries loaded in the process.
Calling `sscal_` directly on buffers with controlled alignment gave the same result for the old and the new library, with both compilers: about 38 GFLOP/s at n = 4096 with 32-byte-aligned data, and 18.6–19 GFLOP/s at 16 bytes off. OpenBLAS behaves the same way.
The buffer addresses inside `blas_bench` were not printed, so this explanation rests on that controlled test and on OpenBLAS tracking hwyBLAS.
The large GEQP3 gain with clang in the earlier comparison did not reproduce when the old commit was rebuilt (0.997); with gcc, the new build is 1.04× faster, as the if-conversion flag would suggest.

## gcc 11.4 against clang 14.0

![hwyBLAS' rate with clang relative to gcc, per routine, with MKL and OpenBLAS as noise control](charts/gcc-vs-clang.png)

MKL and OpenBLAS are the same libraries in both runs, so they show how much a routine moves between the runs for reasons unrelated to how hwyBLAS was compiled.
Over all cells their results repeat to 0.3% (median), and differ by more than 20% in 0.7% of the cells, while hwyBLAS' differ between the compilers by 4.1% (median), and by more than 20% in about one cell out of six.
On geometric mean, **the clang build is 6% faster than the gcc build.**

- clang is clearly faster for IAMAX (1.55×), GBMV (1.28×) and GEMV (1.20×).
- There is no routine where gcc is clearly faster; its largest lead is 4% (TBSV).
- **ROT also looks faster with clang, but MKL and OpenBLAS moved by a similar amount in that routine,** so this cannot be attributed to the compiler.

## Charts per routine

Each chart shows GFLOP/s over the problem size, for both compilers and all four precisions.

### BLAS 1
[AXPY](charts/axpy.png) · [SCAL](charts/scal.png) · [DOT](charts/dot.png) · [NRM2](charts/nrm2.png) · [ASUM](charts/asum.png) · [IAMAX](charts/iamax.png) · [ROT](charts/rot.png)

### BLAS 2
- General and symmetric / Hermitian: [GEMV](charts/gemv.png) · [SYMV](charts/symv.png) · [GER](charts/ger.png) · [SYR](charts/syr.png) · [SYR2](charts/syr2.png)
- Triangular: [TRMV](charts/trmv.png) · [TRSV](charts/trsv.png)
- Banded: [GBMV](charts/gbmv.png) · [SBMV](charts/sbmv.png) · [TBMV](charts/tbmv.png) · [TBSV](charts/tbsv.png)
- Packed: [SPMV](charts/spmv.png) · [TPMV](charts/tpmv.png) · [TPSV](charts/tpsv.png) · [SPR](charts/spr.png) · [SPR2](charts/spr2.png)

### BLAS 3
![GEMM](charts/gemm.png)
![TRSM](charts/trsm.png)

More: [SYMM](charts/symm.png) · [SYRK](charts/syrk.png) · [SYR2K](charts/syr2k.png) · [GEMMT](charts/gemmt.png) · [TRMM](charts/trmm.png)

### LAPACK: factorizations
![GETRF](charts/getrf.png)
![POTRF](charts/potrf.png)
![GEQRF](charts/geqrf.png)

More: [GEQP3](charts/geqp3.png)

### LAPACK: eigenvalues and SVD
![SYEV](charts/syev.png)
![GESDD](charts/gesdd.png)

More: [GESVD](charts/gesvd.png) · [GEES](charts/gees.png)

## Setup and method

| | |
|---|---|
| CPU | Intel Core i7-14700 (hybrid: performance and efficiency cores; AVX2, no AVX-512) |
| System | Ubuntu 22.04.5 LTS |
| Compilers | gcc 11.4 and clang 14.0 |
| hwyBLAS | 0.1.3 plus the compiler fixes, commit [`a1cfcb1`](https://github.com/rhiestan/hwyBLAS/commit/a1cfcb1) |
| OpenBLAS | 0.3.34, compiled single-threaded, with its bundled C LAPACK (no Fortran compiler was available) |
| Intel MKL | 2024.2, sequential version |
| Threads | **One**, pinned to a performance core |
| Benchmark | [`bench/blas_bench.cc`](../../../bench/blas_bench.cc) from this repository |

- `blas_bench` loads all libraries into one process, lets them take turns over several rounds and reports each library's **best** time per call, as GFLOP/s.
- The GFLOP/s of the eigenvalue and SVD routines are based on nominal operation counts (for example 9n³ for SYEV): they compare the libraries' run times and are not the operations actually executed.
- The times of the LAPACK routines include copying the input matrix, which the routines overwrite.
- In complex precisions, SYMV, SYR, SYR2, SBMV, SPMV, SPR, SPR2, SYMM and SYR2K are the Hermitian routines (`zhemv`, ...), and GER and DOT are the unconjugated ones (`zgeru`, `zdotu`).

## Caveats

- **One machine, one run per compiler.** MKL and OpenBLAS agree closely between the two runs for most cells, but a few routines moved by 10–35% in all libraries.
- **BLAS 1 results depend on the alignment of the benchmark's buffers.** They are 16-byte aligned, and SCAL (and possibly DOT, AXPY and ASUM; only SCAL was tested directly) runs at half speed on them in hwyBLAS and OpenBLAS, while MKL does not. Some of the n = 4096 results of SCAL, DOT and AXPY are affected for both of these libraries. A fair measurement of this would need aligned buffers, and the finding is a possible improvement for real callers, whose `malloc` memory is only 16-byte aligned.
- **OpenBLAS uses its bundled C LAPACK,** so the LAPACK rows are not directly comparable to a build with Fortran LAPACK. Against OpenBLAS, the eigenvalue and SVD ratios are higher than in the earlier run with 0.3.20 (1.60 and 1.73 then); this was not investigated.
- **Performance core only.** The results say nothing about the efficiency cores of this CPU. The memory configuration was not recorded.
- **Best-of times in tight loops** have warm caches and leave out interference; applications often see less.
- **The benchmark also compares the libraries' outputs.** For most routines they agree to rounding. Eigen- and singular vectors are unique only up to sign, so large differences are expected there.
  One factorization result differs by more than rounding would suggest: `cgetrf` at n = 2048 in the gcc run (1.12 relative; 6e-4 in the clang run). `cgeqp3` at n = 512, which differed by 1.7–1.9 in the earlier run, agrees in this one.
  Both routines pivot, and a different choice between nearly equal pivots would explain a difference, but this has not been verified. The benchmark does not check residuals.

## Data

- [data/results.csv](data/results.csv): all measurements (GFLOP/s). `max_rel_diff` is the largest relative difference between the libraries' outputs per cell.
- [plot.py](plot.py): regenerates all charts and [data/summary.md](data/summary.md) from the CSV (needs matplotlib).
