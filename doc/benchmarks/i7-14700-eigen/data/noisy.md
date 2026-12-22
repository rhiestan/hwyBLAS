# Noisy cells

Cells where no two runs agree within 5%; all runs were pooled (median). The runs are 5–10% apart. These are the cells with `noisy = 1` in `results.csv`.

| compiler | library | operation | scalar | shape | GFLOP/s | runs |
|---|---|---|---|---|---:|---:|
| clang | mkl | AXPY | f32 | 131072 | 38.09 | 2 |
| clang | hwyblas | DOT | f64 | 100000 | 24.43 | 2 |
| clang | openblas | DOT | f64 | 100000 | 25.38 | 2 |
| clang | hwyblas | DOT | f64 | 131072 | 19.43 | 2 |
| clang | openblas | GEMV | f64 | 48x48 | 38.5 | 2 |
| clang | hwyblas | GEQRF | f64 | 4096x4096 | 48.27 | 2 |
| clang | mkl | GETRF | f64 | 4 | 2.461 | 2 |
| clang | hwyblas | SYEV | f64 | 2048 | 13.9 | 2 |
| clang | openblas | SYEV | f64 | 2048 | 13.76 | 2 |
| clang | hwyblas | SYRK | f32 | 4096x8 | 50.55 | 2 |
| clang | openblas | SYRK | f32 | 4096x8 | 76.43 | 2 |
| clang | hwyblas | SYRK | f64 | 4096x8 | 24.38 | 2 |
| clang | hwyblas | TRSM | f32 | 4096x8 | 50.63 | 2 |
| clang | mkl | TRSM | f32 | 4096x8 | 52.52 | 2 |
| gcc | hwyblas | DOT | f64 | 100000 | 23.91 | 2 |
| gcc | hwyblas | POTRF | f32 | 16 | 7.325 | 2 |
| gcc | hwyblas | POTRF | f32 | 4096 | 121.3 | 2 |
| gcc | hwyblas | POTRF | f64 | 2048 | 60.81 | 2 |
| gcc | hwyblas | TRSM | f32 | 64x4096 | 82.75 | 4 |
