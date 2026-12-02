3124 library cells; all runs agree within 5% in 3014; a run left out in 89; no two runs agree (all pooled) in 21.

| cell | runs, median GFLOP/s |
|---|---|
| aocl|GEMM|f32|4096x144x144 | pass1 62.17, pass2 67.50 |
| aocl|GEMM|f32|4096x160x160 | pass1 61.25, pass2 65.65 |
| aocl|GEMM|f32|4096x176x176 | pass1 60.67, pass2 65.83 |
| aocl|GEMM|f64|10000x8x8 | pass1 42.28, pass2 39.54 |
| aocl|GEMV|f32|1536x1536 | pass1 48.65, pass2 45.66 |
| aocl|GEMV|f32|257x257 | pass1 41.05, pass2 37.47 |
| aocl|GEMV|f32|4097x4097 | pass1 20.02, pass2 18.91 |
| aocl|GEMV|f64|1000x1000 | pass1 23.21, pass2 24.73 |
| aocl|GEMV|f64|1001x1001 | pass1 21.32, pass2 22.56 |
| aocl|GEMV|f64|192x192 | pass1 26.56, pass2 28.44 |
| aocl|GEMV|f64|768x768 | pass1 24.60, pass2 22.87 |
| aocl|TRSM|f32|1024x8 | pass1 14.75, pass2 13.76 |
| aocl|TRSM|f64|12x12 | pass1 10.22, pass2 9.55 |
| aocl|TRSM|f64|2x2 | pass1 0.11, pass2 0.10 |
| aocl|TRSM|f64|4x4 | pass1 0.74, pass2 0.69 |
| aocl|TRSM|f64|8x8 | pass1 4.17, pass2 3.83 |
| hwyblas|GEEV|f32|512 | pass1 40.20, pass2 42.37 |
| mkl|GEMM|f32|1024x64x64 | pass1 121.50, pass2 114.02 |
| mkl|GEQRF|f64|4096x8 | pass1 11.98, pass2 12.72 |
| mkl|TRSM|f32|4096x8 | pass1 35.56, pass2 37.63 |
| openblas|GEEV|f32|64 | pass1 8.34, pass2 8.84 |
