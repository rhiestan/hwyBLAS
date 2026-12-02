# Reproducing the measurements

The scripts here are the ones that produced the report. They contain the paths of the machine they ran on (`D:/Projects/HighwayBLAS/bench-eigen`, library install directories in `zen3-5950x.toml`);
change them for another machine. Python 3.11, matplotlib, CMake, Ninja and clang-cl are required.

1. **Eigen and the harness.** Check out Eigen merge request !2903 (head `4c724636dbd7a9a26e6ceba2b9cb5bb18c1b680c`; the harness is `benchmarks/comparison/`),
   build Google Benchmark 1.8.3 and install it. `patch_harness.py` (run once, on a clean checkout in `../eigen` relative to its parent directory; see its first lines) applies the local changes to
   `vendors.cmake`, `CMakeLists.txt`, `bench_compare.h` and `run.py`: wall-time rates, Windows affinity and priority, load average from `GetSystemTimes`,
   DLL directories and `--filter`/`--exclude` handling, and the `hwyblas` arm.
2. **Libraries.** Install hwyBLAS (commit `241a104`), OpenBLAS 0.3.34, oneMKL 2025.3 (static, sequential) and AOCL-BLAS 5.3.2 and list them in `zen3-5950x.toml`
   (copy it into the harness' `machines` directory).
3. **Build** one binary per operation and library with the harness' `run.py` (see its documentation; the arms are `hwyblas openblas mkl aocl`).
4. **Measure.** Select the High performance power plan, keep the machine idle, then run each pass in its own process (about 5.4 hours each):
   ```
   python full.py pass1
   python full.py pass2
   ```
   `full.py` stops unless High performance is active, measures the sizes in `shapes.json` for `float` and `double` with 5 repetitions of at least 0.2 s,
   and can be restarted; finished (library, operation) pairs are listed in `full/<pass>/done.txt`.
5. **Rerun the disturbed pairs.** Compare the passes cell by cell (cells more than 10% apart) and measure those library/operation pairs again:
   `python rerun.py rerun2 "hwyblas AXPY" "mkl GEMV" ...` (then `rerun3` for cells that still disagree).
6. **Consolidate and draw.**
   ```
   python consolidate.py final          # writes full/final and noisy.md
   python plot_final.py final <outdir>  # charts (needs the Eigen page's scripts/benchmarks/plot_comparison.py)
   python export_csv.py full/final results.csv
   ```
   `plot_final.py` imports the plotting script of the Eigen benchmarks page and adds the overview heatmap. The rule used to combine the runs is described in the module docstring of `consolidate.py` and in the report.
