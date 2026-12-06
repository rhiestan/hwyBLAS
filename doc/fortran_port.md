# How the LAPACK routines are translated

hwyBLAS's LAPACK (`src/lapack/`) is a line-by-line C++ port of the reference
LAPACK 3.12.1. The goal is that every routine can be read next to its Fortran
source: same structure, same variable names, same 1-based indexing, same
order of floating-point operations. Deviations are allowed only where they
are documented in the routine's comment (own block sizes, fused kernels,
fixed reference bugs); those visible to users are also listed in
[deviations.md](deviations.md).

The routines of milestones M0–M2 (getrf … syev) were ported by hand. From M3
on (gesvd, gesdd, gees, the linear systems of phase 2 and their helpers), a
small translator produces a first draft that is then finished by hand. The
scripts are in
`doc/fortran_port/`:

| Script | Purpose |
|---|---|
| `f2cc.py` | Translates one fixed-form Fortran routine into a C++ function body in the port's style. |
| `assemble.py` | Fills translated bodies into a hand-written C++ skeleton (signatures, templates, exports) and applies per-routine replacements. |

They are tools, not a compiler: the output always needs review, and nothing
in the build depends on them.

## Target style

The translator produces the conventions described in
`src/lapack/lapack_common.h`:

- **Arrays** become 1-based column-major views named like the Fortran array
  (upper case): `const Matrix<T> A(a, lda);` and then `A(i, j)`. A
  subarray passed to a routine, `A(I, J)`, becomes `A.ptr(i, j)`.
- **Scalars** keep their Fortran names in lower case, declared at the top of
  the function as in Fortran (`blasint`, `bool`, `R` = real type,
  `T` = the routine's element type).
- **Constants**: `PARAMETER`s become `const` locals; `1.0D+0` becomes `R(1)`.
- **Control flow**: `IF/ELSE IF/ELSE`, `DO` and `DO WHILE` map directly; a
  `DO` step that is a variable gets a condition for both signs (`m3 > 0 ? k
  <= hi : k >= hi`), since its sign is only known at run time. `CYCLE` and
  `EXIT` become `continue` and `break`. `GO TO 10` becomes `goto L10;` with a
  label `L10:`, so the GOTO-heavy routines (bdsqr, lasq*, lasd*, laqr*) keep
  their exact flow; a computed `GO TO (10, 20, 30) K` becomes a `switch` of
  `goto`s.
- **Statement functions** such as `CABS1(CDUM) = ABS(DBLE(CDUM)) +
  ABS(DIMAG(CDUM))` are dropped, and their uses call a helper of the same
  name (`Cabs1` in `lapack_common.h`).
- **Intrinsics**: `MAX/MIN` (`Max`/`Min` of `lapack_common.h`, with any
  number of arguments and `Max<blasint>` for integer ones), `ABS`, `SQRT`,
  `SIGN`
  (`std::copysign`), `DBLE`/`REAL`, `CONJG`, `MOD`, `NINT`, `LSAME`, `**`
  (`(x * x)` for `**2`, otherwise `std::pow`). `MAXLOC` (xPSTRF) is
  `Maxloc` of `lapack_common.h`, with flang's NaN rule (the first largest
  element, ignoring NaNs unless all are NaN); the translator does not know
  it. A real to an integer power (`SCLFAC**IR` in xGGBAL) is `Powi`,
  which computes it by repeated squaring as gfortran does
  (`__builtin_powi`): `std::pow` rounds powers of 10 differently once they
  are not exact. flang's runtime gives nearly correctly rounded powers,
  which differ in the last bit for 10**IR with large |IR|: compared with a
  flang-built reference, xGGBAL's scale factors (and the matrices scaled
  with them) then differ in the last bit (`compare_reference.cc` uses a
  tolerance for them with huge and tiny values).
- **Calls**: one template per real/complex pair, named after the complex
  routine (`DORGBR` and `ZUNGBR` both become `Ungbr`). A real routine called
  from a complex one gets `<R>`. `INFO` is not an argument: internal routines
  return it (`info = Gebrd(...)`). `XERBLA`, `ILAENV` and `xLAMCH` map to
  `Xerbla`, `Ilaenv` and `Lamch<R>`.
- **Real and complex**: only one precision of each pair is translated (`d*`
  for real-only routines, `z*` when the complex one exists), and the result
  is instantiated for all four types. The single precision routine is
  compared with the translated one first: where it computes differently
  (other tolerances in SLARRE, SLARRF and SSTEMR / CSTEMR, WORK(1) = 26
  for N = 1 in SSYEVR, xLASQ2's IEEE flag, the workspace sizes of SGELSS
  and SGELSD), the difference is kept with
  `if constexpr (std::is_same_v<R, float>)`. Sometimes the double
  routine is the odd one: DORMR2 still applies its reflectors with DLARF
  (setting the unit element in A), where SORMR2, CUNMR2 and ZUNMR2 use
  xLARF1L, which can round differently. Only the comparison with the
  reference LAPACK finds such a difference (all residual tests pass). Where the real and complex routines
  differ by more than conjugation, the difference is kept with
  `if constexpr`, or the two are ported as separate functions behind one
  template (`GesvdReal` / `GesvdComplex`, `LatrsReal` / `LatrsComplex`,
  `LatbsReal` / `LatbsComplex`, `GtsvReal` / `GtsvComplex`,
  `PttrfReal` / `PttrfComplex`, `TgsylReal` / `TgsylComplex`,
  `LatdfReal` / `LatdfComplex`, `Lags2Real` / `Lags2Complex`),
  or as two overloads of the same name where their arguments differ (`WR`
  and `WI` against `W` in xHSEQR, xLAQR*, xTRSEN, xGEES, xGEEV, xGEEVX,
  xGEESX; RWORK in xTREVC3; IWORK against RWORK in xTRSNA; the complex Q
  of ZSTEDC, ZLAED0, ZLAED7 and ZLAED8, whose other xLAED* routines are
  real; xPTTRS and xPTTS2, whose complex routines take UPLO / IUPLO;
  ALPHAR and ALPHAI against ALPHA, and the 2-by-2 blocks of the real
  generalized Schur form, in xHGEQZ, xTGEVC, xTGEX2, xTGEXC, xTGSEN,
  xTGSY2, xGGES and xGGEV). The
  MRRR and inverse iteration routines whose complex version
  only stores the real eigenvectors in a complex Z (xSTEMR, xLARRV,
  xLAR1V, xSTEIN) are one template for all four types: R is the real
  type of T, and the few places where the complex routine works
  differently are kept with `if constexpr` (ZLARRV keeps the child
  representations in WORK before copying them into Z, ZSTEIN
  reorthogonalizes with loops instead of xDOT and xAXPY). Where they differ
  only in their workspaces (the real routine keeps a real vector in a part
  of WORK and has IWORK, the complex one keeps it in RWORK: xGECON, xGERFS,
  xGESVX, xTRCON, xTRRFS), one template takes `work`, `rwork` (complex T)
  and `iwork` (real T); its views have the complex routine's names and
  point into the real routine's WORK for real T, so that the statements
  are the same (also xPOCON, xPORFS, xPOSVX, xSYCON, xSYRFS, xSYSVX; and
  xSYEV, xSYEVD, xSYEVX, xSYGV, xSYGVD with their xHE* routines, which
  take `rwork` for complex T only; xSYEVX keeps its tridiagonal matrix
  and the workspace of xSTEBZ and xSTEIN in RWORK, or in WORK for real T,
  where it starts the workspace of xORMTR at E instead; and xGGSVD3,
  which sorts ALPHA in RWORK, or in WORK for real T). xSYEVR and xHEEVR lay out their
  workspaces too differently for that and are two bodies behind one
  template (`SyevrReal` / `HeevrComplex` behind `Heevr`), as xLARNV
  (`LarnvReal` / `LarnvComplex`), xGELSS and xGELSD (whose complex
  routines keep the bidiagonal matrix in RWORK), xLAIC1 (whose complex
  routine has its own arithmetic) and xLALSD, xLALSA and xLALS0 (whose
  complex routines apply the real singular vectors to the real and
  imaginary parts of B separately).
- **Symmetric and Hermitian**: the real symmetric routines (`d`, `s`) are
  the complex *symmetric* ones (`z`/`c` `SY`) with `ABS` for `CABS1`, so
  `Sytrf`, `Sytrs`, `Sytri`, `Sycon` ... serve all four types and are
  translated from `z`; the Hermitian routines (`HE`) are separate
  templates for complex T only (`Hetrf`, `Hetrs`, ..., like `Lanhe`).
  Where a symmetric and a Hermitian routine differ only in the routines
  they call (xSYTRS2, xSYCON, xSYRFS, xSYSV, xSYSVX against xHETRS2 ...),
  one implementation with a template parameter `kHerm` serves both. The
  positive definite routines (`PO`) are Hermitian for complex T and need
  no such split. The few places where the real routine computes
  differently from the complex one are kept with `if constexpr` (xLAUU2's
  diagonal element, xSYTRI's scaling of 2-by-2 blocks, the first pivot of
  xPSTRF).

## Step 1: translate (`f2cc.py`)

```sh
python doc/fortran_port/f2cc.py ../LAPACK/lapack-3.12.1/SRC/dlamrg.f > tr/dlamrg.cc
```

The script:

1. Joins continuation lines and keeps comments (without the `*>` Doxygen
   block and the `..` separators; trailing `!` comments, as in xTREVC3,
   are dropped). Statements are upper-cased (Fortran is
   case-insensitive, and newer routines such as xLAQR0 are partly lower
   case). Fortran 90's relational operators (`<`, `==`, `/=`, as in
   xLARUV) are understood as their `.LT.` forms.
2. Collects the declarations: types, array ranks, `PARAMETER`s,
   `EXTERNAL`s and the dummy arguments.
3. Emits the declarations, then translates statement by statement: a regex
   for the statement kind, a tokenizer plus a recursive expression translator
   for expressions.
4. Translates calls using the `SIGS` table, which gives each known routine's
   argument kinds: `v` value, `p` scalar output (passed as a pointer), `a`
   array (pointer, `X.ptr(i, j)` for subarrays), `i` INFO (dropped and
   assigned from the return value). `SIGS_COMPLEX` has the kinds of the
   complex routines whose arguments differ from the real ones'. Routines
   missing from the tables are marked `/*CHECK SIG*/`.

Everything the script cannot decide is marked `/*CHECK ...*/`: local array
sizes, unknown signatures, string concatenation, `ILAENV` options, `DATA`
and `EQUIVALENCE` statements, and whole arrays passed where a pointer is
expected. For example, `dlamrg.f` becomes:

```cpp
  const Vector<R> A(a);
  const Vector<blasint> INDEX(index);
  blasint i, ind1, ind2, n1sv, n2sv;
  n1sv = n1;
  ...
  // while ( (N1SV > 0) & (N2SV > 0) )
L10:
  if (n1sv > 0 && n2sv > 0) {
    if (A(ind1) <= A(ind2)) {
      INDEX(i) = ind1;
  ...
    goto L10;
  }
```

## Step 2: assemble (`assemble.py`)

The parts the translator does not write are written by hand once per file
as a skeleton: the copyright header, includes, template signatures, local
array sizes, explicit instantiations and the `extern "C"` exports. Each
function body is a placeholder line:

```cpp
template <typename T>
blasint GesddReal(char jobz, blasint m, blasint n, T* a, blasint lda, ...) {
  using R = T;
//@@BODY dgesdd.cc|R dum[/*CHECK*/];=>R dum[1];\n  const Vector<R> DUM(dum);|ierr = =>|...@@
}
```

```sh
python doc/fortran_port/assemble.py skel_gesdd.cc src/lapack/gesdd.cc tr
```

replaces each placeholder with the translated body of `tr/<file>`, after
applying the `|`-separated edits:

- `old=>new`: literal replacement (`\n` in either part stands for a newline);
- `~word=>new`: whole-word replacement (e.g. renaming a variable);
- `%regex=>new`: a regular expression replacement;
- `VOID`: the routine is a `void` function (`return info;` becomes
  `return;`, and a trailing `return;` is removed).

It then applies the common clean-ups (`Sign(` → `std::copysign(`,
`R(1.0)` → `R(1)`, complex constants `(R(1.0),R(0.0))` → `T(1)`, removing
the `// End of ...` comment, `&*x` → `x`, declaring `info` at its first
assignment unless the skeleton declares it, and `L10:;` for a label right
before a closing brace). Keeping the edits in the skeleton
means a fix to the translator only requires running both steps again.

## Step 3: finish by hand

The assembled file compiles only after a review pass. What usually needs
attention:

- every `/*CHECK*/` mark;
- workspace queries and sizes (`WorkSize<T>` replaces `xROUNDUP_LWORK`);
  `ILAENV` calls (`Ilaenv<T>(...)` with the right options);
- scalar outputs and in/out arguments of the callee, which must be passed
  as pointers;
- local arrays (`R dd[3]`) and `Vector` views on them;
- `Xerbla<T>` in real-only routines (`Xerbla<R>`), and explicit template
  arguments where they cannot be deduced (`Lasdt<R>(...)`);
- variables that the compiler warns may be used uninitialized because the
  Fortran flow initializes them via `GO TO` (initialized, with a comment);
- `2**K` as `blasint{1} << k`, and `INT(LOG(...))`-style mixed expressions,
  checked against the Fortran;
- a matrix named `T` (xLAQR2, xTREXC, xTRSEN …) clashes with the template
  parameter and is renamed `Tm`. A regex that renames `T(` must catch every
  index expression: `T(*ns, *ns)` once stayed the complex number
  `T(ns, ns)`, which compiled and broke xLAQR3's deflation test;
- `**` binds tighter than `*`: `A*B**2` is `A*(B*B)`. Without the
  parentheses, `a * b * b` rounds differently (and `A/B**2` would even be
  wrong). The translator once emitted them so; it changed xLASD4's
  iterations (found by the comparison below) and three other routines;
- `MAX` and `MIN` are `Max` and `Min`, never `std::max` and `std::min`:
  with a NaN argument they give what flang gives (`MAX(NaN, x)` is `x`,
  `MAX(x, NaN)` is `NaN`), the opposite of `std::max`, and LAPACK relies
  on it. With `std::max`, xBDSQR looped forever on a NaN (Inf in xGESDD's
  input), found by Eigen's test suite. Neither `std::max({...})`: MSVC's
  never returns if an element is NaN;
- `DATA` tables become `static const` arrays with views, `EQUIVALENCE`d
  arrays one array with two views (xLALN2); xLARUV's table of 128 x 4
  multipliers keeps the rows of its `DATA` statements and is read
  through a function `MM(i, j)`;
- `INT(WORK(1))` of a complex workspace query needs `std::real`;
- `INFO` / `IERR` values the Fortran sets but never reads (the compiler
  warns) are dropped, with a comment where it matters;
- the documented minimal workspace can be larger than the one the code
  checks: DGELSY accepts LWORK = MN + max(2*MN, N+1, MN+NRHS) but needs
  the documented max(MN+3*N+1, 2*MN+NRHS) for DGEQP3. The port checks
  what the code checks (and fails in xGEQP3, as LAPACK); the tests use
  the documented sizes;
- a scalar argument that the routine changes is a pointer, also where the
  Fortran documents it as input: RHO of xLAED1 and xLAED7 is changed by
  xLAED2 and xLAED8, and xLAED0 passes an element of E, which therefore
  changes as in the Fortran; xLARRV sets RTOL1 and RTOL2 when it computes
  only some of the eigenvectors.

Once a file has been finished by hand, it is edited directly and not
assembled again.

## Verification

A ported routine is accepted when:

- **Comparison**: it reads line by line like the Fortran, with every
  difference documented in its comment;
- **Unit tests** (`tests/lapack/*_test.cc`) pass: residuals and
  orthogonality, all code paths (small block sizes and subproblem sizes
  forced through `hwyblas_set_ilaenv`), workspace queries and minimal
  workspaces, error exits, and the LAPACKE layouts;
- **Mutation testing**: deliberately wrong versions of the code are caught
  by the unit tests or, failing that, by LAPACK's testers;
- **LAPACK's own testers** (`TESTING/LIN`, `TESTING/EIG`), run by hand with
  `tests/lapack/run_lapack_testers.sh`, link the ported routines in place of
  the reference ones and show no new failures.

- **Comparison with the reference LAPACK**, run by hand with
  `tests/lapack/compare_reference.sh`: the drivers give the same results
  as the reference.
- **Comparison with the reference LAPACKE**, run by hand with
  `tests/lapack/compare_lapacke.sh`: every function returns the same
  values for invalid arguments, NaNs and workspace queries, and the same
  arrays in both layouts. With `RECORD` set it writes
  `tests/lapack/lapacke_checks.inc`, the calls with the reference's answers
  that `lapacke_validation_test.cc` repeats; regenerate it after porting a
  function.

Residual checks cannot see changes to heuristics that only steer the
convergence (shifts, deflation criteria, the NIBBLE crossover of xLAQR0),
or a different rounding: the result is still a valid factorization. The
comparison sees them. It builds the reference LAPACK as a shared library
(without floating-point contraction) against hwyBLAS's BLAS, loads it next
to hwyBLAS in one process, redirects hwyBLAS's ILAENV to the reference one
and calls every driver (xGETRF, xPOTRF, xGEQRF, xGELQF, xGEQP3,
xSYEV/xHEEV, xGESVD, xGESDD, xGEES, xGEEV, xGEEVX, xGEESX, with all job
options; xTREVC3 and xTRSNA on the same Schur form; xGESV, xGESVX,
xGETRS, xGETRI, xGECON, xGEEQU, xGERFS, xTRTRI, xTRTRS, xLATRS, xTRCON,
xTRRFS, xLANTR; xPOSV, xPOSVX, xPOTRS, xPOTRI, xLAUUM, xPOCON, xPOEQU,
xPORFS, xPSTRF; xSYTRF, xSYSV, xSYSVX, xSYTRS, xSYTRS2, xSYTRI, xSYCON,
xSYRFS, xSYCONV and the xHE* routines; xSYEVD / xHEEVD, xSTEDC, xSTEVD,
xORMTR / xUNMTR, xORMQL / xUNMQL, xSYGST / xHEGST, xSYGV / xHEGV and
xSYGVD / xHEGVD; xSYEVR / xHEEVR, xSTEVR, xSYEVX / xHEEVX, xSTEVX,
xSTEMR, xSTEBZ, xSTEIN and xLARNV; xGELS, xGELSS, xGELSD, xGELSY,
xGGLSE, xGGGLM, xGGQRF, xGGRQF, xGERQF, xGERQ2, xTZRZF, xORMRQ / xUNMRQ
and xORMRZ / xUNMRZ; xGBTRF, xGBTF2, xGBTRS, xGBSV, xGBCON, xLATBS,
xPOTF2, xPBTRF, xPBTF2, xPBTRS, xPBSV, xGTTRF, xGTTRS, xGTSV, xPTTRF,
xPTTRS and xPTSV; xGGEV, xGGES, xGGBAL, xGGBAK, xGGHRD, xHGEQZ, xTGEVC,
xTGSEN, xTGEXC, xTGSYL, xGGSVD3 and xGGSVP3; xGEQLF, xGEQL2, xORGRQ /
xUNGRQ, xORGR2 / xUNGR2, xGEQRT, xGEQRT2, xGEQRT3 and xGEMQRT) in both on
the same matrices of orders 0 to 401. With the
same BLAS and parameters, the real results are bitwise identical, and
mutations of the heuristics change them (also of the scaling in xLATRS
and of the error estimates of xGERFS, which the unit tests cannot see).
The exceptions are deviations that change rounding by design: the leaf
kernels of xGETRF2 and xPOTRF2 (`src/lapack/factor_kernels.h`), whose
factors the tool compares with a tolerance (their pivots and INFO
exactly), as the results of the drivers that factor with them (xGESV,
xGESVX, xPOSV, xPOSVX, xSYGV, xSYGVD). The routines that take a factorization (or a
Schur form, for xTREVC3 and xTRSNA) get the same one in both libraries; xGETRF and the
drivers that factor with it (xGESV, xGESVX) only get matrices with clear
pivots, since on graded matrices or ties the different rounding can
change a pivot. The complex results differ in the last bits, because
flang evaluates mixed real and complex operations as complex ones (for
COMPLEX / REAL a full complex division, for REAL * COMPLEX a complex
multiplication, the standard's conversion to COMPLEX first, while C++ and
gfortran operate on the two parts; with infinities, flang's 0 * Inf gives
NaN); the multishift QR algorithm amplifies such differences into a
different order of the eigenvalues, and in xGBTRF into a different pivot
at a near-tie (the complex band pivots are therefore only counted). The
reference's C/ZLATBS drop an element of A in some scaled solves (fixed in
the port, see `LatbsComplex`), so the complex X of xLATBS is not compared
either. The tool
therefore compares the complex singular values and eigenvalues with a
tolerance (the nonsymmetric eigenvalues as sets; not those of
ill-conditioned problems, such as graded matrices, whose last bits are
amplified too much), and only counts the bitwise identical results
otherwise. The port's xTGSEN asks for one more
element of WORK than the reference in some cases (a fixed reference bug,
see `Tgsen`), so both get the larger workspace; C/ZTGSEN's Difl estimate
differs (another fixed bug, visible only in the complex results, which
are counted). The reference xGEQRT3 calls itself until the stack
overflows for N = 0 (fixed in the port, see `Geqrt3`), so it is only
compared for N > 0.

An optional argument gives all matrices special values: scaled beyond the
drivers' overflow threshold (`huge`) or below their underflow threshold
(`tiny`), subnormal, zero, or with one NaN or Inf. They exercise the
scaling paths of the drivers and the handling of values they must
propagate. Huge, tiny, subnormal and zero matrices are compared like the
others (but only the real routines for huge and subnormal ones: flang's
complex arithmetic differs from the port's beyond any tolerance near the
limits of the range); the results are identical, with one exception:
xGGBAL's scale factors SCLFAC\*\*IR are powers of 10, which flang's runtime
rounds differently from the port (as gfortran's `__builtin_powi`) once
|IR| is large, so xGGBAL's results are compared with a tolerance there.
With a NaN or an Inf the results are not defined, and the reference reads
or writes out of bounds, or never returns, in several places (see
"Fixed reference bugs" in [deviations.md](deviations.md)): there only
hwyBLAS runs, to see that it returns without crashing (the cases of
xSYEVR and xHEEVR are left out: the MRRR algorithm can loop forever, in
the reference too). The unit tests `special_values_test.cc`
keep the fixes in place; the sanitizer job runs them.

The `adversarial` mode replaces the random matrices by families that are hard
for the algorithms: Hilbert, Vandermonde, Kahan, matrices with repeated
columns, of rank 1, with a cluster of eigenvalues, diagonal with zeros,
triangular, Frank, all ones, nearly dependent columns, the second difference
matrix and a matrix with a zero row and column (one run per family, selected
by the fifth argument of `compare_reference`). The real routines are compared
bitwise, apart from xGETRF, xPOTRF and what factors with them: their rounding
differs (see above), and the condition number amplifies it into different
pivots. The complex routines are left out for the same reason (flang's
complex arithmetic). This found that `SBDSDC` takes `EPS = SLAMCH('E')`
where `DBDSDC` takes `0.9 * DLAMCH('E')`: a port that treats the two as one
returns different singular values from order 26 on (the divide and conquer
path) once a bidiagonal entry falls below that threshold.

The `fuzz` mode draws random orders (the third argument is how many) and
shapes, and for each matrix a random kind: random, scaled by a power of 2,
about half zeros, rows and columns scaled, or one of the adversarial families.
The fifth argument is the seed, and a mismatch names it, so that one seed
reproduces it (with `COMPARE_REFERENCE_ROUTINES` to narrow it down). It is
compared as the adversarial mode is. Run it over many seeds with the program
directly (the script runs one seed, 1: `compare_reference.sh 10 fuzz`, not part of
`all`). 300 seeds of 10 orders each found only that
`?geqp3` with M = 0, N > 0 and a leading column returns the INFO = -12 of the
reference's `?unmqr` call (a workspace query that is too small), see
`doc/deviations.md`.

`compare_arguments.cc` (`compare_reference.sh ... arguments`) compares the
argument validation instead of the results. It reads the declarations of
`lapack.h`, finds for each routine whose reference source calls XERBLA a valid
call (changing the arguments that the reference reports, INFO = -k, and
filling arrays it rejects, such as a Schur form, with an identity or ones),
and then changes one to three of the arguments that the source checks
(characters, dimensions, leading dimensions, workspace sizes) to random values,
valid or not. INFO must be the one of the reference, which also compares the
order of the checks, and a workspace query (LWORK = -1) must return the same
WORK(1). The divide and conquer kernels (`?laed1`, `?laed2`, `?laeda`,
`?lasd1`, `?lasd2`, `?lasq2`) need structured data and are left out, as are
`?tgsja` (the reference reads out of bounds when K + L > N, which it does not
check) and `?geqrt3` (the reference recurses forever for N = 0). The other
650 or so routines agree (two seeds of 400 and 1000 calls each), except for
the documented `?geqp3` with M = 0.

The same program checks workspace queries with a null pointer in place of one
argument at a time (`queries`): where the reference survives, hwyBLAS must
too. This found that the C entry points of `?gelsd`, `?gelss`, `?gelsy`,
`?ggsvp3`, `?syevr`, `?heevr`, `?stevr`, `?syevx`, `?heevx`, `?stemr` and
`?tgsyl` read arguments that the Fortran routines do not read in a query
(RCOND, the tolerances, VL, VU, IL, IU, ABSTOL, TRYRAC, IJOB), which crashed
NumPy's `lstsq` intermittently: it leaves RCOND uninitialized in its workspace
query. The entry points now read an argument only where the reference does
(`ArgIf` in `lapack_common.h`: VL and VU for RANGE = 'V', IL and IU for 'I',
the rest not in a query), and `workspace_query_test.cc` keeps it so.

`tests/lapack/reference_values_test.cc` keeps results of the reference LAPACK
in the unit tests, for what residual tests cannot judge: the scale factors of
`?ggbal`, the generalized singular value decomposition (`?ggsvd3`, `?ggsvp3`),
`?stemr` and `?stevx` (eigenvalues and eigenvectors), `?posvx`'s error bound,
`?trsna`'s SEP and the condition numbers of `?geevx`, `?trsen` and `?tgsen`.
The inputs are generated by an integer generator, so every platform gets the
same ones, and `reference_values.inc` holds what the reference returns for them
(the file regenerates it: see its header). Estimates that depend on the
rounding of the platform (`?lacn2`-based SEP and DIF of random matrices) are
compared to a factor of 3 only; the small structured `?trsna` cases and the
tridiagonal routines, which use no BLAS, are compared tightly. The same file
checks, without reference values, `?lasyf` against the unblocked `?sytf2`
(pivots), `?sytri`, the blocked `?unmrq`, the scaling of `?tgsyl` in later row
blocks, `?laqtr`, `?laln2` and `?gesvx` with N = 0.

The same table holds the workspace of `?gees` and `?gges` (all four types),
which the generated tables of `argument_validation_test.cc` leave out because
the routines take a callback: the optimal size of a query (with and without
sorting), the smallest LWORK the routine accepts, and INFO for one less.
