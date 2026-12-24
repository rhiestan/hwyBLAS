# Differences from the reference implementations

hwyBLAS implements the interfaces of the reference BLAS, CBLAS, LAPACK 3.12.1
and LAPACKE 3.12.1, so their documentation describes what each routine does
(see [Documentation](../README.md#documentation) in the README). This page
lists where hwyBLAS behaves differently. Each LAPACK and LAPACKE item is also
described in a comment at the routine in the source, named in the last
column.

## BLAS and CBLAS

The BLAS routines are not ported from the reference; they compute the same
results up to rounding. Where their behavior differs (error handling, which
elements are read, `?nrm2`, `?rotg`, `?rotmg`, zero elements of x and y, NaN
and Inf, `?trsm` with a tiny diagonal element) is described in
[Conventions](../README.md#conventions) in the README.

Additions to the reference interfaces:

- `hwyblas_set_error_handler` (`hwyblas/hwyblas.h`) replaces `xerbla_`
  and `cblas_xerbla`, which cannot be replaced at link time when hwyBLAS
  is a DLL. The default handlers print a message but, unlike the
  reference ones, do not stop the program.
- The extensions `?axpby`, `i?amin`, `?omatcopy`, `?imatcopy` (as in
  OpenBLAS), and `?gemmt` as another name of `?gemmtr`.
- `hwyblas_target_name` and the environment variable `HWYBLAS_TARGET`,
  which select the SIMD target (see [Building](../README.md#building)).

## LAPACK

The routines are line-by-line ports of LAPACK 3.12.1 (see
[fortran_port.md](fortran_port.md)) and give the same results as the
reference, bitwise for the real routines, except in the cases below.

`hwyblas_set_ilaenv` (`hwyblas/lapack.h`) replaces `ilaenv_`, which
cannot be replaced at link time when hwyBLAS is a DLL. `ilaenv_` returns
the reference's values.

### Fixed reference bugs

The results differ from the reference only in the cases described.

| Routine | Reference LAPACK 3.12.1 | hwyBLAS | Source |
|---------|-------------------------|---------|--------|
| `?syconvf` | For a 2 x 2 pivot, WAY = 'C' sets IPIV(i) = i for the second row, but the format of `?sytrf_rk` needs a negative entry: `?sytrs_3`, `?sytri_3` and `?sycon_3` take it for a 1 x 1 pivot; WAY = 'R' then takes -i for the row to interchange and accesses A out of bounds | IPIV(i) = -i, and WAY = 'R' takes the row from the other entry of the pair, so the round trip restores A and IPIV (`?syconvf_rook` is not affected) | `Syconvf` in `sysv_rk.cc` |
| `?sytf2_rk`, `?hetf2_rk`, `?lasyf_rk`, `?lahef_rk` | N = 0: store E(1) (upper) or E(N) (lower), outside E (`?sytrf_rk` does not call them then) | store nothing | `Sytf2Rk`, `LasyfRk` etc. in `sytrf_rk.cc` |
| `?geqrt3` | N = 0: calls itself with the same arguments until the stack overflows (`?geqrt` never calls it with N = 0) | returns | `Geqrt3`, `geqrt.cc` |
| `sgeqp3`, `dgeqp3` | Decides on blocked code with a workspace of 2*SN for the column norms, which take 2*N; with fixed columns (JPVT) and less than the optimal LWORK, `?laqps` writes up to 2*NFXD elements past WORK | compares with 2*N (blocked code when the workspace suffices for it) | `Geqp3`, `geqp3.cc` |
| `?geqp3` | M = 0, N > 0, with a leading column (JPVT(j) != 0) and LWORK as the workspace query returned it (1): the call of `?unmqr` needs LWORK >= N, rejects it and its INFO = -12 (and XERBLA call) becomes that of `?geqp3`, for valid arguments | INFO = 0 and no XERBLA call (does not call `?unmqr`: no reflectors; JPVT is set as usual) | `Geqp3`, `geqp3.cc` |
| `?ggsvp3`, `?ggsvd3` | Accept any LWORK >= 1, but `?ggsvp3` calls `?geqp3`, which needs 3*N+1 (complex: N+1), carries on when that rejects it and writes past WORK; its column permutation (IWORK) is then not computed | INFO = -24 for an LWORK too small for these calls (`?ggsvd3`: N more); the size of a workspace query is always accepted | `Ggsvp3`, `Ggsvd3`, `ggsvd3.cc` |
| `slarf1l`, `dlarf1l` | SIDE = 'R', v zero except its last element (or N = 1): scales column 1 of C instead of column N | scales column N, as `clarf1l` and `zlarf1l` do | `Larf1l`, `householder.cc` |
| `clatbs`, `zlatbs` | Lower triangular, TRANS = 'T' or 'C', in the scaled solve: leaves out A(j+1, j) when one element is below the diagonal (JLEN = 1), so x is wrong | includes it, as `slatbs` and `dlatbs` do | `LatbsComplex`, `gbsv.cc` |
| `?tgsen` | IJOB = 1, 2 or 4: the minimum LWORK (also returned by the workspace query) leaves `?tgsyl` a workspace of 0, which it rejects, so PL, PR or DIF are not computed | minimum and query are one element larger | `Tgsen`, `tgsen.cc` |
| `ctgsen`, `ztgsen` | IJOB = 3 or 5: the transposed solve of the Difl estimate passes B11 and B22 in the wrong order, so DIF(2) is the estimate of a different operator | passes them as `stgsen` and `dtgsen` do | `Tgsen`, `tgsen.cc` |
| `?gebal` (and `?geev`, `?geevx`, `?gees`, `?geesx`, `?ggev`, ... that call it) | A has a NaN (found while scaling): returns INFO = -3 without setting ILO and IHI, which the callers use anyway; xHSEQR then fails with INFO = -4 and undoing the scaling accesses WR before its first element | sets ILO and IHI to the limits found so far (the INFO returned is the same) | `Gebal` in `hessenberg.cc` |
| `cunmlq` | M, N or K = 0: the workspace query returns 1, which the routine then rejects (INFO = -12) if less than the minimum, as in `LAPACKE_cunmlq` with K = 0 (-13) | the query returns the optimal size, as in `sormlq`, `dormlq` and `zunmlq` | `Unmlq`, `ungqr.cc` |
| `?getc2` (and `?tgsy2`, `?tgsyl`, `?tgsen`, ...) | A(i:n,i:n) holds only NaNs: no pivot is found and the rows and columns of an undefined (uninitialized) index are swapped | no swap | `Getc2` in `tgsen.cc` |
| `sggev`, `dggev` | Eigenvectors, ALPHAI(J) is NaN: it is taken for the first of a complex pair, and the normalization reads column J + 1 of VL and VR, past N for J = N | a NaN is a real eigenvalue | `Ggev` in `ggev.cc` |
| `?syevx`, `?heevx`, `?stevx`, `?syevr`, `?heevr`, `?stevr` | Matrix with NaN or Inf, scaled by the driver: INFO > 0 comes from `?stebz` (up to 4), and the final rescaling of W covers INFO - 1 elements, more than the N of W if N < 4: reads and writes past W | at most N elements | `Heevx`, `Stevx` in `syevx.cc`; `SyevrReal`, `HeevrComplex`, `Stevr` in `syevr.cc` |
| `slasy2`, `dlasy2` | When NaNs fill the rest of the 4 x 4 system (N1 = N2 = 2), no pivot is found and the rows and columns of the previous step's pivot are swapped | no swap (X is NaN in both) | `Lasy2`, `trsen.cc` |
| `slaqr5` | Near the top of the matrix, the check whether to start a new bulge uses `T3 = T2*VT(3)` where `dlaqr5`, `claqr5` and `zlaqr5` use `T1*VT(3)` (a typo: T2 = T1*VT(2)) | uses `T1*VT(3)` as the other three do, so the check is the one the algorithm describes | `Laqr5` in `hseqr.cc` |

### Sizes beyond 32 bits

The interfaces are LP64 (32-bit integers), while workspaces grow as N**2
and strides as N * LDA. The reference computes both in 32-bit arithmetic
and takes them to be small enough.

- Workspace sizes are computed in 64 bits. If the minimum exceeds
  2147483520 (the largest `float` below 2**31), `?gesdd`, `?syevd`,
  `?heevd`, `?stevd`, `?stedc`, `?sygvd`, `?hegvd` and the other drivers
  with workspaces quadratic in N return the INFO of a too small LWORK
  (`?stedc`, `?syevd`, ...: LRWORK), also for a workspace query. The
  reference's formulas wrap around: a query returns INFO = 0 with a size
  that is far too small (`dgesdd` with singular vectors from N of about
  27000, `dsyevd` with eigenvectors from about 32800), which the argument
  check then accepts. A larger optimal size is returned as 2147483520.
- RWORK of `cgesdd`, `zgesdd` (reported as LWORK, INFO = -12) and of
  `cgelsd`, `zgelsd`, and WORK of `?bdsdc` with COMPQ = 'I' (INFO = -3)
  have no length argument; sizes beyond the limit are rejected.
- Offsets of the form (N - 1) * INC are computed in 64 bits, where INC may
  be a leading dimension: for example, `?larf1f` of the reference
  computes the position of the last element of a row-stored reflector in a
  32-bit integer, so LQ and wide SVD routines need
  (N - 1) * LDA < 2**31 there.

### Faster kernels

- `?getrf2` and `?potrf2`, and so `?getrf`, `?potrf` and the drivers that
  use them (`?gesv`, `?posv`, ...), stop their recursion at small blocks,
  which a kernel factors with the unblocked algorithm (`?getf2`, `?potf2`).
  The pivots are the same, but the results are rounded differently. Apart
  from the bug fixes above, this is the only difference in the real
  results from the reference (`factor_kernels.h`, `getrf.cc`, `potrf.cc`).
- `?lasr` (the plane rotations of `?bdsqr`, `?steqr` and `?bdsdc`) runs in
  a SIMD kernel, and `?steqr` applies its rotations in blocks of columns,
  both with the same operations on each element in the same order as the
  reference: the results are identical (`rotation_kernels.cc`,
  `steqr.cc`).

### Behavior kept from the reference

- `?syevr` and `?heevr` may not return for a matrix with a NaN or an Inf (a
  NaN from order 3, an Inf at order 64): the MRRR algorithm (`?stemr`, in
  `?larrb`) loops forever. The reference does the same, so callers should
  check their matrices for NaN and Inf first.

## LAPACKE

The functions have the reference LAPACKE's interface and behavior, except
for these fixes (documented at the function in `src/lapack/lapacke*.cc`,
the ones visible to callers also in `hwyblas/lapacke.h`).

| Function | Reference LAPACKE 3.12.1 | hwyBLAS |
|----------|--------------------------|---------|
| `LAPACKE_?gesvx` | Row-major, FACT = 'E': does not copy the equilibrated B back | copies it back, as in column-major layout |
| `LAPACKE_?gbsvx` | Row-major, FACT = 'E': does not copy the equilibrated B back | copies it back, as in column-major layout |
| `LAPACKE_?langb_work` | Row-major: passes the array on as the band storage of A**T (with KL and KU exchanged), which it is not, so the norm is of other elements | transposes the band, as the other LAPACKE functions do |
| `LAPACKE_sgeesx`, `LAPACKE_dgeesx` | Passes the IWORK(1) of the workspace query as LIWORK, which is 0 for N = 1 and SENSE = 'V' or 'B', and `?geesx` rejects it | LIWORK is at least 1 |
| `LAPACKE_strsen`, `LAPACKE_dtrsen` | Passes no IWORK for JOB = 'N' or 'E', although `?trsen` writes IWORK(1): crashes | always passes IWORK |
| `LAPACKE_?syconv` | Row-major: transposes LDA rows of A, reading and writing past its N rows if LDA > N | transposes the N x N matrix |
| `LAPACKE_?lacpy`, `LAPACKE_?lacp2` | Row-major: the elements of B outside the triangle UPLO become undefined | they are kept |
| `LAPACKE_?lange_work`, `?lansy_work`, `?lanhe_work`, `?lantr_work` | Invalid `matrix_layout`: report it and return 0, which looks like a norm | return -1, as the functions without `_work` do |
| `LAPACKE_zunmtr` | Checks all of A for NaN, although only the triangle UPLO is read (`LAPACKE_cunmtr` checks the triangle) | checks the triangle |
| `LAPACKE_cunmlq`, `LAPACKE_zunmlq` | SIDE = 'R': checks and copies A as K x M | K x N, as `LAPACKE_?ormlq` |
| `LAPACKE_cunmbr`, `LAPACKE_zunmbr` | VECT = 'P', NQ > K: checks and copies only min(NQ, K) of the NQ columns of A | all NQ columns, as `LAPACKE_?ormbr` |
| `LAPACKE_?ormrq`, `?unmrq`, `?ormrz`, `?unmrz` | SIDE = 'R': checks and copies A as K x M (and checks LDA against M in row-major layout) | K x N |
| `LAPACKE_?gemqrt` | Allocates M*NB elements of work, where SIDE = 'L' needs N*NB; in row-major layout, copies LDV x K of V and LDT x NB of T, which reads past V, or passes an invalid LDV or only NB of the K columns of T | allocates N*NB (SIDE = 'L') or M*NB; copies V as Q x K and T as NB x K, as `LAPACKE_?geqrt` returns them |
| `LAPACKE_?sysv_aa`, `?hesv_aa` and others whose workspace query returns 0 | Allocates 0 elements, and the routine writes WORK(1) (complex, N = 0): heap overflow | allocates at least one element |
| `LAPACKE_?sytrf_aa`, `?sytrs_aa`, `?sysv_aa` and the `he` forms | N = 0, complex: the queried workspace (0, or 3*N-2 = -2 for `?sytrs_aa`) is rejected by the routine or cannot be allocated: a valid call fails | returns 0 |
| `LAPACKE_?syswapr`, `?heswapr` | Row-major: does not check LDA | LDA < N: -5 |
| `LAPACKE_chesv_rk` | A NaN in B: returns -10, the position of LDB | -9, as `LAPACKE_csysv_rk` |
| `LAPACKE_?tpcon`, `?tprfs`, `?tptri`, `?tptrs` and the others that check a packed triangle for NaN | DIAG = 'U': takes the packed array for the other of the two packings (column-major upper and lower), so it reads the diagonal and leaves out elements off it | checks the elements off the diagonal |
| `LAPACKE_?sytri2x`, `LAPACKE_?hetri2x` | Allocates N+NB+1 elements of work, where `?sytri2x` uses (N+NB+1)*(NB+3): writes past it | allocates (N+NB+1)*(NB+3) |

## Keeping this page current

A new deviation is documented in a comment at the routine (as described in
[fortran_port.md](fortran_port.md)) and, if users can notice it, added
here.
