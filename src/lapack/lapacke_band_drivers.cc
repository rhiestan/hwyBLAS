// LAPACKE functions of the band and tridiagonal norms, equilibration,
// condition estimates, refinement, expert drivers, xTBTRS and xGBBRD (see
// lapacke_band.cc and lapacke_util.h). The arguments of the templates are
// those of the internal routines: WORK, RWORK and IWORK, of which a type
// takes two.
//
// Derived from LAPACKE, Copyright (c) 2010, Intel Corp. (BSD license), and
// LAPACK, see LICENSE-LAPACK.
#include <algorithm>
#include <string>

#include "hwyblas/lapacke.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"
#include "src/lapack/lapacke_util.h"

namespace hwyblas {
namespace lapacke {
namespace {

// A copy of `arg` that the routine only reads.
template <typename T>
MatrixArg<T> ReadOnly(MatrixArg<T> arg) {
  arg.out = false;
  return arg;
}

template <typename T>
lapack_int GbequWork(int matrix_layout, lapack_int m, lapack_int n,
                     lapack_int kl, lapack_int ku, const T* ab, lapack_int ldab,
                     RealT<T>* r, RealT<T>* c, RealT<T>* rowcnd,
                     RealT<T>* colcnd, RealT<T>* amax) {
  return CallWork<T, 1>(
      matrix_layout, Name<T>("gbequ_work"), false,
      {{ReadOnly(Band(const_cast<T*>(ab), m, n, kl, ku, ldab, -7))}},
      [&](auto& p, auto& ld) {
        return lapack::Gbequ<T>(m, n, kl, ku, p[0], ld[0], r, c, rowcnd, colcnd,
                                amax);
      });
}

template <typename T>
lapack_int Gbequ(int matrix_layout, lapack_int m, lapack_int n, lapack_int kl,
                 lapack_int ku, const T* ab, lapack_int ldab, RealT<T>* r,
                 RealT<T>* c, RealT<T>* rowcnd, RealT<T>* colcnd,
                 RealT<T>* amax) {
  const std::string name = Name<T>("gbequ");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (GbNancheck(matrix_layout, m, n, kl, ku, ab, ldab)) return -6;
  }
  return GbequWork(matrix_layout, m, n, kl, ku, ab, ldab, r, c, rowcnd, colcnd,
                   amax);
}

template <typename T>
lapack_int PbequWork(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                     const T* ab, lapack_int ldab, RealT<T>* s, RealT<T>* scond,
                     RealT<T>* amax) {
  return CallWork<T, 1>(
      matrix_layout, Name<T>("pbequ_work"), false,
      {{ReadOnly(SymmetricBand(const_cast<T*>(ab), uplo, n, kd, ldab, -6))}},
      [&](auto& p, auto& ld) {
        return lapack::Pbequ<T>(uplo, n, kd, p[0], ld[0], s, scond, amax);
      });
}

template <typename T>
lapack_int Pbequ(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                 const T* ab, lapack_int ldab, RealT<T>* s, RealT<T>* scond,
                 RealT<T>* amax) {
  const std::string name = Name<T>("pbequ");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PbNancheck(matrix_layout, uplo, n, kd, ab, ldab)) return -5;
  }
  return PbequWork(matrix_layout, uplo, n, kd, ab, ldab, s, scond, amax);
}

template <typename T>
lapack_int TbtrsWork(int matrix_layout, char uplo, char trans, char diag,
                     lapack_int n, lapack_int kd, lapack_int nrhs, const T* ab,
                     lapack_int ldab, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("tbtrs_work"), false,
      {{ReadOnly(SymmetricBand(const_cast<T*>(ab), uplo, n, kd, ldab, -9)),
        {b, n, nrhs, ldb, -11}}},
      [&](auto& p, auto& ld) {
        return lapack::Tbtrs<T>(uplo, trans, diag, n, kd, nrhs, p[0], ld[0],
                                p[1], ld[1]);
      });
}

template <typename T>
lapack_int Tbtrs(int matrix_layout, char uplo, char trans, char diag,
                 lapack_int n, lapack_int kd, lapack_int nrhs, const T* ab,
                 lapack_int ldab, T* b, lapack_int ldb) {
  const std::string name = Name<T>("tbtrs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TbNancheck(matrix_layout, uplo, diag, n, kd, ab, ldab)) return -8;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -10;
  }
  return TbtrsWork(matrix_layout, uplo, trans, diag, n, kd, nrhs, ab, ldab, b,
                   ldb);
}

template <typename T>
lapack_int GbbrdWork(int matrix_layout, char vect, lapack_int m, lapack_int n,
                     lapack_int ncc, lapack_int kl, lapack_int ku, T* ab,
                     lapack_int ldab, RealT<T>* d, RealT<T>* e, T* q,
                     lapack_int ldq, T* pt, lapack_int ldpt, T* c,
                     lapack_int ldc, T* work, RealT<T>* rwork,
                     lapack_int* /*iwork*/) {
  const bool both = lapack::Lsame(vect, 'B');
  const bool wantq = both || lapack::Lsame(vect, 'Q');
  const bool wantpt = both || lapack::Lsame(vect, 'P');
  MatrixArg<T> c_arg = Optional(c, m, ncc, ldc, -17, ncc != 0, ncc != 0);
  MatrixArg<T> pt_arg = Optional(pt, n, n, ldpt, -15, false, wantpt);
  MatrixArg<T> q_arg = Optional(q, m, m, ldq, -13, false, wantq);
  return CallWork<T, 4>(
      matrix_layout, Name<T>("gbbrd_work"), false,
      {{Band(ab, m, n, kl, ku, ldab, -9), c_arg, pt_arg, q_arg}},
      [&](auto& p, auto& ld) {
        return lapack::Gbbrd<T>(vect, m, n, ncc, kl, ku, p[0], ld[0], d, e,
                                p[3], ld[3], p[2], ld[2], p[1], ld[1], work,
                                rwork);
      });
}

template <typename T>
lapack_int Gbbrd(int matrix_layout, char vect, lapack_int m, lapack_int n,
                 lapack_int ncc, lapack_int kl, lapack_int ku, T* ab,
                 lapack_int ldab, RealT<T>* d, RealT<T>* e, T* q,
                 lapack_int ldq, T* pt, lapack_int ldpt, T* c, lapack_int ldc) {
  const std::string name = Name<T>("gbbrd");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (GbNancheck(matrix_layout, m, n, kl, ku, ab, ldab)) return -8;
    if (ncc != 0 && GeNancheck(matrix_layout, m, ncc, c, ldc)) return -16;
  }
  return WithWork<T>(
      name, 2 * std::max(m, n), 1, std::max(m, n), std::max(m, n),
      [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        return GbbrdWork(matrix_layout, vect, m, n, ncc, kl, ku, ab, ldab, d, e,
                         q, ldq, pt, ldpt, c, ldc, work, rwork, iwork);
      });
}

template <typename T>
lapack_int GbrfsWork(int matrix_layout, char trans, lapack_int n, lapack_int kl,
                     lapack_int ku, lapack_int nrhs, const T* ab,
                     lapack_int ldab, const T* afb, lapack_int ldafb,
                     const lapack_int* ipiv, const T* b, lapack_int ldb, T* x,
                     lapack_int ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 4>(
      matrix_layout, Name<T>("gbrfs_work"), false,
      {{ReadOnly(Band(const_cast<T*>(ab), n, n, kl, ku, ldab, -8)),
        ReadOnly(Band(const_cast<T*>(afb), n, n, kl, kl + ku, ldafb, -10)),
        Input(b, n, nrhs, ldb, -13),
        {x, n, nrhs, ldx, -15}}},
      [&](auto& p, auto& ld) {
        return lapack::Gbrfs<T>(trans, n, kl, ku, nrhs, p[0], ld[0], p[1],
                                ld[1], ipiv, p[2], ld[2], p[3], ld[3], ferr,
                                berr, work, rwork, iwork);
      });
}

template <typename T>
lapack_int Gbrfs(int matrix_layout, char trans, lapack_int n, lapack_int kl,
                 lapack_int ku, lapack_int nrhs, const T* ab, lapack_int ldab,
                 const T* afb, lapack_int ldafb, const lapack_int* ipiv,
                 const T* b, lapack_int ldb, T* x, lapack_int ldx,
                 RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("gbrfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (GbNancheck(matrix_layout, n, n, kl, ku, ab, ldab)) return -7;
    if (GbNancheck(matrix_layout, n, n, kl, kl + ku, afb, ldafb)) return -9;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -12;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -14;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return GbrfsWork(matrix_layout, trans, n, kl, ku, nrhs,
                                        ab, ldab, afb, ldafb, ipiv, b, ldb, x,
                                        ldx, ferr, berr, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int GbsvxWork(int matrix_layout, char fact, char trans, lapack_int n,
                     lapack_int kl, lapack_int ku, lapack_int nrhs, T* ab,
                     lapack_int ldab, T* afb, lapack_int ldafb,
                     lapack_int* ipiv, char* equed, RealT<T>* r, RealT<T>* c,
                     T* b, lapack_int ldb, T* x, lapack_int ldx,
                     RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  const bool given = lapack::Lsame(fact, 'F');
  const bool equilibrate = lapack::Lsame(fact, 'E');
  MatrixArg<T> ab_arg = Band(ab, n, n, kl, ku, ldab, -9);
  ab_arg.out = equilibrate;
  MatrixArg<T> afb_arg = Band(afb, n, n, kl, kl + ku, ldafb, -11);
  afb_arg.in = given;
  afb_arg.out = !given;
  // As for xGESVX, B is also copied back for FACT = 'E' (deviation).
  MatrixArg<T> b_arg{b, n, nrhs, ldb, -17};
  b_arg.out = given || equilibrate;
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -19};
  x_arg.in = false;
  return CallWork<T, 4>(
      matrix_layout, Name<T>("gbsvx_work"), false,
      {{ab_arg, afb_arg, b_arg, x_arg}}, [&](auto& p, auto& ld) {
        return lapack::Gbsvx<T>(fact, trans, n, kl, ku, nrhs, p[0], ld[0], p[1],
                                ld[1], ipiv, equed, r, c, p[2], ld[2], p[3],
                                ld[3], rcond, ferr, berr, work, rwork, iwork);
      });
}

template <typename T>
lapack_int Gbsvx(int matrix_layout, char fact, char trans, lapack_int n,
                 lapack_int kl, lapack_int ku, lapack_int nrhs, T* ab,
                 lapack_int ldab, T* afb, lapack_int ldafb, lapack_int* ipiv,
                 char* equed, RealT<T>* r, RealT<T>* c, T* b, lapack_int ldb,
                 T* x, lapack_int ldx, RealT<T>* rcond, RealT<T>* ferr,
                 RealT<T>* berr, RealT<T>* rpivot) {
  const std::string name = Name<T>("gbsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (GbNancheck(matrix_layout, n, n, kl, ku, ab, ldab)) return -8;
    if (given && GbNancheck(matrix_layout, n, n, kl, kl + ku, afb, ldafb)) {
      return -10;
    }
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -16;
    if (given && (lapack::Lsame(*equed, 'B') || lapack::Lsame(*equed, 'C')) &&
        VectorNancheck(n, c, 1)) {
      return -15;
    }
    if (given && (lapack::Lsame(*equed, 'B') || lapack::Lsame(*equed, 'R')) &&
        VectorNancheck(n, r, 1)) {
      return -14;
    }
  }
  return WithWork<T>(
      name, 3 * n, n, 2 * n, n,
      [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        const lapack_int info =
            GbsvxWork(matrix_layout, fact, trans, n, kl, ku, nrhs, ab, ldab,
                      afb, ldafb, ipiv, equed, r, c, b, ldb, x, ldx, rcond,
                      ferr, berr, work, rwork, iwork);
        *rpivot =
            // As LAPACK: rpivot is undefined after an argument error.
            IsComplex<T>::value ? rwork[0]
                                // NOLINTNEXTLINE(clang-analyzer-*)
                                : std::real(work[0]);
        return info;
      });
}

template <typename T>
lapack_int GtconWork(char norm, lapack_int n, const T* dl, const T* d,
                     const T* du, const T* du2, const lapack_int* ipiv,
                     RealT<T> anorm, RealT<T>* rcond, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  (void)rwork;
  const lapack_int info = lapack::Gtcon<T>(norm, n, dl, d, du, du2, ipiv, anorm,
                                           rcond, work, iwork);
  // No matrix_layout argument: INFO is the argument's position as it is.
  return info;
}

template <typename T>
lapack_int Gtcon(char norm, lapack_int n, const T* dl, const T* d, const T* du,
                 const T* du2, const lapack_int* ipiv, RealT<T> anorm,
                 RealT<T>* rcond) {
  if (NanCheck()) {
    if (VectorNancheck(1, &anorm, 1)) return -8;
    if (VectorNancheck(n, d, 1)) return -4;
    if (VectorNancheck(n - 1, dl, 1)) return -3;
    if (VectorNancheck(n - 1, du, 1)) return -5;
    if (VectorNancheck(n - 2, du2, 1)) return -6;
  }
  const std::string name = Name<T>("gtcon");
  return WithWork<T>(name, 2 * n, n, 2 * n, 1,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return GtconWork(norm, n, dl, d, du, du2, ipiv, anorm,
                                        rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int GtrfsWork(int matrix_layout, char trans, lapack_int n,
                     lapack_int nrhs, const T* dl, const T* d, const T* du,
                     const T* dlf, const T* df, const T* duf, const T* du2,
                     const lapack_int* ipiv, const T* b, lapack_int ldb, T* x,
                     lapack_int ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 2>(matrix_layout, Name<T>("gtrfs_work"), false,
                        {{Input(b, n, nrhs, ldb, -14), {x, n, nrhs, ldx, -16}}},
                        [&](auto& p, auto& ld) {
                          return lapack::Gtrfs<T>(trans, n, nrhs, dl, d, du,
                                                  dlf, df, duf, du2, ipiv, p[0],
                                                  ld[0], p[1], ld[1], ferr,
                                                  berr, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Gtrfs(int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
                 const T* dl, const T* d, const T* du, const T* dlf,
                 const T* df, const T* duf, const T* du2,
                 const lapack_int* ipiv, const T* b, lapack_int ldb, T* x,
                 lapack_int ldx, RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("gtrfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -13;
    if (VectorNancheck(n, d, 1)) return -6;
    if (VectorNancheck(n, df, 1)) return -9;
    if (VectorNancheck(n - 1, dl, 1)) return -5;
    if (VectorNancheck(n - 1, dlf, 1)) return -8;
    if (VectorNancheck(n - 1, du, 1)) return -7;
    if (VectorNancheck(n - 2, du2, 1)) return -11;
    if (VectorNancheck(n - 1, duf, 1)) return -10;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -15;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return GtrfsWork(matrix_layout, trans, n, nrhs, dl, d,
                                        du, dlf, df, duf, du2, ipiv, b, ldb, x,
                                        ldx, ferr, berr, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int GtsvxWork(int matrix_layout, char fact, char trans, lapack_int n,
                     lapack_int nrhs, const T* dl, const T* d, const T* du,
                     T* dlf, T* df, T* duf, T* du2, lapack_int* ipiv,
                     const T* b, lapack_int ldb, T* x, lapack_int ldx,
                     RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -17};
  x_arg.in = false;
  return CallWork<T, 2>(
      matrix_layout, Name<T>("gtsvx_work"), false,
      {{Input(b, n, nrhs, ldb, -15), x_arg}}, [&](auto& p, auto& ld) {
        return lapack::Gtsvx<T>(fact, trans, n, nrhs, dl, d, du, dlf, df, duf,
                                du2, ipiv, p[0], ld[0], p[1], ld[1], rcond,
                                ferr, berr, work, rwork, iwork);
      });
}

template <typename T>
lapack_int Gtsvx(int matrix_layout, char fact, char trans, lapack_int n,
                 lapack_int nrhs, const T* dl, const T* d, const T* du, T* dlf,
                 T* df, T* duf, T* du2, lapack_int* ipiv, const T* b,
                 lapack_int ldb, T* x, lapack_int ldx, RealT<T>* rcond,
                 RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("gtsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -14;
    if (VectorNancheck(n, d, 1)) return -7;
    if (given && VectorNancheck(n, df, 1)) return -10;
    if (VectorNancheck(n - 1, dl, 1)) return -6;
    if (given && VectorNancheck(n - 1, dlf, 1)) return -9;
    if (VectorNancheck(n - 1, du, 1)) return -8;
    if (given && VectorNancheck(n - 2, du2, 1)) return -12;
    if (given && VectorNancheck(n - 1, duf, 1)) return -11;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return GtsvxWork(matrix_layout, fact, trans, n, nrhs, dl,
                                        d, du, dlf, df, duf, du2, ipiv, b, ldb,
                                        x, ldx, rcond, ferr, berr, work, rwork,
                                        iwork);
                     });
}

template <typename T>
lapack_int PtconWork(
    lapack_int n, const RealT<T>* d, const T* e, RealT<T> anorm,
    RealT<T>* rcond, T* work, RealT<T>* rwork,
    lapack_int* iwork) {  // NOLINT(readability-non-const-parameter)
  (void)iwork;
  RealT<T>* scratch = rwork;
  if constexpr (!IsComplex<T>::value) scratch = work;
  const lapack_int info = lapack::Ptcon<T>(n, d, e, anorm, rcond, scratch);
  // No matrix_layout argument: INFO is the argument's position as it is.
  return info;
}

template <typename T>
lapack_int Ptcon(lapack_int n, const RealT<T>* d, const T* e, RealT<T> anorm,
                 RealT<T>* rcond) {
  if (NanCheck()) {
    if (VectorNancheck(1, &anorm, 1)) return -4;
    if (VectorNancheck(n, d, 1)) return -2;
    if (VectorNancheck(n - 1, e, 1)) return -3;
  }
  const std::string name = Name<T>("ptcon");
  return WithWork<T>(
      name, n, 1, 1, n, [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        return PtconWork(n, d, e, anorm, rcond, work, rwork, iwork);
      });
}

template <typename T>
lapack_int PtrfsWork(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const RealT<T>* d, const T* e, const RealT<T>* df, const T* ef, const T* b,
    lapack_int ldb, T* x, lapack_int ldx, RealT<T>* ferr, RealT<T>* berr,
    T* work, RealT<T>* rwork,
    lapack_int* iwork) {  // NOLINT(readability-non-const-parameter)
  (void)iwork;
  constexpr lapack_int kShift = IsComplex<T>::value ? 1 : 0;
  return CallWork<T, 2>(
      matrix_layout, Name<T>("ptrfs_work"), false,
      {{Input(b, n, nrhs, ldb, -9 - kShift), {x, n, nrhs, ldx, -11 - kShift}}},
      [&](auto& p, auto& ld) {
        return lapack::Ptrfs<T>(uplo, n, nrhs, d, e, df, ef, p[0], ld[0], p[1],
                                ld[1], ferr, berr, work, rwork);
      });
}

template <typename T>
lapack_int Ptrfs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const RealT<T>* d, const T* e, const RealT<T>* df, const T* ef,
                 const T* b, lapack_int ldb, T* x, lapack_int ldx,
                 RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("ptrfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    constexpr lapack_int kShift = IsComplex<T>::value ? 1 : 0;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8 - kShift;
    if (VectorNancheck(n, d, 1)) return -4 - kShift;
    if (VectorNancheck(n, df, 1)) return -6 - kShift;
    if (VectorNancheck(n - 1, e, 1)) return -5 - kShift;
    if (VectorNancheck(n - 1, ef, 1)) return -7 - kShift;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -10 - kShift;
  }
  return WithWork<T>(
      name, 2 * n, 1, n, n, [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        return PtrfsWork(matrix_layout, uplo, n, nrhs, d, e, df, ef, b, ldb, x,
                         ldx, ferr, berr, work, rwork, iwork);
      });
}

template <typename T>
lapack_int PtsvxWork(
    int matrix_layout, char fact, lapack_int n, lapack_int nrhs,
    const RealT<T>* d, const T* e, RealT<T>* df, T* ef, const T* b,
    lapack_int ldb, T* x, lapack_int ldx, RealT<T>* rcond, RealT<T>* ferr,
    RealT<T>* berr, T* work, RealT<T>* rwork,
    lapack_int* iwork) {  // NOLINT(readability-non-const-parameter)
  (void)iwork;
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -12};
  x_arg.in = false;
  return CallWork<T, 2>(
      matrix_layout, Name<T>("ptsvx_work"), false,
      {{Input(b, n, nrhs, ldb, -10), x_arg}}, [&](auto& p, auto& ld) {
        return lapack::Ptsvx<T>(fact, n, nrhs, d, e, df, ef, p[0], ld[0], p[1],
                                ld[1], rcond, ferr, berr, work, rwork);
      });
}

template <typename T>
lapack_int Ptsvx(int matrix_layout, char fact, lapack_int n, lapack_int nrhs,
                 const RealT<T>* d, const T* e, RealT<T>* df, T* ef, const T* b,
                 lapack_int ldb, T* x, lapack_int ldx, RealT<T>* rcond,
                 RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("ptsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -9;
    if (VectorNancheck(n, d, 1)) return -5;
    if (given && VectorNancheck(n, df, 1)) return -7;
    if (VectorNancheck(n - 1, e, 1)) return -6;
    if (given && VectorNancheck(n - 1, ef, 1)) return -8;
  }
  return WithWork<T>(
      name, 2 * n, 1, n, n, [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        return PtsvxWork(matrix_layout, fact, n, nrhs, d, e, df, ef, b, ldb, x,
                         ldx, rcond, ferr, berr, work, rwork, iwork);
      });
}

template <typename T>
lapack_int PbconWork(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                     const T* ab, lapack_int ldab, RealT<T> anorm,
                     RealT<T>* rcond, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  return CallWork<T, 1>(
      matrix_layout, Name<T>("pbcon_work"), false,
      {{ReadOnly(SymmetricBand(const_cast<T*>(ab), uplo, n, kd, ldab, -6))}},
      [&](auto& p, auto& ld) {
        return lapack::Pbcon<T>(uplo, n, kd, p[0], ld[0], anorm, rcond, work,
                                rwork, iwork);
      });
}

template <typename T>
lapack_int Pbcon(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                 const T* ab, lapack_int ldab, RealT<T> anorm,
                 RealT<T>* rcond) {
  const std::string name = Name<T>("pbcon");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PbNancheck(matrix_layout, uplo, n, kd, ab, ldab)) return -5;
    if (VectorNancheck(1, &anorm, 1)) return -7;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return PbconWork(matrix_layout, uplo, n, kd, ab, ldab,
                                        anorm, rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int PbrfsWork(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                     lapack_int nrhs, const T* ab, lapack_int ldab,
                     const T* afb, lapack_int ldafb, const T* b, lapack_int ldb,
                     T* x, lapack_int ldx, RealT<T>* ferr, RealT<T>* berr,
                     T* work, RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 4>(
      matrix_layout, Name<T>("pbrfs_work"), false,
      {{ReadOnly(SymmetricBand(const_cast<T*>(ab), uplo, n, kd, ldab, -7)),
        ReadOnly(SymmetricBand(const_cast<T*>(afb), uplo, n, kd, ldafb, -9)),
        Input(b, n, nrhs, ldb, -11),
        {x, n, nrhs, ldx, -13}}},
      [&](auto& p, auto& ld) {
        return lapack::Pbrfs<T>(uplo, n, kd, nrhs, p[0], ld[0], p[1], ld[1],
                                p[2], ld[2], p[3], ld[3], ferr, berr, work,
                                rwork, iwork);
      });
}

template <typename T>
lapack_int Pbrfs(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                 lapack_int nrhs, const T* ab, lapack_int ldab, const T* afb,
                 lapack_int ldafb, const T* b, lapack_int ldb, T* x,
                 lapack_int ldx, RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("pbrfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PbNancheck(matrix_layout, uplo, n, kd, ab, ldab)) return -6;
    if (PbNancheck(matrix_layout, uplo, n, kd, afb, ldafb)) return -8;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -10;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -12;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return PbrfsWork(matrix_layout, uplo, n, kd, nrhs, ab,
                                        ldab, afb, ldafb, b, ldb, x, ldx, ferr,
                                        berr, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int PbsvxWork(int matrix_layout, char fact, char uplo, lapack_int n,
                     lapack_int kd, lapack_int nrhs, T* ab, lapack_int ldab,
                     T* afb, lapack_int ldafb, char* equed, RealT<T>* s, T* b,
                     lapack_int ldb, T* x, lapack_int ldx, RealT<T>* rcond,
                     RealT<T>* ferr, RealT<T>* berr, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  const bool given = lapack::Lsame(fact, 'F');
  MatrixArg<T> ab_arg = SymmetricBand(ab, uplo, n, kd, ldab, -8);
  ab_arg.out = lapack::Lsame(fact, 'E');
  MatrixArg<T> afb_arg = SymmetricBand(afb, uplo, n, kd, ldafb, -10);
  afb_arg.in = given;
  afb_arg.out = !given;
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -16};
  x_arg.in = false;
  return CallWork<T, 4>(matrix_layout, Name<T>("pbsvx_work"), false,
                        {{ab_arg, afb_arg, {b, n, nrhs, ldb, -14}, x_arg}},
                        [&](auto& p, auto& ld) {
                          return lapack::Pbsvx<T>(
                              fact, uplo, n, kd, nrhs, p[0], ld[0], p[1], ld[1],
                              equed, s, p[2], ld[2], p[3], ld[3], rcond, ferr,
                              berr, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Pbsvx(int matrix_layout, char fact, char uplo, lapack_int n,
                 lapack_int kd, lapack_int nrhs, T* ab, lapack_int ldab, T* afb,
                 lapack_int ldafb, char* equed, RealT<T>* s, T* b,
                 lapack_int ldb, T* x, lapack_int ldx, RealT<T>* rcond,
                 RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("pbsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (PbNancheck(matrix_layout, uplo, n, kd, ab, ldab)) return -7;
    if (given && PbNancheck(matrix_layout, uplo, n, kd, afb, ldafb)) return -9;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -13;
    if (given && lapack::Lsame(*equed, 'Y') && VectorNancheck(n, s, 1)) {
      return -12;
    }
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return PbsvxWork(matrix_layout, fact, uplo, n, kd, nrhs,
                                        ab, ldab, afb, ldafb, equed, s, b, ldb,
                                        x, ldx, rcond, ferr, berr, work, rwork,
                                        iwork);
                     });
}

template <typename T>
lapack_int TbconWork(int matrix_layout, char norm, char uplo, char diag,
                     lapack_int n, lapack_int kd, const T* ab, lapack_int ldab,
                     RealT<T>* rcond, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  return CallWork<T, 1>(
      matrix_layout, Name<T>("tbcon_work"), false,
      {{ReadOnly(SymmetricBand(const_cast<T*>(ab), uplo, n, kd, ldab, -8))}},
      [&](auto& p, auto& ld) {
        return lapack::Tbcon<T>(norm, uplo, diag, n, kd, p[0], ld[0], rcond,
                                work, rwork, iwork);
      });
}

template <typename T>
lapack_int Tbcon(int matrix_layout, char norm, char uplo, char diag,
                 lapack_int n, lapack_int kd, const T* ab, lapack_int ldab,
                 RealT<T>* rcond) {
  const std::string name = Name<T>("tbcon");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TbNancheck(matrix_layout, uplo, diag, n, kd, ab, ldab)) return -7;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return TbconWork(matrix_layout, norm, uplo, diag, n, kd,
                                        ab, ldab, rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int TbrfsWork(int matrix_layout, char uplo, char trans, char diag,
                     lapack_int n, lapack_int kd, lapack_int nrhs, const T* ab,
                     lapack_int ldab, const T* b, lapack_int ldb, const T* x,
                     lapack_int ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 3>(
      matrix_layout, Name<T>("tbrfs_work"), false,
      {{ReadOnly(SymmetricBand(const_cast<T*>(ab), uplo, n, kd, ldab, -9)),
        Input(b, n, nrhs, ldb, -11), Input(x, n, nrhs, ldx, -13)}},
      [&](auto& p, auto& ld) {
        return lapack::Tbrfs<T>(uplo, trans, diag, n, kd, nrhs, p[0], ld[0],
                                p[1], ld[1], p[2], ld[2], ferr, berr, work,
                                rwork, iwork);
      });
}

template <typename T>
lapack_int Tbrfs(int matrix_layout, char uplo, char trans, char diag,
                 lapack_int n, lapack_int kd, lapack_int nrhs, const T* ab,
                 lapack_int ldab, const T* b, lapack_int ldb, const T* x,
                 lapack_int ldx, RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("tbrfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TbNancheck(matrix_layout, uplo, diag, n, kd, ab, ldab)) return -8;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -10;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -12;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return TbrfsWork(matrix_layout, uplo, trans, diag, n, kd,
                                        nrhs, ab, ldab, b, ldb, x, ldx, ferr,
                                        berr, work, rwork, iwork);
                     });
}

// xLANGB returns the norm, or a negative INFO as a value. A row-major band
// matrix is transposed like the other band arguments (deviation: the
// reference passes it on unchanged).
template <typename T>
RealT<T> LangbWork(int matrix_layout, char norm, lapack_int n, lapack_int kl,
                   lapack_int ku, const T* ab, lapack_int ldab,
                   RealT<T>* work) {
  RealT<T> value = 0;
  const lapack_int info = CallWork<T, 1>(
      matrix_layout, Name<T>("langb_work"), false,
      {{ReadOnly(Band(const_cast<T*>(ab), n, n, kl, ku, ldab, -7))}},
      [&](auto& p, auto& ld) {
        value = lapack::Langb<T>(norm, n, kl, ku, p[0], ld[0], work);
        return lapack_int{0};
      });
  return info != 0 ? static_cast<RealT<T>>(info) : value;
}

template <typename T>
RealT<T> Langb(int matrix_layout, char norm, lapack_int n, lapack_int kl,
               lapack_int ku, const T* ab, lapack_int ldab) {
  using R = RealT<T>;
  const std::string name = Name<T>("langb");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return R(-1);
  }
  if (NanCheck() && GbNancheck(matrix_layout, n, n, kl, ku, ab, ldab)) {
    return R(-6);
  }
  R value = 0;
  const lapack_int info = MaybeWithWorkArray<R>(
      name, lapack::Lsame(norm, 'I'), std::max<lapack_int>(1, n), [&](R* work) {
        value = LangbWork(matrix_layout, norm, n, kl, ku, ab, ldab, work);
        return lapack_int{0};
      });
  return info != 0 ? static_cast<R>(info) : value;
}

}  // namespace
}  // namespace lapacke
}  // namespace hwyblas

namespace lapacke = hwyblas::lapacke;

extern "C" {

HWYBLAS_API lapack_int LAPACKE_sgbequ_work(int matrix_layout, lapack_int m,
                                           lapack_int n, lapack_int kl,
                                           lapack_int ku, const float* ab,
                                           lapack_int ldab, float* r, float* c,
                                           float* rowcnd, float* colcnd,
                                           float* amax) {
  return lapacke::GbequWork<float>(matrix_layout, m, n, kl, ku, ab, ldab, r, c,
                                   rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_sgbequ(int matrix_layout, lapack_int m,
                                      lapack_int n, lapack_int kl,
                                      lapack_int ku, const float* ab,
                                      lapack_int ldab, float* r, float* c,
                                      float* rowcnd, float* colcnd,
                                      float* amax) {
  return lapacke::Gbequ<float>(matrix_layout, m, n, kl, ku, ab, ldab, r, c,
                               rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_spbequ_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int kd,
                                           const float* ab, lapack_int ldab,
                                           float* s, float* scond,
                                           float* amax) {
  return lapacke::PbequWork<float>(matrix_layout, uplo, n, kd, ab, ldab, s,
                                   scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_spbequ(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const float* ab, lapack_int ldab,
                                      float* s, float* scond, float* amax) {
  return lapacke::Pbequ<float>(matrix_layout, uplo, n, kd, ab, ldab, s, scond,
                               amax);
}

HWYBLAS_API lapack_int LAPACKE_stbtrs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int kd, lapack_int nrhs,
                                           const float* ab, lapack_int ldab,
                                           float* b, lapack_int ldb) {
  return lapacke::TbtrsWork<float>(matrix_layout, uplo, trans, diag, n, kd,
                                   nrhs, ab, ldab, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_stbtrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int kd,
                                      lapack_int nrhs, const float* ab,
                                      lapack_int ldab, float* b,
                                      lapack_int ldb) {
  return lapacke::Tbtrs<float>(matrix_layout, uplo, trans, diag, n, kd, nrhs,
                               ab, ldab, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_sgbbrd_work(
    int matrix_layout, char vect, lapack_int m, lapack_int n, lapack_int ncc,
    lapack_int kl, lapack_int ku, float* ab, lapack_int ldab, float* d,
    float* e, float* q, lapack_int ldq, float* pt, lapack_int ldpt, float* c,
    lapack_int ldc, float* work, lapack_int* iwork) {
  return lapacke::GbbrdWork<float>(matrix_layout, vect, m, n, ncc, kl, ku, ab,
                                   ldab, d, e, q, ldq, pt, ldpt, c, ldc, work,
                                   nullptr, iwork);
}

HWYBLAS_API lapack_int
LAPACKE_sgbbrd(int matrix_layout, char vect, lapack_int m, lapack_int n,
               lapack_int ncc, lapack_int kl, lapack_int ku, float* ab,
               lapack_int ldab, float* d, float* e, float* q, lapack_int ldq,
               float* pt, lapack_int ldpt, float* c, lapack_int ldc) {
  return lapacke::Gbbrd<float>(matrix_layout, vect, m, n, ncc, kl, ku, ab, ldab,
                               d, e, q, ldq, pt, ldpt, c, ldc);
}

HWYBLAS_API lapack_int LAPACKE_sgbrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const float* ab, lapack_int ldab, const float* afb,
    lapack_int ldafb, const lapack_int* ipiv, const float* b, lapack_int ldb,
    float* x, lapack_int ldx, float* ferr, float* berr, float* work,
    lapack_int* iwork) {
  return lapacke::GbrfsWork<float>(matrix_layout, trans, n, kl, ku, nrhs, ab,
                                   ldab, afb, ldafb, ipiv, b, ldb, x, ldx, ferr,
                                   berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sgbrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const float* ab, lapack_int ldab, const float* afb,
    lapack_int ldafb, const lapack_int* ipiv, const float* b, lapack_int ldb,
    float* x, lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Gbrfs<float>(matrix_layout, trans, n, kl, ku, nrhs, ab, ldab,
                               afb, ldafb, ipiv, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_sgbsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, float* ab, lapack_int ldab, float* afb,
    lapack_int ldafb, lapack_int* ipiv, char* equed, float* r, float* c,
    float* b, lapack_int ldb, float* x, lapack_int ldx, float* rcond,
    float* ferr, float* berr, float* work, lapack_int* iwork) {
  return lapacke::GbsvxWork<float>(
      matrix_layout, fact, trans, n, kl, ku, nrhs, ab, ldab, afb, ldafb, ipiv,
      equed, r, c, b, ldb, x, ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sgbsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, float* ab, lapack_int ldab, float* afb,
    lapack_int ldafb, lapack_int* ipiv, char* equed, float* r, float* c,
    float* b, lapack_int ldb, float* x, lapack_int ldx, float* rcond,
    float* ferr, float* berr, float* rpivot) {
  return lapacke::Gbsvx<float>(matrix_layout, fact, trans, n, kl, ku, nrhs, ab,
                               ldab, afb, ldafb, ipiv, equed, r, c, b, ldb, x,
                               ldx, rcond, ferr, berr, rpivot);
}

HWYBLAS_API lapack_int LAPACKE_sgtcon_work(char norm, lapack_int n,
                                           const float* dl, const float* d,
                                           const float* du, const float* du2,
                                           const lapack_int* ipiv, float anorm,
                                           float* rcond, float* work,
                                           lapack_int* iwork) {
  return lapacke::GtconWork<float>(norm, n, dl, d, du, du2, ipiv, anorm, rcond,
                                   work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sgtcon(char norm, lapack_int n, const float* dl,
                                      const float* d, const float* du,
                                      const float* du2, const lapack_int* ipiv,
                                      float anorm, float* rcond) {
  return lapacke::Gtcon<float>(norm, n, dl, d, du, du2, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_sgtrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const float* dl, const float* d, const float* du, const float* dlf,
    const float* df, const float* duf, const float* du2, const lapack_int* ipiv,
    const float* b, lapack_int ldb, float* x, lapack_int ldx, float* ferr,
    float* berr, float* work, lapack_int* iwork) {
  return lapacke::GtrfsWork<float>(matrix_layout, trans, n, nrhs, dl, d, du,
                                   dlf, df, duf, du2, ipiv, b, ldb, x, ldx,
                                   ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sgtrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const float* dl, const float* d, const float* du, const float* dlf,
    const float* df, const float* duf, const float* du2, const lapack_int* ipiv,
    const float* b, lapack_int ldb, float* x, lapack_int ldx, float* ferr,
    float* berr) {
  return lapacke::Gtrfs<float>(matrix_layout, trans, n, nrhs, dl, d, du, dlf,
                               df, duf, du2, ipiv, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_sgtsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const float* dl, const float* d, const float* du, float* dlf, float* df,
    float* duf, float* du2, lapack_int* ipiv, const float* b, lapack_int ldb,
    float* x, lapack_int ldx, float* rcond, float* ferr, float* berr,
    float* work, lapack_int* iwork) {
  return lapacke::GtsvxWork<float>(matrix_layout, fact, trans, n, nrhs, dl, d,
                                   du, dlf, df, duf, du2, ipiv, b, ldb, x, ldx,
                                   rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sgtsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const float* dl, const float* d, const float* du, float* dlf, float* df,
    float* duf, float* du2, lapack_int* ipiv, const float* b, lapack_int ldb,
    float* x, lapack_int ldx, float* rcond, float* ferr, float* berr) {
  return lapacke::Gtsvx<float>(matrix_layout, fact, trans, n, nrhs, dl, d, du,
                               dlf, df, duf, du2, ipiv, b, ldb, x, ldx, rcond,
                               ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_sptcon_work(lapack_int n, const float* d,
                                           const float* e, float anorm,
                                           float* rcond, float* work) {
  return lapacke::PtconWork<float>(n, d, e, anorm, rcond, work, nullptr,
                                   nullptr);
}

HWYBLAS_API lapack_int LAPACKE_sptcon(lapack_int n, const float* d,
                                      const float* e, float anorm,
                                      float* rcond) {
  return lapacke::Ptcon<float>(n, d, e, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_sptrfs_work(int matrix_layout, lapack_int n,
                                           lapack_int nrhs, const float* d,
                                           const float* e, const float* df,
                                           const float* ef, const float* b,
                                           lapack_int ldb, float* x,
                                           lapack_int ldx, float* ferr,
                                           float* berr, float* work) {
  return lapacke::PtrfsWork<float>(matrix_layout, 'L', n, nrhs, d, e, df, ef, b,
                                   ldb, x, ldx, ferr, berr, work, nullptr,
                                   nullptr);
}

HWYBLAS_API lapack_int LAPACKE_sptrfs(int matrix_layout, lapack_int n,
                                      lapack_int nrhs, const float* d,
                                      const float* e, const float* df,
                                      const float* ef, const float* b,
                                      lapack_int ldb, float* x, lapack_int ldx,
                                      float* ferr, float* berr) {
  return lapacke::Ptrfs<float>(matrix_layout, 'L', n, nrhs, d, e, df, ef, b,
                               ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int
LAPACKE_sptsvx_work(int matrix_layout, char fact, lapack_int n, lapack_int nrhs,
                    const float* d, const float* e, float* df, float* ef,
                    const float* b, lapack_int ldb, float* x, lapack_int ldx,
                    float* rcond, float* ferr, float* berr, float* work) {
  return lapacke::PtsvxWork<float>(matrix_layout, fact, n, nrhs, d, e, df, ef,
                                   b, ldb, x, ldx, rcond, ferr, berr, work,
                                   nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_sptsvx(int matrix_layout, char fact,
                                      lapack_int n, lapack_int nrhs,
                                      const float* d, const float* e, float* df,
                                      float* ef, const float* b, lapack_int ldb,
                                      float* x, lapack_int ldx, float* rcond,
                                      float* ferr, float* berr) {
  return lapacke::Ptsvx<float>(matrix_layout, fact, n, nrhs, d, e, df, ef, b,
                               ldb, x, ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_spbcon_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int kd,
                                           const float* ab, lapack_int ldab,
                                           float anorm, float* rcond,
                                           float* work, lapack_int* iwork) {
  return lapacke::PbconWork<float>(matrix_layout, uplo, n, kd, ab, ldab, anorm,
                                   rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_spbcon(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const float* ab, lapack_int ldab,
                                      float anorm, float* rcond) {
  return lapacke::Pbcon<float>(matrix_layout, uplo, n, kd, ab, ldab, anorm,
                               rcond);
}

HWYBLAS_API lapack_int LAPACKE_spbrfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd, lapack_int nrhs,
    const float* ab, lapack_int ldab, const float* afb, lapack_int ldafb,
    const float* b, lapack_int ldb, float* x, lapack_int ldx, float* ferr,
    float* berr, float* work, lapack_int* iwork) {
  return lapacke::PbrfsWork<float>(matrix_layout, uplo, n, kd, nrhs, ab, ldab,
                                   afb, ldafb, b, ldb, x, ldx, ferr, berr, work,
                                   nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_spbrfs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      lapack_int nrhs, const float* ab,
                                      lapack_int ldab, const float* afb,
                                      lapack_int ldafb, const float* b,
                                      lapack_int ldb, float* x, lapack_int ldx,
                                      float* ferr, float* berr) {
  return lapacke::Pbrfs<float>(matrix_layout, uplo, n, kd, nrhs, ab, ldab, afb,
                               ldafb, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_spbsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, float* ab, lapack_int ldab, float* afb, lapack_int ldafb,
    char* equed, float* s, float* b, lapack_int ldb, float* x, lapack_int ldx,
    float* rcond, float* ferr, float* berr, float* work, lapack_int* iwork) {
  return lapacke::PbsvxWork<float>(matrix_layout, fact, uplo, n, kd, nrhs, ab,
                                   ldab, afb, ldafb, equed, s, b, ldb, x, ldx,
                                   rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_spbsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, float* ab, lapack_int ldab, float* afb, lapack_int ldafb,
    char* equed, float* s, float* b, lapack_int ldb, float* x, lapack_int ldx,
    float* rcond, float* ferr, float* berr) {
  return lapacke::Pbsvx<float>(matrix_layout, fact, uplo, n, kd, nrhs, ab, ldab,
                               afb, ldafb, equed, s, b, ldb, x, ldx, rcond,
                               ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_stbcon_work(int matrix_layout, char norm,
                                           char uplo, char diag, lapack_int n,
                                           lapack_int kd, const float* ab,
                                           lapack_int ldab, float* rcond,
                                           float* work, lapack_int* iwork) {
  return lapacke::TbconWork<float>(matrix_layout, norm, uplo, diag, n, kd, ab,
                                   ldab, rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_stbcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n, lapack_int kd,
                                      const float* ab, lapack_int ldab,
                                      float* rcond) {
  return lapacke::Tbcon<float>(matrix_layout, norm, uplo, diag, n, kd, ab, ldab,
                               rcond);
}

HWYBLAS_API lapack_int LAPACKE_stbrfs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const float* ab, lapack_int ldab,
    const float* b, lapack_int ldb, const float* x, lapack_int ldx, float* ferr,
    float* berr, float* work, lapack_int* iwork) {
  return lapacke::TbrfsWork<float>(matrix_layout, uplo, trans, diag, n, kd,
                                   nrhs, ab, ldab, b, ldb, x, ldx, ferr, berr,
                                   work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_stbrfs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int kd,
                                      lapack_int nrhs, const float* ab,
                                      lapack_int ldab, const float* b,
                                      lapack_int ldb, const float* x,
                                      lapack_int ldx, float* ferr,
                                      float* berr) {
  return lapacke::Tbrfs<float>(matrix_layout, uplo, trans, diag, n, kd, nrhs,
                               ab, ldab, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API float LAPACKE_slangb_work(int matrix_layout, char norm,
                                      lapack_int n, lapack_int kl,
                                      lapack_int ku, const float* ab,
                                      lapack_int ldab, float* work) {
  return lapacke::LangbWork<float>(matrix_layout, norm, n, kl, ku, ab, ldab,
                                   work);
}

HWYBLAS_API float LAPACKE_slangb(int matrix_layout, char norm, lapack_int n,
                                 lapack_int kl, lapack_int ku, const float* ab,
                                 lapack_int ldab) {
  return lapacke::Langb<float>(matrix_layout, norm, n, kl, ku, ab, ldab);
}

HWYBLAS_API lapack_int LAPACKE_dgbequ_work(int matrix_layout, lapack_int m,
                                           lapack_int n, lapack_int kl,
                                           lapack_int ku, const double* ab,
                                           lapack_int ldab, double* r,
                                           double* c, double* rowcnd,
                                           double* colcnd, double* amax) {
  return lapacke::GbequWork<double>(matrix_layout, m, n, kl, ku, ab, ldab, r, c,
                                    rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_dgbequ(int matrix_layout, lapack_int m,
                                      lapack_int n, lapack_int kl,
                                      lapack_int ku, const double* ab,
                                      lapack_int ldab, double* r, double* c,
                                      double* rowcnd, double* colcnd,
                                      double* amax) {
  return lapacke::Gbequ<double>(matrix_layout, m, n, kl, ku, ab, ldab, r, c,
                                rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_dpbequ_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int kd,
                                           const double* ab, lapack_int ldab,
                                           double* s, double* scond,
                                           double* amax) {
  return lapacke::PbequWork<double>(matrix_layout, uplo, n, kd, ab, ldab, s,
                                    scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_dpbequ(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const double* ab, lapack_int ldab,
                                      double* s, double* scond, double* amax) {
  return lapacke::Pbequ<double>(matrix_layout, uplo, n, kd, ab, ldab, s, scond,
                                amax);
}

HWYBLAS_API lapack_int LAPACKE_dtbtrs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int kd, lapack_int nrhs,
                                           const double* ab, lapack_int ldab,
                                           double* b, lapack_int ldb) {
  return lapacke::TbtrsWork<double>(matrix_layout, uplo, trans, diag, n, kd,
                                    nrhs, ab, ldab, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dtbtrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int kd,
                                      lapack_int nrhs, const double* ab,
                                      lapack_int ldab, double* b,
                                      lapack_int ldb) {
  return lapacke::Tbtrs<double>(matrix_layout, uplo, trans, diag, n, kd, nrhs,
                                ab, ldab, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dgbbrd_work(
    int matrix_layout, char vect, lapack_int m, lapack_int n, lapack_int ncc,
    lapack_int kl, lapack_int ku, double* ab, lapack_int ldab, double* d,
    double* e, double* q, lapack_int ldq, double* pt, lapack_int ldpt,
    double* c, lapack_int ldc, double* work, lapack_int* iwork) {
  return lapacke::GbbrdWork<double>(matrix_layout, vect, m, n, ncc, kl, ku, ab,
                                    ldab, d, e, q, ldq, pt, ldpt, c, ldc, work,
                                    nullptr, iwork);
}

HWYBLAS_API lapack_int
LAPACKE_dgbbrd(int matrix_layout, char vect, lapack_int m, lapack_int n,
               lapack_int ncc, lapack_int kl, lapack_int ku, double* ab,
               lapack_int ldab, double* d, double* e, double* q, lapack_int ldq,
               double* pt, lapack_int ldpt, double* c, lapack_int ldc) {
  return lapacke::Gbbrd<double>(matrix_layout, vect, m, n, ncc, kl, ku, ab,
                                ldab, d, e, q, ldq, pt, ldpt, c, ldc);
}

HWYBLAS_API lapack_int LAPACKE_dgbrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const double* ab, lapack_int ldab, const double* afb,
    lapack_int ldafb, const lapack_int* ipiv, const double* b, lapack_int ldb,
    double* x, lapack_int ldx, double* ferr, double* berr, double* work,
    lapack_int* iwork) {
  return lapacke::GbrfsWork<double>(matrix_layout, trans, n, kl, ku, nrhs, ab,
                                    ldab, afb, ldafb, ipiv, b, ldb, x, ldx,
                                    ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dgbrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const double* ab, lapack_int ldab, const double* afb,
    lapack_int ldafb, const lapack_int* ipiv, const double* b, lapack_int ldb,
    double* x, lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Gbrfs<double>(matrix_layout, trans, n, kl, ku, nrhs, ab, ldab,
                                afb, ldafb, ipiv, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dgbsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, double* ab, lapack_int ldab, double* afb,
    lapack_int ldafb, lapack_int* ipiv, char* equed, double* r, double* c,
    double* b, lapack_int ldb, double* x, lapack_int ldx, double* rcond,
    double* ferr, double* berr, double* work, lapack_int* iwork) {
  return lapacke::GbsvxWork<double>(
      matrix_layout, fact, trans, n, kl, ku, nrhs, ab, ldab, afb, ldafb, ipiv,
      equed, r, c, b, ldb, x, ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dgbsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, double* ab, lapack_int ldab, double* afb,
    lapack_int ldafb, lapack_int* ipiv, char* equed, double* r, double* c,
    double* b, lapack_int ldb, double* x, lapack_int ldx, double* rcond,
    double* ferr, double* berr, double* rpivot) {
  return lapacke::Gbsvx<double>(matrix_layout, fact, trans, n, kl, ku, nrhs, ab,
                                ldab, afb, ldafb, ipiv, equed, r, c, b, ldb, x,
                                ldx, rcond, ferr, berr, rpivot);
}

HWYBLAS_API lapack_int LAPACKE_dgtcon_work(char norm, lapack_int n,
                                           const double* dl, const double* d,
                                           const double* du, const double* du2,
                                           const lapack_int* ipiv, double anorm,
                                           double* rcond, double* work,
                                           lapack_int* iwork) {
  return lapacke::GtconWork<double>(norm, n, dl, d, du, du2, ipiv, anorm, rcond,
                                    work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dgtcon(char norm, lapack_int n, const double* dl,
                                      const double* d, const double* du,
                                      const double* du2, const lapack_int* ipiv,
                                      double anorm, double* rcond) {
  return lapacke::Gtcon<double>(norm, n, dl, d, du, du2, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dgtrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const double* dl, const double* d, const double* du, const double* dlf,
    const double* df, const double* duf, const double* du2,
    const lapack_int* ipiv, const double* b, lapack_int ldb, double* x,
    lapack_int ldx, double* ferr, double* berr, double* work,
    lapack_int* iwork) {
  return lapacke::GtrfsWork<double>(matrix_layout, trans, n, nrhs, dl, d, du,
                                    dlf, df, duf, du2, ipiv, b, ldb, x, ldx,
                                    ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dgtrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const double* dl, const double* d, const double* du, const double* dlf,
    const double* df, const double* duf, const double* du2,
    const lapack_int* ipiv, const double* b, lapack_int ldb, double* x,
    lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Gtrfs<double>(matrix_layout, trans, n, nrhs, dl, d, du, dlf,
                                df, duf, du2, ipiv, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dgtsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const double* dl, const double* d, const double* du, double* dlf,
    double* df, double* duf, double* du2, lapack_int* ipiv, const double* b,
    lapack_int ldb, double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, double* work, lapack_int* iwork) {
  return lapacke::GtsvxWork<double>(matrix_layout, fact, trans, n, nrhs, dl, d,
                                    du, dlf, df, duf, du2, ipiv, b, ldb, x, ldx,
                                    rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dgtsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const double* dl, const double* d, const double* du, double* dlf,
    double* df, double* duf, double* du2, lapack_int* ipiv, const double* b,
    lapack_int ldb, double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr) {
  return lapacke::Gtsvx<double>(matrix_layout, fact, trans, n, nrhs, dl, d, du,
                                dlf, df, duf, du2, ipiv, b, ldb, x, ldx, rcond,
                                ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dptcon_work(lapack_int n, const double* d,
                                           const double* e, double anorm,
                                           double* rcond, double* work) {
  return lapacke::PtconWork<double>(n, d, e, anorm, rcond, work, nullptr,
                                    nullptr);
}

HWYBLAS_API lapack_int LAPACKE_dptcon(lapack_int n, const double* d,
                                      const double* e, double anorm,
                                      double* rcond) {
  return lapacke::Ptcon<double>(n, d, e, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dptrfs_work(int matrix_layout, lapack_int n,
                                           lapack_int nrhs, const double* d,
                                           const double* e, const double* df,
                                           const double* ef, const double* b,
                                           lapack_int ldb, double* x,
                                           lapack_int ldx, double* ferr,
                                           double* berr, double* work) {
  return lapacke::PtrfsWork<double>(matrix_layout, 'L', n, nrhs, d, e, df, ef,
                                    b, ldb, x, ldx, ferr, berr, work, nullptr,
                                    nullptr);
}

HWYBLAS_API lapack_int LAPACKE_dptrfs(int matrix_layout, lapack_int n,
                                      lapack_int nrhs, const double* d,
                                      const double* e, const double* df,
                                      const double* ef, const double* b,
                                      lapack_int ldb, double* x, lapack_int ldx,
                                      double* ferr, double* berr) {
  return lapacke::Ptrfs<double>(matrix_layout, 'L', n, nrhs, d, e, df, ef, b,
                                ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int
LAPACKE_dptsvx_work(int matrix_layout, char fact, lapack_int n, lapack_int nrhs,
                    const double* d, const double* e, double* df, double* ef,
                    const double* b, lapack_int ldb, double* x, lapack_int ldx,
                    double* rcond, double* ferr, double* berr, double* work) {
  return lapacke::PtsvxWork<double>(matrix_layout, fact, n, nrhs, d, e, df, ef,
                                    b, ldb, x, ldx, rcond, ferr, berr, work,
                                    nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_dptsvx(int matrix_layout, char fact,
                                      lapack_int n, lapack_int nrhs,
                                      const double* d, const double* e,
                                      double* df, double* ef, const double* b,
                                      lapack_int ldb, double* x, lapack_int ldx,
                                      double* rcond, double* ferr,
                                      double* berr) {
  return lapacke::Ptsvx<double>(matrix_layout, fact, n, nrhs, d, e, df, ef, b,
                                ldb, x, ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dpbcon_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int kd,
                                           const double* ab, lapack_int ldab,
                                           double anorm, double* rcond,
                                           double* work, lapack_int* iwork) {
  return lapacke::PbconWork<double>(matrix_layout, uplo, n, kd, ab, ldab, anorm,
                                    rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dpbcon(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const double* ab, lapack_int ldab,
                                      double anorm, double* rcond) {
  return lapacke::Pbcon<double>(matrix_layout, uplo, n, kd, ab, ldab, anorm,
                                rcond);
}

HWYBLAS_API lapack_int LAPACKE_dpbrfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd, lapack_int nrhs,
    const double* ab, lapack_int ldab, const double* afb, lapack_int ldafb,
    const double* b, lapack_int ldb, double* x, lapack_int ldx, double* ferr,
    double* berr, double* work, lapack_int* iwork) {
  return lapacke::PbrfsWork<double>(matrix_layout, uplo, n, kd, nrhs, ab, ldab,
                                    afb, ldafb, b, ldb, x, ldx, ferr, berr,
                                    work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dpbrfs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      lapack_int nrhs, const double* ab,
                                      lapack_int ldab, const double* afb,
                                      lapack_int ldafb, const double* b,
                                      lapack_int ldb, double* x, lapack_int ldx,
                                      double* ferr, double* berr) {
  return lapacke::Pbrfs<double>(matrix_layout, uplo, n, kd, nrhs, ab, ldab, afb,
                                ldafb, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dpbsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, double* ab, lapack_int ldab, double* afb, lapack_int ldafb,
    char* equed, double* s, double* b, lapack_int ldb, double* x,
    lapack_int ldx, double* rcond, double* ferr, double* berr, double* work,
    lapack_int* iwork) {
  return lapacke::PbsvxWork<double>(matrix_layout, fact, uplo, n, kd, nrhs, ab,
                                    ldab, afb, ldafb, equed, s, b, ldb, x, ldx,
                                    rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dpbsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, double* ab, lapack_int ldab, double* afb, lapack_int ldafb,
    char* equed, double* s, double* b, lapack_int ldb, double* x,
    lapack_int ldx, double* rcond, double* ferr, double* berr) {
  return lapacke::Pbsvx<double>(matrix_layout, fact, uplo, n, kd, nrhs, ab,
                                ldab, afb, ldafb, equed, s, b, ldb, x, ldx,
                                rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dtbcon_work(int matrix_layout, char norm,
                                           char uplo, char diag, lapack_int n,
                                           lapack_int kd, const double* ab,
                                           lapack_int ldab, double* rcond,
                                           double* work, lapack_int* iwork) {
  return lapacke::TbconWork<double>(matrix_layout, norm, uplo, diag, n, kd, ab,
                                    ldab, rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dtbcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n, lapack_int kd,
                                      const double* ab, lapack_int ldab,
                                      double* rcond) {
  return lapacke::Tbcon<double>(matrix_layout, norm, uplo, diag, n, kd, ab,
                                ldab, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dtbrfs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const double* ab, lapack_int ldab,
    const double* b, lapack_int ldb, const double* x, lapack_int ldx,
    double* ferr, double* berr, double* work, lapack_int* iwork) {
  return lapacke::TbrfsWork<double>(matrix_layout, uplo, trans, diag, n, kd,
                                    nrhs, ab, ldab, b, ldb, x, ldx, ferr, berr,
                                    work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dtbrfs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int kd,
                                      lapack_int nrhs, const double* ab,
                                      lapack_int ldab, const double* b,
                                      lapack_int ldb, const double* x,
                                      lapack_int ldx, double* ferr,
                                      double* berr) {
  return lapacke::Tbrfs<double>(matrix_layout, uplo, trans, diag, n, kd, nrhs,
                                ab, ldab, b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API double LAPACKE_dlangb_work(int matrix_layout, char norm,
                                       lapack_int n, lapack_int kl,
                                       lapack_int ku, const double* ab,
                                       lapack_int ldab, double* work) {
  return lapacke::LangbWork<double>(matrix_layout, norm, n, kl, ku, ab, ldab,
                                    work);
}

HWYBLAS_API double LAPACKE_dlangb(int matrix_layout, char norm, lapack_int n,
                                  lapack_int kl, lapack_int ku,
                                  const double* ab, lapack_int ldab) {
  return lapacke::Langb<double>(matrix_layout, norm, n, kl, ku, ab, ldab);
}

HWYBLAS_API lapack_int LAPACKE_cgbequ_work(
    int matrix_layout, lapack_int m, lapack_int n, lapack_int kl, lapack_int ku,
    const lapack_complex_float* ab, lapack_int ldab, float* r, float* c,
    float* rowcnd, float* colcnd, float* amax) {
  return lapacke::GbequWork<hwyblas::c32>(
      matrix_layout, m, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int
LAPACKE_cgbequ(int matrix_layout, lapack_int m, lapack_int n, lapack_int kl,
               lapack_int ku, const lapack_complex_float* ab, lapack_int ldab,
               float* r, float* c, float* rowcnd, float* colcnd, float* amax) {
  return lapacke::Gbequ<hwyblas::c32>(
      matrix_layout, m, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_cpbequ_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int kd,
                                           const lapack_complex_float* ab,
                                           lapack_int ldab, float* s,
                                           float* scond, float* amax) {
  return lapacke::PbequWork<hwyblas::c32>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_cpbequ(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const lapack_complex_float* ab,
                                      lapack_int ldab, float* s, float* scond,
                                      float* amax) {
  return lapacke::Pbequ<hwyblas::c32>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_ctbtrs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const lapack_complex_float* ab,
    lapack_int ldab, lapack_complex_float* b, lapack_int ldb) {
  return lapacke::TbtrsWork<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_ctbtrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int kd,
                                      lapack_int nrhs,
                                      const lapack_complex_float* ab,
                                      lapack_int ldab, lapack_complex_float* b,
                                      lapack_int ldb) {
  return lapacke::Tbtrs<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cgbbrd_work(
    int matrix_layout, char vect, lapack_int m, lapack_int n, lapack_int ncc,
    lapack_int kl, lapack_int ku, lapack_complex_float* ab, lapack_int ldab,
    float* d, float* e, lapack_complex_float* q, lapack_int ldq,
    lapack_complex_float* pt, lapack_int ldpt, lapack_complex_float* c,
    lapack_int ldc, lapack_complex_float* work, float* rwork) {
  return lapacke::GbbrdWork<hwyblas::c32>(
      matrix_layout, vect, m, n, ncc, kl, ku,
      hwyblas::lapack::As<hwyblas::c32>(ab), ldab, d, e,
      hwyblas::lapack::As<hwyblas::c32>(q), ldq,
      hwyblas::lapack::As<hwyblas::c32>(pt), ldpt,
      hwyblas::lapack::As<hwyblas::c32>(c), ldc,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cgbbrd(int matrix_layout, char vect,
                                      lapack_int m, lapack_int n,
                                      lapack_int ncc, lapack_int kl,
                                      lapack_int ku, lapack_complex_float* ab,
                                      lapack_int ldab, float* d, float* e,
                                      lapack_complex_float* q, lapack_int ldq,
                                      lapack_complex_float* pt, lapack_int ldpt,
                                      lapack_complex_float* c, lapack_int ldc) {
  return lapacke::Gbbrd<hwyblas::c32>(
      matrix_layout, vect, m, n, ncc, kl, ku,
      hwyblas::lapack::As<hwyblas::c32>(ab), ldab, d, e,
      hwyblas::lapack::As<hwyblas::c32>(q), ldq,
      hwyblas::lapack::As<hwyblas::c32>(pt), ldpt,
      hwyblas::lapack::As<hwyblas::c32>(c), ldc);
}

HWYBLAS_API lapack_int LAPACKE_cgbrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const lapack_complex_float* ab, lapack_int ldab,
    const lapack_complex_float* afb, lapack_int ldafb, const lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr, lapack_complex_float* work,
    float* rwork) {
  return lapacke::GbrfsWork<hwyblas::c32>(
      matrix_layout, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afb)),
      ldafb, ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cgbrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const lapack_complex_float* ab, lapack_int ldab,
    const lapack_complex_float* afb, lapack_int ldafb, const lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Gbrfs<hwyblas::c32>(
      matrix_layout, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afb)),
      ldafb, ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cgbsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, lapack_complex_float* ab, lapack_int ldab,
    lapack_complex_float* afb, lapack_int ldafb, lapack_int* ipiv, char* equed,
    float* r, float* c, lapack_complex_float* b, lapack_int ldb,
    lapack_complex_float* x, lapack_int ldx, float* rcond, float* ferr,
    float* berr, lapack_complex_float* work, float* rwork) {
  return lapacke::GbsvxWork<hwyblas::c32>(
      matrix_layout, fact, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c32>(afb), ldafb, ipiv, equed, r, c,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb,
      hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cgbsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, lapack_complex_float* ab, lapack_int ldab,
    lapack_complex_float* afb, lapack_int ldafb, lapack_int* ipiv, char* equed,
    float* r, float* c, lapack_complex_float* b, lapack_int ldb,
    lapack_complex_float* x, lapack_int ldx, float* rcond, float* ferr,
    float* berr, float* rpivot) {
  return lapacke::Gbsvx<hwyblas::c32>(
      matrix_layout, fact, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c32>(afb), ldafb, ipiv, equed, r, c,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb,
      hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr, rpivot);
}

HWYBLAS_API lapack_int LAPACKE_cgtcon_work(
    char norm, lapack_int n, const lapack_complex_float* dl,
    const lapack_complex_float* d, const lapack_complex_float* du,
    const lapack_complex_float* du2, const lapack_int* ipiv, float anorm,
    float* rcond, lapack_complex_float* work) {
  return lapacke::GtconWork<hwyblas::c32>(
      norm, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dl)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(d)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du2)),
      ipiv, anorm, rcond, hwyblas::lapack::As<hwyblas::c32>(work), nullptr,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cgtcon(char norm, lapack_int n,
                                      const lapack_complex_float* dl,
                                      const lapack_complex_float* d,
                                      const lapack_complex_float* du,
                                      const lapack_complex_float* du2,
                                      const lapack_int* ipiv, float anorm,
                                      float* rcond) {
  return lapacke::Gtcon<hwyblas::c32>(
      norm, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dl)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(d)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du2)),
      ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_cgtrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* dl, const lapack_complex_float* d,
    const lapack_complex_float* du, const lapack_complex_float* dlf,
    const lapack_complex_float* df, const lapack_complex_float* duf,
    const lapack_complex_float* du2, const lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr, lapack_complex_float* work,
    float* rwork) {
  return lapacke::GtrfsWork<hwyblas::c32>(
      matrix_layout, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dl)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(d)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dlf)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(df)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(duf)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du2)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cgtrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* dl, const lapack_complex_float* d,
    const lapack_complex_float* du, const lapack_complex_float* dlf,
    const lapack_complex_float* df, const lapack_complex_float* duf,
    const lapack_complex_float* du2, const lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Gtrfs<hwyblas::c32>(
      matrix_layout, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dl)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(d)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dlf)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(df)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(duf)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du2)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cgtsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* dl, const lapack_complex_float* d,
    const lapack_complex_float* du, lapack_complex_float* dlf,
    lapack_complex_float* df, lapack_complex_float* duf,
    lapack_complex_float* du2, lapack_int* ipiv, const lapack_complex_float* b,
    lapack_int ldb, lapack_complex_float* x, lapack_int ldx, float* rcond,
    float* ferr, float* berr, lapack_complex_float* work, float* rwork) {
  return lapacke::GtsvxWork<hwyblas::c32>(
      matrix_layout, fact, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dl)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(d)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du)),
      hwyblas::lapack::As<hwyblas::c32>(dlf),
      hwyblas::lapack::As<hwyblas::c32>(df),
      hwyblas::lapack::As<hwyblas::c32>(duf),
      hwyblas::lapack::As<hwyblas::c32>(du2), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cgtsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* dl, const lapack_complex_float* d,
    const lapack_complex_float* du, lapack_complex_float* dlf,
    lapack_complex_float* df, lapack_complex_float* duf,
    lapack_complex_float* du2, lapack_int* ipiv, const lapack_complex_float* b,
    lapack_int ldb, lapack_complex_float* x, lapack_int ldx, float* rcond,
    float* ferr, float* berr) {
  return lapacke::Gtsvx<hwyblas::c32>(
      matrix_layout, fact, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(dl)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(d)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(du)),
      hwyblas::lapack::As<hwyblas::c32>(dlf),
      hwyblas::lapack::As<hwyblas::c32>(df),
      hwyblas::lapack::As<hwyblas::c32>(duf),
      hwyblas::lapack::As<hwyblas::c32>(du2), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cptcon_work(lapack_int n, const float* d,
                                           const lapack_complex_float* e,
                                           float anorm, float* rcond,
                                           float* work) {
  return lapacke::PtconWork<hwyblas::c32>(
      n, d,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(e)),
      anorm, rcond, nullptr, work, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cptcon(lapack_int n, const float* d,
                                      const lapack_complex_float* e,
                                      float anorm, float* rcond) {
  return lapacke::Ptcon<hwyblas::c32>(
      n, d,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(e)),
      anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_cptrfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs, const float* d,
    const lapack_complex_float* e, const float* df,
    const lapack_complex_float* ef, const lapack_complex_float* b,
    lapack_int ldb, lapack_complex_float* x, lapack_int ldx, float* ferr,
    float* berr, lapack_complex_float* work, float* rwork) {
  return lapacke::PtrfsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(e)),
      df,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ef)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int
LAPACKE_cptrfs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
               const float* d, const lapack_complex_float* e, const float* df,
               const lapack_complex_float* ef, const lapack_complex_float* b,
               lapack_int ldb, lapack_complex_float* x, lapack_int ldx,
               float* ferr, float* berr) {
  return lapacke::Ptrfs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(e)),
      df,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ef)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cptsvx_work(
    int matrix_layout, char fact, lapack_int n, lapack_int nrhs, const float* d,
    const lapack_complex_float* e, float* df, lapack_complex_float* ef,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::PtsvxWork<hwyblas::c32>(
      matrix_layout, fact, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(e)),
      df, hwyblas::lapack::As<hwyblas::c32>(ef),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cptsvx(
    int matrix_layout, char fact, lapack_int n, lapack_int nrhs, const float* d,
    const lapack_complex_float* e, float* df, lapack_complex_float* ef,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr) {
  return lapacke::Ptsvx<hwyblas::c32>(
      matrix_layout, fact, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(e)),
      df, hwyblas::lapack::As<hwyblas::c32>(ef),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cpbcon_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd,
    const lapack_complex_float* ab, lapack_int ldab, float anorm, float* rcond,
    lapack_complex_float* work, float* rwork) {
  return lapacke::PbconWork<hwyblas::c32>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, anorm, rcond, hwyblas::lapack::As<hwyblas::c32>(work), rwork,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cpbcon(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const lapack_complex_float* ab,
                                      lapack_int ldab, float anorm,
                                      float* rcond) {
  return lapacke::Pbcon<hwyblas::c32>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_cpbrfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd, lapack_int nrhs,
    const lapack_complex_float* ab, lapack_int ldab,
    const lapack_complex_float* afb, lapack_int ldafb,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr, lapack_complex_float* work,
    float* rwork) {
  return lapacke::PbrfsWork<hwyblas::c32>(
      matrix_layout, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afb)),
      ldafb,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cpbrfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd, lapack_int nrhs,
    const lapack_complex_float* ab, lapack_int ldab,
    const lapack_complex_float* afb, lapack_int ldafb,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Pbrfs<hwyblas::c32>(
      matrix_layout, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afb)),
      ldafb,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cpbsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, lapack_complex_float* ab, lapack_int ldab,
    lapack_complex_float* afb, lapack_int ldafb, char* equed, float* s,
    lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::PbsvxWork<hwyblas::c32>(
      matrix_layout, fact, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c32>(afb), ldafb, equed, s,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb,
      hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cpbsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, lapack_complex_float* ab, lapack_int ldab,
    lapack_complex_float* afb, lapack_int ldafb, char* equed, float* s,
    lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr) {
  return lapacke::Pbsvx<hwyblas::c32>(
      matrix_layout, fact, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c32>(afb), ldafb, equed, s,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb,
      hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_ctbcon_work(
    int matrix_layout, char norm, char uplo, char diag, lapack_int n,
    lapack_int kd, const lapack_complex_float* ab, lapack_int ldab,
    float* rcond, lapack_complex_float* work, float* rwork) {
  return lapacke::TbconWork<hwyblas::c32>(
      matrix_layout, norm, uplo, diag, n, kd,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, rcond, hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ctbcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n, lapack_int kd,
                                      const lapack_complex_float* ab,
                                      lapack_int ldab, float* rcond) {
  return lapacke::Tbcon<hwyblas::c32>(
      matrix_layout, norm, uplo, diag, n, kd,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, rcond);
}

HWYBLAS_API lapack_int LAPACKE_ctbrfs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const lapack_complex_float* ab,
    lapack_int ldab, const lapack_complex_float* b, lapack_int ldb,
    const lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::TbrfsWork<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(x)),
      ldx, ferr, berr, hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ctbrfs(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const lapack_complex_float* ab,
    lapack_int ldab, const lapack_complex_float* b, lapack_int ldb,
    const lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Tbrfs<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(x)),
      ldx, ferr, berr);
}

HWYBLAS_API float LAPACKE_clangb_work(int matrix_layout, char norm,
                                      lapack_int n, lapack_int kl,
                                      lapack_int ku,
                                      const lapack_complex_float* ab,
                                      lapack_int ldab, float* work) {
  return lapacke::LangbWork<hwyblas::c32>(
      matrix_layout, norm, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab, work);
}

HWYBLAS_API float LAPACKE_clangb(int matrix_layout, char norm, lapack_int n,
                                 lapack_int kl, lapack_int ku,
                                 const lapack_complex_float* ab,
                                 lapack_int ldab) {
  return lapacke::Langb<hwyblas::c32>(
      matrix_layout, norm, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ab)),
      ldab);
}

HWYBLAS_API lapack_int LAPACKE_zgbequ_work(
    int matrix_layout, lapack_int m, lapack_int n, lapack_int kl, lapack_int ku,
    const lapack_complex_double* ab, lapack_int ldab, double* r, double* c,
    double* rowcnd, double* colcnd, double* amax) {
  return lapacke::GbequWork<hwyblas::c64>(
      matrix_layout, m, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_zgbequ(
    int matrix_layout, lapack_int m, lapack_int n, lapack_int kl, lapack_int ku,
    const lapack_complex_double* ab, lapack_int ldab, double* r, double* c,
    double* rowcnd, double* colcnd, double* amax) {
  return lapacke::Gbequ<hwyblas::c64>(
      matrix_layout, m, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, r, c, rowcnd, colcnd, amax);
}

HWYBLAS_API lapack_int LAPACKE_zpbequ_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int kd,
                                           const lapack_complex_double* ab,
                                           lapack_int ldab, double* s,
                                           double* scond, double* amax) {
  return lapacke::PbequWork<hwyblas::c64>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_zpbequ(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const lapack_complex_double* ab,
                                      lapack_int ldab, double* s, double* scond,
                                      double* amax) {
  return lapacke::Pbequ<hwyblas::c64>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_ztbtrs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const lapack_complex_double* ab,
    lapack_int ldab, lapack_complex_double* b, lapack_int ldb) {
  return lapacke::TbtrsWork<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_ztbtrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int kd,
                                      lapack_int nrhs,
                                      const lapack_complex_double* ab,
                                      lapack_int ldab, lapack_complex_double* b,
                                      lapack_int ldb) {
  return lapacke::Tbtrs<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zgbbrd_work(
    int matrix_layout, char vect, lapack_int m, lapack_int n, lapack_int ncc,
    lapack_int kl, lapack_int ku, lapack_complex_double* ab, lapack_int ldab,
    double* d, double* e, lapack_complex_double* q, lapack_int ldq,
    lapack_complex_double* pt, lapack_int ldpt, lapack_complex_double* c,
    lapack_int ldc, lapack_complex_double* work, double* rwork) {
  return lapacke::GbbrdWork<hwyblas::c64>(
      matrix_layout, vect, m, n, ncc, kl, ku,
      hwyblas::lapack::As<hwyblas::c64>(ab), ldab, d, e,
      hwyblas::lapack::As<hwyblas::c64>(q), ldq,
      hwyblas::lapack::As<hwyblas::c64>(pt), ldpt,
      hwyblas::lapack::As<hwyblas::c64>(c), ldc,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zgbbrd(
    int matrix_layout, char vect, lapack_int m, lapack_int n, lapack_int ncc,
    lapack_int kl, lapack_int ku, lapack_complex_double* ab, lapack_int ldab,
    double* d, double* e, lapack_complex_double* q, lapack_int ldq,
    lapack_complex_double* pt, lapack_int ldpt, lapack_complex_double* c,
    lapack_int ldc) {
  return lapacke::Gbbrd<hwyblas::c64>(
      matrix_layout, vect, m, n, ncc, kl, ku,
      hwyblas::lapack::As<hwyblas::c64>(ab), ldab, d, e,
      hwyblas::lapack::As<hwyblas::c64>(q), ldq,
      hwyblas::lapack::As<hwyblas::c64>(pt), ldpt,
      hwyblas::lapack::As<hwyblas::c64>(c), ldc);
}

HWYBLAS_API lapack_int LAPACKE_zgbrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const lapack_complex_double* ab, lapack_int ldab,
    const lapack_complex_double* afb, lapack_int ldafb, const lapack_int* ipiv,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr, lapack_complex_double* work,
    double* rwork) {
  return lapacke::GbrfsWork<hwyblas::c64>(
      matrix_layout, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afb)),
      ldafb, ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zgbrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int kl, lapack_int ku,
    lapack_int nrhs, const lapack_complex_double* ab, lapack_int ldab,
    const lapack_complex_double* afb, lapack_int ldafb, const lapack_int* ipiv,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Gbrfs<hwyblas::c64>(
      matrix_layout, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afb)),
      ldafb, ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zgbsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, lapack_complex_double* ab, lapack_int ldab,
    lapack_complex_double* afb, lapack_int ldafb, lapack_int* ipiv, char* equed,
    double* r, double* c, lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, lapack_complex_double* work, double* rwork) {
  return lapacke::GbsvxWork<hwyblas::c64>(
      matrix_layout, fact, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c64>(afb), ldafb, ipiv, equed, r, c,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb,
      hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zgbsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int kl,
    lapack_int ku, lapack_int nrhs, lapack_complex_double* ab, lapack_int ldab,
    lapack_complex_double* afb, lapack_int ldafb, lapack_int* ipiv, char* equed,
    double* r, double* c, lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, double* rpivot) {
  return lapacke::Gbsvx<hwyblas::c64>(
      matrix_layout, fact, trans, n, kl, ku, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c64>(afb), ldafb, ipiv, equed, r, c,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb,
      hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr, rpivot);
}

HWYBLAS_API lapack_int LAPACKE_zgtcon_work(
    char norm, lapack_int n, const lapack_complex_double* dl,
    const lapack_complex_double* d, const lapack_complex_double* du,
    const lapack_complex_double* du2, const lapack_int* ipiv, double anorm,
    double* rcond, lapack_complex_double* work) {
  return lapacke::GtconWork<hwyblas::c64>(
      norm, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(dl)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(d)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(du)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(du2)),
      ipiv, anorm, rcond, hwyblas::lapack::As<hwyblas::c64>(work), nullptr,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zgtcon(char norm, lapack_int n,
                                      const lapack_complex_double* dl,
                                      const lapack_complex_double* d,
                                      const lapack_complex_double* du,
                                      const lapack_complex_double* du2,
                                      const lapack_int* ipiv, double anorm,
                                      double* rcond) {
  return lapacke::Gtcon<hwyblas::c64>(
      norm, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(dl)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(d)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(du)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(du2)),
      ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zgtrfs_work(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* dl, const lapack_complex_double* d,
    const lapack_complex_double* du, const lapack_complex_double* dlf,
    const lapack_complex_double* df, const lapack_complex_double* duf,
    const lapack_complex_double* du2, const lapack_int* ipiv,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr, lapack_complex_double* work,
    double* rwork) {
  return lapacke::GtrfsWork<hwyblas::c64>(
      matrix_layout, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(dl)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(d)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(du)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(dlf)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(df)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(duf)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(du2)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zgtrfs(
    int matrix_layout, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* dl, const lapack_complex_double* d,
    const lapack_complex_double* du, const lapack_complex_double* dlf,
    const lapack_complex_double* df, const lapack_complex_double* duf,
    const lapack_complex_double* du2, const lapack_int* ipiv,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Gtrfs<hwyblas::c64>(
      matrix_layout, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(dl)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(d)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(du)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(dlf)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(df)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(duf)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(du2)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zgtsvx_work(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* dl, const lapack_complex_double* d,
    const lapack_complex_double* du, lapack_complex_double* dlf,
    lapack_complex_double* df, lapack_complex_double* duf,
    lapack_complex_double* du2, lapack_int* ipiv,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* rcond, double* ferr, double* berr,
    lapack_complex_double* work, double* rwork) {
  return lapacke::GtsvxWork<hwyblas::c64>(
      matrix_layout, fact, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(dl)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(d)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(du)),
      hwyblas::lapack::As<hwyblas::c64>(dlf),
      hwyblas::lapack::As<hwyblas::c64>(df),
      hwyblas::lapack::As<hwyblas::c64>(duf),
      hwyblas::lapack::As<hwyblas::c64>(du2), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zgtsvx(
    int matrix_layout, char fact, char trans, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* dl, const lapack_complex_double* d,
    const lapack_complex_double* du, lapack_complex_double* dlf,
    lapack_complex_double* df, lapack_complex_double* duf,
    lapack_complex_double* du2, lapack_int* ipiv,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* rcond, double* ferr, double* berr) {
  return lapacke::Gtsvx<hwyblas::c64>(
      matrix_layout, fact, trans, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(dl)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(d)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(du)),
      hwyblas::lapack::As<hwyblas::c64>(dlf),
      hwyblas::lapack::As<hwyblas::c64>(df),
      hwyblas::lapack::As<hwyblas::c64>(duf),
      hwyblas::lapack::As<hwyblas::c64>(du2), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zptcon_work(lapack_int n, const double* d,
                                           const lapack_complex_double* e,
                                           double anorm, double* rcond,
                                           double* work) {
  return lapacke::PtconWork<hwyblas::c64>(
      n, d,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(e)),
      anorm, rcond, nullptr, work, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zptcon(lapack_int n, const double* d,
                                      const lapack_complex_double* e,
                                      double anorm, double* rcond) {
  return lapacke::Ptcon<hwyblas::c64>(
      n, d,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(e)),
      anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zptrfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const double* d, const lapack_complex_double* e, const double* df,
    const lapack_complex_double* ef, const lapack_complex_double* b,
    lapack_int ldb, lapack_complex_double* x, lapack_int ldx, double* ferr,
    double* berr, lapack_complex_double* work, double* rwork) {
  return lapacke::PtrfsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(e)),
      df,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ef)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zptrfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const double* d, const lapack_complex_double* e, const double* df,
    const lapack_complex_double* ef, const lapack_complex_double* b,
    lapack_int ldb, lapack_complex_double* x, lapack_int ldx, double* ferr,
    double* berr) {
  return lapacke::Ptrfs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(e)),
      df,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ef)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zptsvx_work(
    int matrix_layout, char fact, lapack_int n, lapack_int nrhs,
    const double* d, const lapack_complex_double* e, double* df,
    lapack_complex_double* ef, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, lapack_complex_double* work, double* rwork) {
  return lapacke::PtsvxWork<hwyblas::c64>(
      matrix_layout, fact, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(e)),
      df, hwyblas::lapack::As<hwyblas::c64>(ef),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int
LAPACKE_zptsvx(int matrix_layout, char fact, lapack_int n, lapack_int nrhs,
               const double* d, const lapack_complex_double* e, double* df,
               lapack_complex_double* ef, const lapack_complex_double* b,
               lapack_int ldb, lapack_complex_double* x, lapack_int ldx,
               double* rcond, double* ferr, double* berr) {
  return lapacke::Ptsvx<hwyblas::c64>(
      matrix_layout, fact, n, nrhs, d,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(e)),
      df, hwyblas::lapack::As<hwyblas::c64>(ef),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zpbcon_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd,
    const lapack_complex_double* ab, lapack_int ldab, double anorm,
    double* rcond, lapack_complex_double* work, double* rwork) {
  return lapacke::PbconWork<hwyblas::c64>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, anorm, rcond, hwyblas::lapack::As<hwyblas::c64>(work), rwork,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zpbcon(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int kd,
                                      const lapack_complex_double* ab,
                                      lapack_int ldab, double anorm,
                                      double* rcond) {
  return lapacke::Pbcon<hwyblas::c64>(
      matrix_layout, uplo, n, kd,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zpbrfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd, lapack_int nrhs,
    const lapack_complex_double* ab, lapack_int ldab,
    const lapack_complex_double* afb, lapack_int ldafb,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr, lapack_complex_double* work,
    double* rwork) {
  return lapacke::PbrfsWork<hwyblas::c64>(
      matrix_layout, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afb)),
      ldafb,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zpbrfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int kd, lapack_int nrhs,
    const lapack_complex_double* ab, lapack_int ldab,
    const lapack_complex_double* afb, lapack_int ldafb,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Pbrfs<hwyblas::c64>(
      matrix_layout, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afb)),
      ldafb,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zpbsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, lapack_complex_double* ab, lapack_int ldab,
    lapack_complex_double* afb, lapack_int ldafb, char* equed, double* s,
    lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* rcond, double* ferr, double* berr,
    lapack_complex_double* work, double* rwork) {
  return lapacke::PbsvxWork<hwyblas::c64>(
      matrix_layout, fact, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c64>(afb), ldafb, equed, s,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb,
      hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zpbsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int kd,
    lapack_int nrhs, lapack_complex_double* ab, lapack_int ldab,
    lapack_complex_double* afb, lapack_int ldafb, char* equed, double* s,
    lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* rcond, double* ferr, double* berr) {
  return lapacke::Pbsvx<hwyblas::c64>(
      matrix_layout, fact, uplo, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(ab), ldab,
      hwyblas::lapack::As<hwyblas::c64>(afb), ldafb, equed, s,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb,
      hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_ztbcon_work(
    int matrix_layout, char norm, char uplo, char diag, lapack_int n,
    lapack_int kd, const lapack_complex_double* ab, lapack_int ldab,
    double* rcond, lapack_complex_double* work, double* rwork) {
  return lapacke::TbconWork<hwyblas::c64>(
      matrix_layout, norm, uplo, diag, n, kd,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, rcond, hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ztbcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n, lapack_int kd,
                                      const lapack_complex_double* ab,
                                      lapack_int ldab, double* rcond) {
  return lapacke::Tbcon<hwyblas::c64>(
      matrix_layout, norm, uplo, diag, n, kd,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, rcond);
}

HWYBLAS_API lapack_int LAPACKE_ztbrfs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const lapack_complex_double* ab,
    lapack_int ldab, const lapack_complex_double* b, lapack_int ldb,
    const lapack_complex_double* x, lapack_int ldx, double* ferr, double* berr,
    lapack_complex_double* work, double* rwork) {
  return lapacke::TbrfsWork<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(x)),
      ldx, ferr, berr, hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ztbrfs(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int kd, lapack_int nrhs, const lapack_complex_double* ab,
    lapack_int ldab, const lapack_complex_double* b, lapack_int ldb,
    const lapack_complex_double* x, lapack_int ldx, double* ferr,
    double* berr) {
  return lapacke::Tbrfs<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, kd, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(x)),
      ldx, ferr, berr);
}

HWYBLAS_API double LAPACKE_zlangb_work(int matrix_layout, char norm,
                                       lapack_int n, lapack_int kl,
                                       lapack_int ku,
                                       const lapack_complex_double* ab,
                                       lapack_int ldab, double* work) {
  return lapacke::LangbWork<hwyblas::c64>(
      matrix_layout, norm, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab, work);
}

HWYBLAS_API double LAPACKE_zlangb(int matrix_layout, char norm, lapack_int n,
                                  lapack_int kl, lapack_int ku,
                                  const lapack_complex_double* ab,
                                  lapack_int ldab) {
  return lapacke::Langb<hwyblas::c64>(
      matrix_layout, norm, n, kl, ku,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ab)),
      ldab);
}

}  // extern "C"
