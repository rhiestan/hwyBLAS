// LAPACKE functions of the routines for matrices in packed storage (see
// lapacke_band_drivers.cc and lapacke_util.h). Row-major packed storage holds
// the triangle row by row.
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
lapack_int PptrfWork(int matrix_layout, char uplo, lapack_int n, T* ap) {
  return CallWork<T, 1>(
      matrix_layout, Name<T>("pptrf_work"), false, {{Packed(ap, uplo, n)}},
      [&](auto& p, auto& /*ld*/) { return lapack::Pptrf<T>(uplo, n, p[0]); });
}

template <typename T>
lapack_int Pptrf(int matrix_layout, char uplo, lapack_int n, T* ap) {
  const std::string name = Name<T>("pptrf");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return PptrfWork(matrix_layout, uplo, n, ap);
}

template <typename T>
lapack_int PptrsWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("pptrs_work"), false,
      {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)), {b, n, nrhs, ldb, -7}}},
      [&](auto& p, auto& ld) {
        return lapack::Pptrs<T>(uplo, n, nrhs, p[0], p[1], ld[1]);
      });
}

template <typename T>
lapack_int Pptrs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* ap, T* b, lapack_int ldb) {
  const std::string name = Name<T>("pptrs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -6;
  }
  return PptrsWork(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

template <typename T>
lapack_int PpsvWork(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    T* ap, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("ppsv_work"), false,
      {{Packed(ap, uplo, n), {b, n, nrhs, ldb, -7}}}, [&](auto& p, auto& ld) {
        return lapack::Ppsv<T>(uplo, n, nrhs, p[0], p[1], ld[1]);
      });
}

template <typename T>
lapack_int Ppsv(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                T* ap, T* b, lapack_int ldb) {
  const std::string name = Name<T>("ppsv");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -6;
  }
  return PpsvWork(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

template <typename T>
lapack_int PptriWork(int matrix_layout, char uplo, lapack_int n, T* ap) {
  return CallWork<T, 1>(
      matrix_layout, Name<T>("pptri_work"), false, {{Packed(ap, uplo, n)}},
      [&](auto& p, auto& /*ld*/) { return lapack::Pptri<T>(uplo, n, p[0]); });
}

template <typename T>
lapack_int Pptri(int matrix_layout, char uplo, lapack_int n, T* ap) {
  const std::string name = Name<T>("pptri");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return PptriWork(matrix_layout, uplo, n, ap);
}

template <typename T>
lapack_int PpconWork(int matrix_layout, char uplo, lapack_int n, const T* ap,
                     RealT<T> anorm, RealT<T>* rcond, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  return CallWork<T, 1>(matrix_layout, Name<T>("ppcon_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n))}},
                        [&](auto& p, auto& /*ld*/) {
                          return lapack::Ppcon<T>(uplo, n, p[0], anorm, rcond,
                                                  work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Ppcon(int matrix_layout, char uplo, lapack_int n, const T* ap,
                 RealT<T> anorm, RealT<T>* rcond) {
  const std::string name = Name<T>("ppcon");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (VectorNancheck(1, &anorm, 1)) return -5;
    if (PpNancheck(n, ap)) return -4;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return PpconWork(matrix_layout, uplo, n, ap, anorm,
                                        rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int PprfsWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, const T* afp, const T* b,
                     lapack_int ldb, T* x, lapack_int ldx, RealT<T>* ferr,
                     RealT<T>* berr, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  return CallWork<T, 4>(matrix_layout, Name<T>("pprfs_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)),
                          ReadOnly(Packed(const_cast<T*>(afp), uplo, n)),
                          Input(b, n, nrhs, ldb, -8),
                          {x, n, nrhs, ldx, -10}}},
                        [&](auto& p, auto& ld) {
                          return lapack::Pprfs<T>(
                              uplo, n, nrhs, p[0], p[1], p[2], ld[2], p[3],
                              ld[3], ferr, berr, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Pprfs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* ap, const T* afp, const T* b, lapack_int ldb, T* x,
                 lapack_int ldx, RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("pprfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, afp)) return -6;
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -7;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -9;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return PprfsWork(matrix_layout, uplo, n, nrhs, ap, afp,
                                        b, ldb, x, ldx, ferr, berr, work, rwork,
                                        iwork);
                     });
}

template <typename T>
lapack_int PpsvxWork(int matrix_layout, char fact, char uplo, lapack_int n,
                     lapack_int nrhs, T* ap, T* afp, char* equed, RealT<T>* s,
                     T* b, lapack_int ldb, T* x, lapack_int ldx,
                     RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  const bool given = lapack::Lsame(fact, 'F');
  MatrixArg<T> ap_arg = Packed(ap, uplo, n);
  ap_arg.out = lapack::Lsame(fact, 'E');
  MatrixArg<T> afp_arg = Packed(afp, uplo, n);
  afp_arg.in = given;
  afp_arg.out = !given;
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -13};
  x_arg.in = false;
  return CallWork<T, 4>(matrix_layout, Name<T>("ppsvx_work"), false,
                        {{ap_arg, afp_arg, {b, n, nrhs, ldb, -11}, x_arg}},
                        [&](auto& p, auto& ld) {
                          return lapack::Ppsvx<T>(fact, uplo, n, nrhs, p[0],
                                                  p[1], equed, s, p[2], ld[2],
                                                  p[3], ld[3], rcond, ferr,
                                                  berr, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Ppsvx(int matrix_layout, char fact, char uplo, lapack_int n,
                 lapack_int nrhs, T* ap, T* afp, char* equed, RealT<T>* s, T* b,
                 lapack_int ldb, T* x, lapack_int ldx, RealT<T>* rcond,
                 RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("ppsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (given && PpNancheck(n, afp)) return -7;
    if (PpNancheck(n, ap)) return -6;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -10;
    if (given && lapack::Lsame(*equed, 'Y') && VectorNancheck(n, s, 1)) {
      return -9;
    }
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return PpsvxWork(matrix_layout, fact, uplo, n, nrhs, ap,
                                        afp, equed, s, b, ldb, x, ldx, rcond,
                                        ferr, berr, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int SptrfWork(int matrix_layout, char uplo, lapack_int n, T* ap,
                     lapack_int* ipiv) {
  return CallWork<T, 1>(matrix_layout, Name<T>("sptrf_work"), false,
                        {{Packed(ap, uplo, n)}}, [&](auto& p, auto& /*ld*/) {
                          return lapack::Sptrf<T>(uplo, n, p[0], ipiv);
                        });
}

template <typename T>
lapack_int Sptrf(int matrix_layout, char uplo, lapack_int n, T* ap,
                 lapack_int* ipiv) {
  const std::string name = Name<T>("sptrf");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return SptrfWork(matrix_layout, uplo, n, ap, ipiv);
}

template <typename T>
lapack_int SptrsWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, const lapack_int* ipiv, T* b,
                     lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("sptrs_work"), false,
      {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)), {b, n, nrhs, ldb, -8}}},
      [&](auto& p, auto& ld) {
        return lapack::Sptrs<T>(uplo, n, nrhs, p[0], ipiv, p[1], ld[1]);
      });
}

template <typename T>
lapack_int Sptrs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* ap, const lapack_int* ipiv, T* b, lapack_int ldb) {
  const std::string name = Name<T>("sptrs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -7;
  }
  return SptrsWork(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

template <typename T>
lapack_int SpsvWork(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    T* ap, lapack_int* ipiv, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("spsv_work"), false,
      {{Packed(ap, uplo, n), {b, n, nrhs, ldb, -8}}}, [&](auto& p, auto& ld) {
        return lapack::Spsv<T>(uplo, n, nrhs, p[0], ipiv, p[1], ld[1]);
      });
}

template <typename T>
lapack_int Spsv(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                T* ap, lapack_int* ipiv, T* b, lapack_int ldb) {
  const std::string name = Name<T>("spsv");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -7;
  }
  return SpsvWork(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

template <typename T>
lapack_int SptriWork(
    int matrix_layout, char uplo, lapack_int n, T* ap, const lapack_int* ipiv,
    T* work, RealT<T>* rwork,
    lapack_int* iwork) {  // NOLINT(readability-non-const-parameter)
  (void)rwork;
  (void)iwork;
  return CallWork<T, 1>(matrix_layout, Name<T>("sptri_work"), false,
                        {{Packed(ap, uplo, n)}}, [&](auto& p, auto& /*ld*/) {
                          return lapack::Sptri<T>(uplo, n, p[0], ipiv, work);
                        });
}

template <typename T>
lapack_int Sptri(int matrix_layout, char uplo, lapack_int n, T* ap,
                 const lapack_int* ipiv) {
  const std::string name = Name<T>("sptri");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return WithWork<T>(
      name, n, 1, n, 1, [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        return SptriWork(matrix_layout, uplo, n, ap, ipiv, work, rwork, iwork);
      });
}

template <typename T>
lapack_int SpconWork(int matrix_layout, char uplo, lapack_int n, const T* ap,
                     const lapack_int* ipiv, RealT<T> anorm, RealT<T>* rcond,
                     T* work, RealT<T>* rwork, lapack_int* iwork) {
  (void)rwork;
  return CallWork<T, 1>(matrix_layout, Name<T>("spcon_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n))}},
                        [&](auto& p, auto& /*ld*/) {
                          return lapack::Spcon<T>(uplo, n, p[0], ipiv, anorm,
                                                  rcond, work, iwork);
                        });
}

template <typename T>
lapack_int Spcon(int matrix_layout, char uplo, lapack_int n, const T* ap,
                 const lapack_int* ipiv, RealT<T> anorm, RealT<T>* rcond) {
  const std::string name = Name<T>("spcon");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (VectorNancheck(1, &anorm, 1)) return -6;
    if (PpNancheck(n, ap)) return -4;
  }
  return WithWork<T>(name, 2 * n, n, 2 * n, 1,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return SpconWork(matrix_layout, uplo, n, ap, ipiv, anorm,
                                        rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int SprfsWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, const T* afp,
                     const lapack_int* ipiv, const T* b, lapack_int ldb, T* x,
                     lapack_int ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 4>(matrix_layout, Name<T>("sprfs_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)),
                          ReadOnly(Packed(const_cast<T*>(afp), uplo, n)),
                          Input(b, n, nrhs, ldb, -9),
                          {x, n, nrhs, ldx, -11}}},
                        [&](auto& p, auto& ld) {
                          return lapack::Sprfs<T>(
                              uplo, n, nrhs, p[0], p[1], ipiv, p[2], ld[2],
                              p[3], ld[3], ferr, berr, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Sprfs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* ap, const T* afp, const lapack_int* ipiv, const T* b,
                 lapack_int ldb, T* x, lapack_int ldx, RealT<T>* ferr,
                 RealT<T>* berr) {
  const std::string name = Name<T>("sprfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, afp)) return -6;
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -10;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return SprfsWork(matrix_layout, uplo, n, nrhs, ap, afp,
                                        ipiv, b, ldb, x, ldx, ferr, berr, work,
                                        rwork, iwork);
                     });
}

template <typename T>
lapack_int SpsvxWork(int matrix_layout, char fact, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, T* afp, lapack_int* ipiv,
                     const T* b, lapack_int ldb, T* x, lapack_int ldx,
                     RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  const bool given = lapack::Lsame(fact, 'F');
  MatrixArg<T> afp_arg = Packed(afp, uplo, n);
  afp_arg.in = given;
  afp_arg.out = !given;
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -12};
  x_arg.in = false;
  return CallWork<T, 4>(matrix_layout, Name<T>("spsvx_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)),
                          afp_arg, Input(b, n, nrhs, ldb, -10), x_arg}},
                        [&](auto& p, auto& ld) {
                          return lapack::Spsvx<T>(fact, uplo, n, nrhs, p[0],
                                                  p[1], ipiv, p[2], ld[2], p[3],
                                                  ld[3], rcond, ferr, berr,
                                                  work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Spsvx(int matrix_layout, char fact, char uplo, lapack_int n,
                 lapack_int nrhs, const T* ap, T* afp, lapack_int* ipiv,
                 const T* b, lapack_int ldb, T* x, lapack_int ldx,
                 RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("spsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (given && PpNancheck(n, afp)) return -7;
    if (PpNancheck(n, ap)) return -6;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -9;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return SpsvxWork(matrix_layout, fact, uplo, n, nrhs, ap,
                                        afp, ipiv, b, ldb, x, ldx, rcond, ferr,
                                        berr, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int HptrfWork(int matrix_layout, char uplo, lapack_int n, T* ap,
                     lapack_int* ipiv) {
  return CallWork<T, 1>(matrix_layout, Name<T>("hptrf_work"), false,
                        {{Packed(ap, uplo, n)}}, [&](auto& p, auto& /*ld*/) {
                          return lapack::Hptrf<T>(uplo, n, p[0], ipiv);
                        });
}

template <typename T>
lapack_int Hptrf(int matrix_layout, char uplo, lapack_int n, T* ap,
                 lapack_int* ipiv) {
  const std::string name = Name<T>("hptrf");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return HptrfWork(matrix_layout, uplo, n, ap, ipiv);
}

template <typename T>
lapack_int HptrsWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, const lapack_int* ipiv, T* b,
                     lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("hptrs_work"), false,
      {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)), {b, n, nrhs, ldb, -8}}},
      [&](auto& p, auto& ld) {
        return lapack::Hptrs<T>(uplo, n, nrhs, p[0], ipiv, p[1], ld[1]);
      });
}

template <typename T>
lapack_int Hptrs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* ap, const lapack_int* ipiv, T* b, lapack_int ldb) {
  const std::string name = Name<T>("hptrs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -7;
  }
  return HptrsWork(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

template <typename T>
lapack_int HpsvWork(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    T* ap, lapack_int* ipiv, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("hpsv_work"), false,
      {{Packed(ap, uplo, n), {b, n, nrhs, ldb, -8}}}, [&](auto& p, auto& ld) {
        return lapack::Hpsv<T>(uplo, n, nrhs, p[0], ipiv, p[1], ld[1]);
      });
}

template <typename T>
lapack_int Hpsv(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                T* ap, lapack_int* ipiv, T* b, lapack_int ldb) {
  const std::string name = Name<T>("hpsv");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -7;
  }
  return HpsvWork(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

template <typename T>
lapack_int HptriWork(
    int matrix_layout, char uplo, lapack_int n, T* ap, const lapack_int* ipiv,
    T* work, RealT<T>* rwork,
    lapack_int* iwork) {  // NOLINT(readability-non-const-parameter)
  (void)rwork;
  (void)iwork;
  return CallWork<T, 1>(matrix_layout, Name<T>("hptri_work"), false,
                        {{Packed(ap, uplo, n)}}, [&](auto& p, auto& /*ld*/) {
                          return lapack::Hptri<T>(uplo, n, p[0], ipiv, work);
                        });
}

template <typename T>
lapack_int Hptri(int matrix_layout, char uplo, lapack_int n, T* ap,
                 const lapack_int* ipiv) {
  const std::string name = Name<T>("hptri");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return WithWork<T>(
      name, n, 1, n, 1, [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
        return HptriWork(matrix_layout, uplo, n, ap, ipiv, work, rwork, iwork);
      });
}

template <typename T>
lapack_int HpconWork(int matrix_layout, char uplo, lapack_int n, const T* ap,
                     const lapack_int* ipiv, RealT<T> anorm, RealT<T>* rcond,
                     T* work, RealT<T>* rwork, lapack_int* iwork) {
  (void)rwork;
  return CallWork<T, 1>(matrix_layout, Name<T>("hpcon_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n))}},
                        [&](auto& p, auto& /*ld*/) {
                          return lapack::Hpcon<T>(uplo, n, p[0], ipiv, anorm,
                                                  rcond, work, iwork);
                        });
}

template <typename T>
lapack_int Hpcon(int matrix_layout, char uplo, lapack_int n, const T* ap,
                 const lapack_int* ipiv, RealT<T> anorm, RealT<T>* rcond) {
  const std::string name = Name<T>("hpcon");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (VectorNancheck(1, &anorm, 1)) return -6;
    if (PpNancheck(n, ap)) return -4;
  }
  return WithWork<T>(name, 2 * n, n, 2 * n, 1,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return HpconWork(matrix_layout, uplo, n, ap, ipiv, anorm,
                                        rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int HprfsWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, const T* afp,
                     const lapack_int* ipiv, const T* b, lapack_int ldb, T* x,
                     lapack_int ldx, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 4>(matrix_layout, Name<T>("hprfs_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)),
                          ReadOnly(Packed(const_cast<T*>(afp), uplo, n)),
                          Input(b, n, nrhs, ldb, -9),
                          {x, n, nrhs, ldx, -11}}},
                        [&](auto& p, auto& ld) {
                          return lapack::Hprfs<T>(
                              uplo, n, nrhs, p[0], p[1], ipiv, p[2], ld[2],
                              p[3], ld[3], ferr, berr, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Hprfs(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* ap, const T* afp, const lapack_int* ipiv, const T* b,
                 lapack_int ldb, T* x, lapack_int ldx, RealT<T>* ferr,
                 RealT<T>* berr) {
  const std::string name = Name<T>("hprfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, afp)) return -6;
    if (PpNancheck(n, ap)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -10;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return HprfsWork(matrix_layout, uplo, n, nrhs, ap, afp,
                                        ipiv, b, ldb, x, ldx, ferr, berr, work,
                                        rwork, iwork);
                     });
}

template <typename T>
lapack_int HpsvxWork(int matrix_layout, char fact, char uplo, lapack_int n,
                     lapack_int nrhs, const T* ap, T* afp, lapack_int* ipiv,
                     const T* b, lapack_int ldb, T* x, lapack_int ldx,
                     RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  const bool given = lapack::Lsame(fact, 'F');
  MatrixArg<T> afp_arg = Packed(afp, uplo, n);
  afp_arg.in = given;
  afp_arg.out = !given;
  MatrixArg<T> x_arg{x, n, nrhs, ldx, -12};
  x_arg.in = false;
  return CallWork<T, 4>(matrix_layout, Name<T>("hpsvx_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)),
                          afp_arg, Input(b, n, nrhs, ldb, -10), x_arg}},
                        [&](auto& p, auto& ld) {
                          return lapack::Hpsvx<T>(fact, uplo, n, nrhs, p[0],
                                                  p[1], ipiv, p[2], ld[2], p[3],
                                                  ld[3], rcond, ferr, berr,
                                                  work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Hpsvx(int matrix_layout, char fact, char uplo, lapack_int n,
                 lapack_int nrhs, const T* ap, T* afp, lapack_int* ipiv,
                 const T* b, lapack_int ldb, T* x, lapack_int ldx,
                 RealT<T>* rcond, RealT<T>* ferr, RealT<T>* berr) {
  const std::string name = Name<T>("hpsvx");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    const bool given = lapack::Lsame(fact, 'F');
    if (given && PpNancheck(n, afp)) return -7;
    if (PpNancheck(n, ap)) return -6;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -9;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return HpsvxWork(matrix_layout, fact, uplo, n, nrhs, ap,
                                        afp, ipiv, b, ldb, x, ldx, rcond, ferr,
                                        berr, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int PpequWork(int matrix_layout, char uplo, lapack_int n, const T* ap,
                     RealT<T>* s, RealT<T>* scond, RealT<T>* amax) {
  return CallWork<T, 1>(matrix_layout, Name<T>("ppequ_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n))}},
                        [&](auto& p, auto& /*ld*/) {
                          return lapack::Ppequ<T>(uplo, n, p[0], s, scond,
                                                  amax);
                        });
}

template <typename T>
lapack_int Ppequ(int matrix_layout, char uplo, lapack_int n, const T* ap,
                 RealT<T>* s, RealT<T>* scond, RealT<T>* amax) {
  const std::string name = Name<T>("ppequ");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return PpequWork(matrix_layout, uplo, n, ap, s, scond, amax);
}

template <typename T>
lapack_int TptriWork(int matrix_layout, char uplo, char diag, lapack_int n,
                     T* ap) {
  return CallWork<T, 1>(matrix_layout, Name<T>("tptri_work"), false,
                        {{Packed(ap, uplo, n)}}, [&](auto& p, auto& /*ld*/) {
                          return lapack::Tptri<T>(uplo, diag, n, p[0]);
                        });
}

template <typename T>
lapack_int Tptri(int matrix_layout, char uplo, char diag, lapack_int n, T* ap) {
  const std::string name = Name<T>("tptri");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TpNancheck(matrix_layout, uplo, diag, n, ap)) return -5;
  }
  return TptriWork(matrix_layout, uplo, diag, n, ap);
}

template <typename T>
lapack_int TptrsWork(int matrix_layout, char uplo, char trans, char diag,
                     lapack_int n, lapack_int nrhs, const T* ap, T* b,
                     lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, Name<T>("tptrs_work"), false,
      {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)), {b, n, nrhs, ldb, -9}}},
      [&](auto& p, auto& ld) {
        return lapack::Tptrs<T>(uplo, trans, diag, n, nrhs, p[0], p[1], ld[1]);
      });
}

template <typename T>
lapack_int Tptrs(int matrix_layout, char uplo, char trans, char diag,
                 lapack_int n, lapack_int nrhs, const T* ap, T* b,
                 lapack_int ldb) {
  const std::string name = Name<T>("tptrs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TpNancheck(matrix_layout, uplo, diag, n, ap)) return -7;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
  }
  return TptrsWork(matrix_layout, uplo, trans, diag, n, nrhs, ap, b, ldb);
}

template <typename T>
lapack_int TpconWork(int matrix_layout, char norm, char uplo, char diag,
                     lapack_int n, const T* ap, RealT<T>* rcond, T* work,
                     RealT<T>* rwork, lapack_int* iwork) {
  return CallWork<T, 1>(matrix_layout, Name<T>("tpcon_work"), false,
                        {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n))}},
                        [&](auto& p, auto& /*ld*/) {
                          return lapack::Tpcon<T>(norm, uplo, diag, n, p[0],
                                                  rcond, work, rwork, iwork);
                        });
}

template <typename T>
lapack_int Tpcon(int matrix_layout, char norm, char uplo, char diag,
                 lapack_int n, const T* ap, RealT<T>* rcond) {
  const std::string name = Name<T>("tpcon");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TpNancheck(matrix_layout, uplo, diag, n, ap)) return -6;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return TpconWork(matrix_layout, norm, uplo, diag, n, ap,
                                        rcond, work, rwork, iwork);
                     });
}

template <typename T>
lapack_int TprfsWork(int matrix_layout, char uplo, char trans, char diag,
                     lapack_int n, lapack_int nrhs, const T* ap, const T* b,
                     lapack_int ldb, const T* x, lapack_int ldx, RealT<T>* ferr,
                     RealT<T>* berr, T* work, RealT<T>* rwork,
                     lapack_int* iwork) {
  return CallWork<T, 3>(
      matrix_layout, Name<T>("tprfs_work"), false,
      {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)),
        Input(b, n, nrhs, ldb, -9), Input(x, n, nrhs, ldx, -11)}},
      [&](auto& p, auto& ld) {
        return lapack::Tprfs<T>(uplo, trans, diag, n, nrhs, p[0], p[1], ld[1],
                                p[2], ld[2], ferr, berr, work, rwork, iwork);
      });
}

template <typename T>
lapack_int Tprfs(int matrix_layout, char uplo, char trans, char diag,
                 lapack_int n, lapack_int nrhs, const T* ap, const T* b,
                 lapack_int ldb, const T* x, lapack_int ldx, RealT<T>* ferr,
                 RealT<T>* berr) {
  const std::string name = Name<T>("tprfs");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TpNancheck(matrix_layout, uplo, diag, n, ap)) return -7;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
    if (GeNancheck(matrix_layout, n, nrhs, x, ldx)) return -10;
  }
  return WithWork<T>(name, 3 * n, n, 2 * n, n,
                     [&](T* work, RealT<T>* rwork, lapack_int* iwork) {
                       return TprfsWork(matrix_layout, uplo, trans, diag, n,
                                        nrhs, ap, b, ldb, x, ldx, ferr, berr,
                                        work, rwork, iwork);
                     });
}

template <typename T>
lapack_int TpttrWork(int matrix_layout, char uplo, lapack_int n, const T* ap,
                     T* a, lapack_int lda) {
  MatrixArg<T> a_arg = Triangle(MatrixArg<T>{a, n, n, lda, -6}, uplo);
  a_arg.in = false;
  return CallWork<T, 2>(
      matrix_layout, Name<T>("tpttr_work"), false,
      {{ReadOnly(Packed(const_cast<T*>(ap), uplo, n)), a_arg}},
      [&](auto& p, auto& ld) {
        return lapack::Tpttr<T>(uplo, n, p[0], p[1], ld[1]);
      });
}

template <typename T>
lapack_int Tpttr(int matrix_layout, char uplo, lapack_int n, const T* ap, T* a,
                 lapack_int lda) {
  const std::string name = Name<T>("tpttr");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PpNancheck(n, ap)) return -4;
  }
  return TpttrWork(matrix_layout, uplo, n, ap, a, lda);
}

template <typename T>
lapack_int TrttpWork(int matrix_layout, char uplo, lapack_int n, const T* a,
                     lapack_int lda, T* ap) {
  MatrixArg<T> ap_arg = Packed(ap, uplo, n);
  ap_arg.in = false;
  return CallWork<T, 2>(matrix_layout, Name<T>("trttp_work"), false,
                        {{Input(a, n, n, lda, -5), ap_arg}},
                        [&](auto& p, auto& ld) {
                          return lapack::Trttp<T>(uplo, n, p[0], ld[0], p[1]);
                        });
}

template <typename T>
lapack_int Trttp(int matrix_layout, char uplo, lapack_int n, const T* a,
                 lapack_int lda, T* ap) {
  const std::string name = Name<T>("trttp");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (TrNancheck(matrix_layout, uplo, 'N', n, a, lda)) return -4;
  }
  return TrttpWork(matrix_layout, uplo, n, a, lda, ap);
}

}  // namespace
}  // namespace lapacke
}  // namespace hwyblas

namespace lapacke = hwyblas::lapacke;

extern "C" {

HWYBLAS_API lapack_int LAPACKE_spptrf_work(int matrix_layout, char uplo,
                                           lapack_int n, float* ap) {
  return lapacke::PptrfWork<float>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_spptrf(int matrix_layout, char uplo,
                                      lapack_int n, float* ap) {
  return lapacke::Pptrf<float>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_spptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const float* ap, float* b,
                                           lapack_int ldb) {
  return lapacke::PptrsWork<float>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_spptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const float* ap, float* b,
                                      lapack_int ldb) {
  return lapacke::Pptrs<float>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_sppsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          float* ap, float* b, lapack_int ldb) {
  return lapacke::PpsvWork<float>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_sppsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, float* ap, float* b,
                                     lapack_int ldb) {
  return lapacke::Ppsv<float>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_spptri_work(int matrix_layout, char uplo,
                                           lapack_int n, float* ap) {
  return lapacke::PptriWork<float>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_spptri(int matrix_layout, char uplo,
                                      lapack_int n, float* ap) {
  return lapacke::Pptri<float>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_sppcon_work(int matrix_layout, char uplo,
                                           lapack_int n, const float* ap,
                                           float anorm, float* rcond,
                                           float* work, lapack_int* iwork) {
  return lapacke::PpconWork<float>(matrix_layout, uplo, n, ap, anorm, rcond,
                                   work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sppcon(int matrix_layout, char uplo,
                                      lapack_int n, const float* ap,
                                      float anorm, float* rcond) {
  return lapacke::Ppcon<float>(matrix_layout, uplo, n, ap, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_spprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const float* ap, const float* afp, const float* b, lapack_int ldb, float* x,
    lapack_int ldx, float* ferr, float* berr, float* work, lapack_int* iwork) {
  return lapacke::PprfsWork<float>(matrix_layout, uplo, n, nrhs, ap, afp, b,
                                   ldb, x, ldx, ferr, berr, work, nullptr,
                                   iwork);
}

HWYBLAS_API lapack_int LAPACKE_spprfs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const float* ap, const float* afp,
                                      const float* b, lapack_int ldb, float* x,
                                      lapack_int ldx, float* ferr,
                                      float* berr) {
  return lapacke::Pprfs<float>(matrix_layout, uplo, n, nrhs, ap, afp, b, ldb, x,
                               ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_sppsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    float* ap, float* afp, char* equed, float* s, float* b, lapack_int ldb,
    float* x, lapack_int ldx, float* rcond, float* ferr, float* berr,
    float* work, lapack_int* iwork) {
  return lapacke::PpsvxWork<float>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                                   equed, s, b, ldb, x, ldx, rcond, ferr, berr,
                                   work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sppsvx(int matrix_layout, char fact, char uplo,
                                      lapack_int n, lapack_int nrhs, float* ap,
                                      float* afp, char* equed, float* s,
                                      float* b, lapack_int ldb, float* x,
                                      lapack_int ldx, float* rcond, float* ferr,
                                      float* berr) {
  return lapacke::Ppsvx<float>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                               equed, s, b, ldb, x, ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_ssptrf_work(int matrix_layout, char uplo,
                                           lapack_int n, float* ap,
                                           lapack_int* ipiv) {
  return lapacke::SptrfWork<float>(matrix_layout, uplo, n, ap, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssptrf(int matrix_layout, char uplo,
                                      lapack_int n, float* ap,
                                      lapack_int* ipiv) {
  return lapacke::Sptrf<float>(matrix_layout, uplo, n, ap, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const float* ap,
                                           const lapack_int* ipiv, float* b,
                                           lapack_int ldb) {
  return lapacke::SptrsWork<float>(matrix_layout, uplo, n, nrhs, ap, ipiv, b,
                                   ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const float* ap, const lapack_int* ipiv,
                                      float* b, lapack_int ldb) {
  return lapacke::Sptrs<float>(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_sspsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          float* ap, lapack_int* ipiv, float* b,
                                          lapack_int ldb) {
  return lapacke::SpsvWork<float>(matrix_layout, uplo, n, nrhs, ap, ipiv, b,
                                  ldb);
}

HWYBLAS_API lapack_int LAPACKE_sspsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, float* ap,
                                     lapack_int* ipiv, float* b,
                                     lapack_int ldb) {
  return lapacke::Spsv<float>(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssptri_work(int matrix_layout, char uplo,
                                           lapack_int n, float* ap,
                                           const lapack_int* ipiv,
                                           float* work) {
  return lapacke::SptriWork<float>(matrix_layout, uplo, n, ap, ipiv, work,
                                   nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ssptri(int matrix_layout, char uplo,
                                      lapack_int n, float* ap,
                                      const lapack_int* ipiv) {
  return lapacke::Sptri<float>(matrix_layout, uplo, n, ap, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_sspcon_work(int matrix_layout, char uplo,
                                           lapack_int n, const float* ap,
                                           const lapack_int* ipiv, float anorm,
                                           float* rcond, float* work,
                                           lapack_int* iwork) {
  return lapacke::SpconWork<float>(matrix_layout, uplo, n, ap, ipiv, anorm,
                                   rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sspcon(int matrix_layout, char uplo,
                                      lapack_int n, const float* ap,
                                      const lapack_int* ipiv, float anorm,
                                      float* rcond) {
  return lapacke::Spcon<float>(matrix_layout, uplo, n, ap, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int
LAPACKE_ssprfs_work(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    const float* ap, const float* afp, const lapack_int* ipiv,
                    const float* b, lapack_int ldb, float* x, lapack_int ldx,
                    float* ferr, float* berr, float* work, lapack_int* iwork) {
  return lapacke::SprfsWork<float>(matrix_layout, uplo, n, nrhs, ap, afp, ipiv,
                                   b, ldb, x, ldx, ferr, berr, work, nullptr,
                                   iwork);
}

HWYBLAS_API lapack_int LAPACKE_ssprfs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const float* ap, const float* afp,
                                      const lapack_int* ipiv, const float* b,
                                      lapack_int ldb, float* x, lapack_int ldx,
                                      float* ferr, float* berr) {
  return lapacke::Sprfs<float>(matrix_layout, uplo, n, nrhs, ap, afp, ipiv, b,
                               ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_sspsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const float* ap, float* afp, lapack_int* ipiv, const float* b,
    lapack_int ldb, float* x, lapack_int ldx, float* rcond, float* ferr,
    float* berr, float* work, lapack_int* iwork) {
  return lapacke::SpsvxWork<float>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                                   ipiv, b, ldb, x, ldx, rcond, ferr, berr,
                                   work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_sspsvx(int matrix_layout, char fact, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const float* ap, float* afp,
                                      lapack_int* ipiv, const float* b,
                                      lapack_int ldb, float* x, lapack_int ldx,
                                      float* rcond, float* ferr, float* berr) {
  return lapacke::Spsvx<float>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                               ipiv, b, ldb, x, ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_sppequ_work(int matrix_layout, char uplo,
                                           lapack_int n, const float* ap,
                                           float* s, float* scond,
                                           float* amax) {
  return lapacke::PpequWork<float>(matrix_layout, uplo, n, ap, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_sppequ(int matrix_layout, char uplo,
                                      lapack_int n, const float* ap, float* s,
                                      float* scond, float* amax) {
  return lapacke::Ppequ<float>(matrix_layout, uplo, n, ap, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_stptri_work(int matrix_layout, char uplo,
                                           char diag, lapack_int n, float* ap) {
  return lapacke::TptriWork<float>(matrix_layout, uplo, diag, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_stptri(int matrix_layout, char uplo, char diag,
                                      lapack_int n, float* ap) {
  return lapacke::Tptri<float>(matrix_layout, uplo, diag, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_stptrs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int nrhs, const float* ap,
                                           float* b, lapack_int ldb) {
  return lapacke::TptrsWork<float>(matrix_layout, uplo, trans, diag, n, nrhs,
                                   ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_stptrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const float* ap, float* b,
                                      lapack_int ldb) {
  return lapacke::Tptrs<float>(matrix_layout, uplo, trans, diag, n, nrhs, ap, b,
                               ldb);
}

HWYBLAS_API lapack_int LAPACKE_stpcon_work(int matrix_layout, char norm,
                                           char uplo, char diag, lapack_int n,
                                           const float* ap, float* rcond,
                                           float* work, lapack_int* iwork) {
  return lapacke::TpconWork<float>(matrix_layout, norm, uplo, diag, n, ap,
                                   rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_stpcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n, const float* ap,
                                      float* rcond) {
  return lapacke::Tpcon<float>(matrix_layout, norm, uplo, diag, n, ap, rcond);
}

HWYBLAS_API lapack_int LAPACKE_stprfs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int nrhs, const float* ap,
                                           const float* b, lapack_int ldb,
                                           const float* x, lapack_int ldx,
                                           float* ferr, float* berr,
                                           float* work, lapack_int* iwork) {
  return lapacke::TprfsWork<float>(matrix_layout, uplo, trans, diag, n, nrhs,
                                   ap, b, ldb, x, ldx, ferr, berr, work,
                                   nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_stprfs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const float* ap, const float* b,
                                      lapack_int ldb, const float* x,
                                      lapack_int ldx, float* ferr,
                                      float* berr) {
  return lapacke::Tprfs<float>(matrix_layout, uplo, trans, diag, n, nrhs, ap, b,
                               ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_stpttr_work(int matrix_layout, char uplo,
                                           lapack_int n, const float* ap,
                                           float* a, lapack_int lda) {
  return lapacke::TpttrWork<float>(matrix_layout, uplo, n, ap, a, lda);
}

HWYBLAS_API lapack_int LAPACKE_stpttr(int matrix_layout, char uplo,
                                      lapack_int n, const float* ap, float* a,
                                      lapack_int lda) {
  return lapacke::Tpttr<float>(matrix_layout, uplo, n, ap, a, lda);
}

HWYBLAS_API lapack_int LAPACKE_strttp_work(int matrix_layout, char uplo,
                                           lapack_int n, const float* a,
                                           lapack_int lda, float* ap) {
  return lapacke::TrttpWork<float>(matrix_layout, uplo, n, a, lda, ap);
}

HWYBLAS_API lapack_int LAPACKE_strttp(int matrix_layout, char uplo,
                                      lapack_int n, const float* a,
                                      lapack_int lda, float* ap) {
  return lapacke::Trttp<float>(matrix_layout, uplo, n, a, lda, ap);
}

HWYBLAS_API lapack_int LAPACKE_dpptrf_work(int matrix_layout, char uplo,
                                           lapack_int n, double* ap) {
  return lapacke::PptrfWork<double>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_dpptrf(int matrix_layout, char uplo,
                                      lapack_int n, double* ap) {
  return lapacke::Pptrf<double>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_dpptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const double* ap, double* b,
                                           lapack_int ldb) {
  return lapacke::PptrsWork<double>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dpptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const double* ap, double* b,
                                      lapack_int ldb) {
  return lapacke::Pptrs<double>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dppsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          double* ap, double* b,
                                          lapack_int ldb) {
  return lapacke::PpsvWork<double>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dppsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, double* ap, double* b,
                                     lapack_int ldb) {
  return lapacke::Ppsv<double>(matrix_layout, uplo, n, nrhs, ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dpptri_work(int matrix_layout, char uplo,
                                           lapack_int n, double* ap) {
  return lapacke::PptriWork<double>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_dpptri(int matrix_layout, char uplo,
                                      lapack_int n, double* ap) {
  return lapacke::Pptri<double>(matrix_layout, uplo, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_dppcon_work(int matrix_layout, char uplo,
                                           lapack_int n, const double* ap,
                                           double anorm, double* rcond,
                                           double* work, lapack_int* iwork) {
  return lapacke::PpconWork<double>(matrix_layout, uplo, n, ap, anorm, rcond,
                                    work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dppcon(int matrix_layout, char uplo,
                                      lapack_int n, const double* ap,
                                      double anorm, double* rcond) {
  return lapacke::Ppcon<double>(matrix_layout, uplo, n, ap, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dpprfs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const double* ap, const double* afp,
                                           const double* b, lapack_int ldb,
                                           double* x, lapack_int ldx,
                                           double* ferr, double* berr,
                                           double* work, lapack_int* iwork) {
  return lapacke::PprfsWork<double>(matrix_layout, uplo, n, nrhs, ap, afp, b,
                                    ldb, x, ldx, ferr, berr, work, nullptr,
                                    iwork);
}

HWYBLAS_API lapack_int LAPACKE_dpprfs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const double* ap, const double* afp,
                                      const double* b, lapack_int ldb,
                                      double* x, lapack_int ldx, double* ferr,
                                      double* berr) {
  return lapacke::Pprfs<double>(matrix_layout, uplo, n, nrhs, ap, afp, b, ldb,
                                x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dppsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    double* ap, double* afp, char* equed, double* s, double* b, lapack_int ldb,
    double* x, lapack_int ldx, double* rcond, double* ferr, double* berr,
    double* work, lapack_int* iwork) {
  return lapacke::PpsvxWork<double>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                                    equed, s, b, ldb, x, ldx, rcond, ferr, berr,
                                    work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dppsvx(int matrix_layout, char fact, char uplo,
                                      lapack_int n, lapack_int nrhs, double* ap,
                                      double* afp, char* equed, double* s,
                                      double* b, lapack_int ldb, double* x,
                                      lapack_int ldx, double* rcond,
                                      double* ferr, double* berr) {
  return lapacke::Ppsvx<double>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                                equed, s, b, ldb, x, ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dsptrf_work(int matrix_layout, char uplo,
                                           lapack_int n, double* ap,
                                           lapack_int* ipiv) {
  return lapacke::SptrfWork<double>(matrix_layout, uplo, n, ap, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsptrf(int matrix_layout, char uplo,
                                      lapack_int n, double* ap,
                                      lapack_int* ipiv) {
  return lapacke::Sptrf<double>(matrix_layout, uplo, n, ap, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const double* ap,
                                           const lapack_int* ipiv, double* b,
                                           lapack_int ldb) {
  return lapacke::SptrsWork<double>(matrix_layout, uplo, n, nrhs, ap, ipiv, b,
                                    ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const double* ap, const lapack_int* ipiv,
                                      double* b, lapack_int ldb) {
  return lapacke::Sptrs<double>(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dspsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          double* ap, lapack_int* ipiv,
                                          double* b, lapack_int ldb) {
  return lapacke::SpsvWork<double>(matrix_layout, uplo, n, nrhs, ap, ipiv, b,
                                   ldb);
}

HWYBLAS_API lapack_int LAPACKE_dspsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, double* ap,
                                     lapack_int* ipiv, double* b,
                                     lapack_int ldb) {
  return lapacke::Spsv<double>(matrix_layout, uplo, n, nrhs, ap, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsptri_work(int matrix_layout, char uplo,
                                           lapack_int n, double* ap,
                                           const lapack_int* ipiv,
                                           double* work) {
  return lapacke::SptriWork<double>(matrix_layout, uplo, n, ap, ipiv, work,
                                    nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_dsptri(int matrix_layout, char uplo,
                                      lapack_int n, double* ap,
                                      const lapack_int* ipiv) {
  return lapacke::Sptri<double>(matrix_layout, uplo, n, ap, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dspcon_work(int matrix_layout, char uplo,
                                           lapack_int n, const double* ap,
                                           const lapack_int* ipiv, double anorm,
                                           double* rcond, double* work,
                                           lapack_int* iwork) {
  return lapacke::SpconWork<double>(matrix_layout, uplo, n, ap, ipiv, anorm,
                                    rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dspcon(int matrix_layout, char uplo,
                                      lapack_int n, const double* ap,
                                      const lapack_int* ipiv, double anorm,
                                      double* rcond) {
  return lapacke::Spcon<double>(matrix_layout, uplo, n, ap, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dsprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const double* ap, const double* afp, const lapack_int* ipiv,
    const double* b, lapack_int ldb, double* x, lapack_int ldx, double* ferr,
    double* berr, double* work, lapack_int* iwork) {
  return lapacke::SprfsWork<double>(matrix_layout, uplo, n, nrhs, ap, afp, ipiv,
                                    b, ldb, x, ldx, ferr, berr, work, nullptr,
                                    iwork);
}

HWYBLAS_API lapack_int LAPACKE_dsprfs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const double* ap, const double* afp,
                                      const lapack_int* ipiv, const double* b,
                                      lapack_int ldb, double* x, lapack_int ldx,
                                      double* ferr, double* berr) {
  return lapacke::Sprfs<double>(matrix_layout, uplo, n, nrhs, ap, afp, ipiv, b,
                                ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dspsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const double* ap, double* afp, lapack_int* ipiv, const double* b,
    lapack_int ldb, double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, double* work, lapack_int* iwork) {
  return lapacke::SpsvxWork<double>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                                    ipiv, b, ldb, x, ldx, rcond, ferr, berr,
                                    work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dspsvx(int matrix_layout, char fact, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const double* ap, double* afp,
                                      lapack_int* ipiv, const double* b,
                                      lapack_int ldb, double* x, lapack_int ldx,
                                      double* rcond, double* ferr,
                                      double* berr) {
  return lapacke::Spsvx<double>(matrix_layout, fact, uplo, n, nrhs, ap, afp,
                                ipiv, b, ldb, x, ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dppequ_work(int matrix_layout, char uplo,
                                           lapack_int n, const double* ap,
                                           double* s, double* scond,
                                           double* amax) {
  return lapacke::PpequWork<double>(matrix_layout, uplo, n, ap, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_dppequ(int matrix_layout, char uplo,
                                      lapack_int n, const double* ap, double* s,
                                      double* scond, double* amax) {
  return lapacke::Ppequ<double>(matrix_layout, uplo, n, ap, s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_dtptri_work(int matrix_layout, char uplo,
                                           char diag, lapack_int n,
                                           double* ap) {
  return lapacke::TptriWork<double>(matrix_layout, uplo, diag, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_dtptri(int matrix_layout, char uplo, char diag,
                                      lapack_int n, double* ap) {
  return lapacke::Tptri<double>(matrix_layout, uplo, diag, n, ap);
}

HWYBLAS_API lapack_int LAPACKE_dtptrs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int nrhs, const double* ap,
                                           double* b, lapack_int ldb) {
  return lapacke::TptrsWork<double>(matrix_layout, uplo, trans, diag, n, nrhs,
                                    ap, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dtptrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const double* ap, double* b,
                                      lapack_int ldb) {
  return lapacke::Tptrs<double>(matrix_layout, uplo, trans, diag, n, nrhs, ap,
                                b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dtpcon_work(int matrix_layout, char norm,
                                           char uplo, char diag, lapack_int n,
                                           const double* ap, double* rcond,
                                           double* work, lapack_int* iwork) {
  return lapacke::TpconWork<double>(matrix_layout, norm, uplo, diag, n, ap,
                                    rcond, work, nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dtpcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n, const double* ap,
                                      double* rcond) {
  return lapacke::Tpcon<double>(matrix_layout, norm, uplo, diag, n, ap, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dtprfs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int nrhs, const double* ap,
                                           const double* b, lapack_int ldb,
                                           const double* x, lapack_int ldx,
                                           double* ferr, double* berr,
                                           double* work, lapack_int* iwork) {
  return lapacke::TprfsWork<double>(matrix_layout, uplo, trans, diag, n, nrhs,
                                    ap, b, ldb, x, ldx, ferr, berr, work,
                                    nullptr, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dtprfs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const double* ap, const double* b,
                                      lapack_int ldb, const double* x,
                                      lapack_int ldx, double* ferr,
                                      double* berr) {
  return lapacke::Tprfs<double>(matrix_layout, uplo, trans, diag, n, nrhs, ap,
                                b, ldb, x, ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_dtpttr_work(int matrix_layout, char uplo,
                                           lapack_int n, const double* ap,
                                           double* a, lapack_int lda) {
  return lapacke::TpttrWork<double>(matrix_layout, uplo, n, ap, a, lda);
}

HWYBLAS_API lapack_int LAPACKE_dtpttr(int matrix_layout, char uplo,
                                      lapack_int n, const double* ap, double* a,
                                      lapack_int lda) {
  return lapacke::Tpttr<double>(matrix_layout, uplo, n, ap, a, lda);
}

HWYBLAS_API lapack_int LAPACKE_dtrttp_work(int matrix_layout, char uplo,
                                           lapack_int n, const double* a,
                                           lapack_int lda, double* ap) {
  return lapacke::TrttpWork<double>(matrix_layout, uplo, n, a, lda, ap);
}

HWYBLAS_API lapack_int LAPACKE_dtrttp(int matrix_layout, char uplo,
                                      lapack_int n, const double* a,
                                      lapack_int lda, double* ap) {
  return lapacke::Trttp<double>(matrix_layout, uplo, n, a, lda, ap);
}

HWYBLAS_API lapack_int LAPACKE_cpptrf_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_float* ap) {
  return lapacke::PptrfWork<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_cpptrf(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_float* ap) {
  return lapacke::Pptrf<hwyblas::c32>(matrix_layout, uplo, n,
                                      hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_cpptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const lapack_complex_float* ap,
                                           lapack_complex_float* b,
                                           lapack_int ldb) {
  return lapacke::PptrsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cpptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const lapack_complex_float* ap,
                                      lapack_complex_float* b, lapack_int ldb) {
  return lapacke::Pptrs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cppsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          lapack_complex_float* ap,
                                          lapack_complex_float* b,
                                          lapack_int ldb) {
  return lapacke::PpsvWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap),
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cppsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, lapack_complex_float* ap,
                                     lapack_complex_float* b, lapack_int ldb) {
  return lapacke::Ppsv<hwyblas::c32>(matrix_layout, uplo, n, nrhs,
                                     hwyblas::lapack::As<hwyblas::c32>(ap),
                                     hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cpptri_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_float* ap) {
  return lapacke::PptriWork<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_cpptri(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_float* ap) {
  return lapacke::Pptri<hwyblas::c32>(matrix_layout, uplo, n,
                                      hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_cppcon_work(
    int matrix_layout, char uplo, lapack_int n, const lapack_complex_float* ap,
    float anorm, float* rcond, lapack_complex_float* work, float* rwork) {
  return lapacke::PpconWork<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      anorm, rcond, hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cppcon(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_float* ap,
                                      float anorm, float* rcond) {
  return lapacke::Ppcon<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_cpprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, const lapack_complex_float* afp,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr, lapack_complex_float* work,
    float* rwork) {
  return lapacke::PprfsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afp)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cpprfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, const lapack_complex_float* afp,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Pprfs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afp)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cppsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    lapack_complex_float* ap, lapack_complex_float* afp, char* equed, float* s,
    lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::PpsvxWork<hwyblas::c32>(
      matrix_layout, fact, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap),
      hwyblas::lapack::As<hwyblas::c32>(afp), equed, s,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb,
      hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cppsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    lapack_complex_float* ap, lapack_complex_float* afp, char* equed, float* s,
    lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr) {
  return lapacke::Ppsvx<hwyblas::c32>(
      matrix_layout, fact, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap),
      hwyblas::lapack::As<hwyblas::c32>(afp), equed, s,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb,
      hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_csptrf_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_float* ap,
                                           lapack_int* ipiv) {
  return lapacke::SptrfWork<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csptrf(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_float* ap,
                                      lapack_int* ipiv) {
  return lapacke::Sptrf<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const lapack_complex_float* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_float* b,
                                           lapack_int ldb) {
  return lapacke::SptrsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_csptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const lapack_complex_float* ap,
                                      const lapack_int* ipiv,
                                      lapack_complex_float* b, lapack_int ldb) {
  return lapacke::Sptrs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cspsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          lapack_complex_float* ap,
                                          lapack_int* ipiv,
                                          lapack_complex_float* b,
                                          lapack_int ldb) {
  return lapacke::SpsvWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_cspsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, lapack_complex_float* ap,
                                     lapack_int* ipiv, lapack_complex_float* b,
                                     lapack_int ldb) {
  return lapacke::Spsv<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_csptri_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_float* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_float* work) {
  return lapacke::SptriWork<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(work), nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_csptri(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_float* ap,
                                      const lapack_int* ipiv) {
  return lapacke::Sptri<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_cspcon_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_float* ap,
                                           const lapack_int* ipiv, float anorm,
                                           float* rcond,
                                           lapack_complex_float* work) {
  return lapacke::SpconWork<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, anorm, rcond, hwyblas::lapack::As<hwyblas::c32>(work), nullptr,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cspcon(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_float* ap,
                                      const lapack_int* ipiv, float anorm,
                                      float* rcond) {
  return lapacke::Spcon<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_csprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, const lapack_complex_float* afp,
    const lapack_int* ipiv, const lapack_complex_float* b, lapack_int ldb,
    lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::SprfsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_csprfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, const lapack_complex_float* afp,
    const lapack_int* ipiv, const lapack_complex_float* b, lapack_int ldb,
    lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Sprfs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cspsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, lapack_complex_float* afp, lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::SpsvxWork<hwyblas::c32>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_cspsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, lapack_complex_float* afp, lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr) {
  return lapacke::Spsvx<hwyblas::c32>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_chptrf_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_float* ap,
                                           lapack_int* ipiv) {
  return lapacke::HptrfWork<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chptrf(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_float* ap,
                                      lapack_int* ipiv) {
  return lapacke::Hptrf<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const lapack_complex_float* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_float* b,
                                           lapack_int ldb) {
  return lapacke::HptrsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_chptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const lapack_complex_float* ap,
                                      const lapack_int* ipiv,
                                      lapack_complex_float* b, lapack_int ldb) {
  return lapacke::Hptrs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_chpsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          lapack_complex_float* ap,
                                          lapack_int* ipiv,
                                          lapack_complex_float* b,
                                          lapack_int ldb) {
  return lapacke::HpsvWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_chpsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, lapack_complex_float* ap,
                                     lapack_int* ipiv, lapack_complex_float* b,
                                     lapack_int ldb) {
  return lapacke::Hpsv<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_chptri_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_float* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_float* work) {
  return lapacke::HptriWork<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(work), nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_chptri(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_float* ap,
                                      const lapack_int* ipiv) {
  return lapacke::Hptri<hwyblas::c32>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c32>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chpcon_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_float* ap,
                                           const lapack_int* ipiv, float anorm,
                                           float* rcond,
                                           lapack_complex_float* work) {
  return lapacke::HpconWork<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, anorm, rcond, hwyblas::lapack::As<hwyblas::c32>(work), nullptr,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_chpcon(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_float* ap,
                                      const lapack_int* ipiv, float anorm,
                                      float* rcond) {
  return lapacke::Hpcon<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_chprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, const lapack_complex_float* afp,
    const lapack_int* ipiv, const lapack_complex_float* b, lapack_int ldb,
    lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::HprfsWork<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_chprfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, const lapack_complex_float* afp,
    const lapack_int* ipiv, const lapack_complex_float* b, lapack_int ldb,
    lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Hprfs<hwyblas::c32>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_chpsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, lapack_complex_float* afp, lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::HpsvxWork<hwyblas::c32>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_chpsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_float* ap, lapack_complex_float* afp, lapack_int* ipiv,
    const lapack_complex_float* b, lapack_int ldb, lapack_complex_float* x,
    lapack_int ldx, float* rcond, float* ferr, float* berr) {
  return lapacke::Hpsvx<hwyblas::c32>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c32>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_cppequ_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_float* ap,
                                           float* s, float* scond,
                                           float* amax) {
  return lapacke::PpequWork<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_cppequ(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_float* ap, float* s,
                                      float* scond, float* amax) {
  return lapacke::Ppequ<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_ctptri_work(int matrix_layout, char uplo,
                                           char diag, lapack_int n,
                                           lapack_complex_float* ap) {
  return lapacke::TptriWork<hwyblas::c32>(
      matrix_layout, uplo, diag, n, hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_ctptri(int matrix_layout, char uplo, char diag,
                                      lapack_int n, lapack_complex_float* ap) {
  return lapacke::Tptri<hwyblas::c32>(matrix_layout, uplo, diag, n,
                                      hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_ctptrs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int nrhs,
                                           const lapack_complex_float* ap,
                                           lapack_complex_float* b,
                                           lapack_int ldb) {
  return lapacke::TptrsWork<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_ctptrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const lapack_complex_float* ap,
                                      lapack_complex_float* b, lapack_int ldb) {
  return lapacke::Tptrs<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_ctpcon_work(int matrix_layout, char norm,
                                           char uplo, char diag, lapack_int n,
                                           const lapack_complex_float* ap,
                                           float* rcond,
                                           lapack_complex_float* work,
                                           float* rwork) {
  return lapacke::TpconWork<hwyblas::c32>(
      matrix_layout, norm, uplo, diag, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      rcond, hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ctpcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n,
                                      const lapack_complex_float* ap,
                                      float* rcond) {
  return lapacke::Tpcon<hwyblas::c32>(
      matrix_layout, norm, uplo, diag, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      rcond);
}

HWYBLAS_API lapack_int LAPACKE_ctprfs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int nrhs, const lapack_complex_float* ap,
    const lapack_complex_float* b, lapack_int ldb,
    const lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr,
    lapack_complex_float* work, float* rwork) {
  return lapacke::TprfsWork<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(x)),
      ldx, ferr, berr, hwyblas::lapack::As<hwyblas::c32>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ctprfs(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int nrhs, const lapack_complex_float* ap,
    const lapack_complex_float* b, lapack_int ldb,
    const lapack_complex_float* x, lapack_int ldx, float* ferr, float* berr) {
  return lapacke::Tprfs<hwyblas::c32>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(x)),
      ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_ctpttr_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_float* ap,
                                           lapack_complex_float* a,
                                           lapack_int lda) {
  return lapacke::TpttrWork<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(a), lda);
}

HWYBLAS_API lapack_int LAPACKE_ctpttr(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_float* ap,
                                      lapack_complex_float* a, lapack_int lda) {
  return lapacke::Tpttr<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(ap)),
      hwyblas::lapack::As<hwyblas::c32>(a), lda);
}

HWYBLAS_API lapack_int LAPACKE_ctrttp_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_float* a,
                                           lapack_int lda,
                                           lapack_complex_float* ap) {
  return lapacke::TrttpWork<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(a)),
      lda, hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_ctrttp(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_float* a,
                                      lapack_int lda,
                                      lapack_complex_float* ap) {
  return lapacke::Trttp<hwyblas::c32>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c32>(const_cast<lapack_complex_float*>(a)),
      lda, hwyblas::lapack::As<hwyblas::c32>(ap));
}

HWYBLAS_API lapack_int LAPACKE_zpptrf_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_double* ap) {
  return lapacke::PptrfWork<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_zpptrf(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_double* ap) {
  return lapacke::Pptrf<hwyblas::c64>(matrix_layout, uplo, n,
                                      hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_zpptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const lapack_complex_double* ap,
                                           lapack_complex_double* b,
                                           lapack_int ldb) {
  return lapacke::PptrsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zpptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const lapack_complex_double* ap,
                                      lapack_complex_double* b,
                                      lapack_int ldb) {
  return lapacke::Pptrs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zppsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          lapack_complex_double* ap,
                                          lapack_complex_double* b,
                                          lapack_int ldb) {
  return lapacke::PpsvWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap),
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zppsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, lapack_complex_double* ap,
                                     lapack_complex_double* b, lapack_int ldb) {
  return lapacke::Ppsv<hwyblas::c64>(matrix_layout, uplo, n, nrhs,
                                     hwyblas::lapack::As<hwyblas::c64>(ap),
                                     hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zpptri_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_double* ap) {
  return lapacke::PptriWork<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_zpptri(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_double* ap) {
  return lapacke::Pptri<hwyblas::c64>(matrix_layout, uplo, n,
                                      hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_zppcon_work(
    int matrix_layout, char uplo, lapack_int n, const lapack_complex_double* ap,
    double anorm, double* rcond, lapack_complex_double* work, double* rwork) {
  return lapacke::PpconWork<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      anorm, rcond, hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zppcon(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_double* ap,
                                      double anorm, double* rcond) {
  return lapacke::Ppcon<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zpprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, const lapack_complex_double* afp,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr, lapack_complex_double* work,
    double* rwork) {
  return lapacke::PprfsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afp)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zpprfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, const lapack_complex_double* afp,
    const lapack_complex_double* b, lapack_int ldb, lapack_complex_double* x,
    lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Pprfs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afp)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zppsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    lapack_complex_double* ap, lapack_complex_double* afp, char* equed,
    double* s, lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, lapack_complex_double* work, double* rwork) {
  return lapacke::PpsvxWork<hwyblas::c64>(
      matrix_layout, fact, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap),
      hwyblas::lapack::As<hwyblas::c64>(afp), equed, s,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb,
      hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zppsvx(int matrix_layout, char fact, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      lapack_complex_double* ap,
                                      lapack_complex_double* afp, char* equed,
                                      double* s, lapack_complex_double* b,
                                      lapack_int ldb, lapack_complex_double* x,
                                      lapack_int ldx, double* rcond,
                                      double* ferr, double* berr) {
  return lapacke::Ppsvx<hwyblas::c64>(
      matrix_layout, fact, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap),
      hwyblas::lapack::As<hwyblas::c64>(afp), equed, s,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb,
      hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zsptrf_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_double* ap,
                                           lapack_int* ipiv) {
  return lapacke::SptrfWork<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsptrf(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_double* ap,
                                      lapack_int* ipiv) {
  return lapacke::Sptrf<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const lapack_complex_double* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_double* b,
                                           lapack_int ldb) {
  return lapacke::SptrsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const lapack_complex_double* ap,
                                      const lapack_int* ipiv,
                                      lapack_complex_double* b,
                                      lapack_int ldb) {
  return lapacke::Sptrs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zspsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          lapack_complex_double* ap,
                                          lapack_int* ipiv,
                                          lapack_complex_double* b,
                                          lapack_int ldb) {
  return lapacke::SpsvWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zspsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, lapack_complex_double* ap,
                                     lapack_int* ipiv, lapack_complex_double* b,
                                     lapack_int ldb) {
  return lapacke::Spsv<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsptri_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_double* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_double* work) {
  return lapacke::SptriWork<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(work), nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zsptri(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_double* ap,
                                      const lapack_int* ipiv) {
  return lapacke::Sptri<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zspcon_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_double* ap,
                                           const lapack_int* ipiv, double anorm,
                                           double* rcond,
                                           lapack_complex_double* work) {
  return lapacke::SpconWork<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, anorm, rcond, hwyblas::lapack::As<hwyblas::c64>(work), nullptr,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zspcon(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_double* ap,
                                      const lapack_int* ipiv, double anorm,
                                      double* rcond) {
  return lapacke::Spcon<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zsprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, const lapack_complex_double* afp,
    const lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* ferr, double* berr,
    lapack_complex_double* work, double* rwork) {
  return lapacke::SprfsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zsprfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, const lapack_complex_double* afp,
    const lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Sprfs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zspsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, lapack_complex_double* afp,
    lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, lapack_complex_double* work, double* rwork) {
  return lapacke::SpsvxWork<hwyblas::c64>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zspsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, lapack_complex_double* afp,
    lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr) {
  return lapacke::Spsvx<hwyblas::c64>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zhptrf_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_double* ap,
                                           lapack_int* ipiv) {
  return lapacke::HptrfWork<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhptrf(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_double* ap,
                                      lapack_int* ipiv) {
  return lapacke::Hptrf<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhptrs_work(int matrix_layout, char uplo,
                                           lapack_int n, lapack_int nrhs,
                                           const lapack_complex_double* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_double* b,
                                           lapack_int ldb) {
  return lapacke::HptrsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhptrs(int matrix_layout, char uplo,
                                      lapack_int n, lapack_int nrhs,
                                      const lapack_complex_double* ap,
                                      const lapack_int* ipiv,
                                      lapack_complex_double* b,
                                      lapack_int ldb) {
  return lapacke::Hptrs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhpsv_work(int matrix_layout, char uplo,
                                          lapack_int n, lapack_int nrhs,
                                          lapack_complex_double* ap,
                                          lapack_int* ipiv,
                                          lapack_complex_double* b,
                                          lapack_int ldb) {
  return lapacke::HpsvWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhpsv(int matrix_layout, char uplo, lapack_int n,
                                     lapack_int nrhs, lapack_complex_double* ap,
                                     lapack_int* ipiv, lapack_complex_double* b,
                                     lapack_int ldb) {
  return lapacke::Hpsv<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhptri_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           lapack_complex_double* ap,
                                           const lapack_int* ipiv,
                                           lapack_complex_double* work) {
  return lapacke::HptriWork<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(work), nullptr, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zhptri(int matrix_layout, char uplo,
                                      lapack_int n, lapack_complex_double* ap,
                                      const lapack_int* ipiv) {
  return lapacke::Hptri<hwyblas::c64>(
      matrix_layout, uplo, n, hwyblas::lapack::As<hwyblas::c64>(ap), ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhpcon_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_double* ap,
                                           const lapack_int* ipiv, double anorm,
                                           double* rcond,
                                           lapack_complex_double* work) {
  return lapacke::HpconWork<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, anorm, rcond, hwyblas::lapack::As<hwyblas::c64>(work), nullptr,
      nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zhpcon(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_double* ap,
                                      const lapack_int* ipiv, double anorm,
                                      double* rcond) {
  return lapacke::Hpcon<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zhprfs_work(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, const lapack_complex_double* afp,
    const lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* ferr, double* berr,
    lapack_complex_double* work, double* rwork) {
  return lapacke::HprfsWork<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zhprfs(
    int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, const lapack_complex_double* afp,
    const lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* ferr, double* berr) {
  return lapacke::Hprfs<hwyblas::c64>(
      matrix_layout, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(
          const_cast<lapack_complex_double*>(afp)),
      ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zhpsvx_work(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, lapack_complex_double* afp,
    lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr, lapack_complex_double* work, double* rwork) {
  return lapacke::HpsvxWork<hwyblas::c64>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr,
      hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_zhpsvx(
    int matrix_layout, char fact, char uplo, lapack_int n, lapack_int nrhs,
    const lapack_complex_double* ap, lapack_complex_double* afp,
    lapack_int* ipiv, const lapack_complex_double* b, lapack_int ldb,
    lapack_complex_double* x, lapack_int ldx, double* rcond, double* ferr,
    double* berr) {
  return lapacke::Hpsvx<hwyblas::c64>(
      matrix_layout, fact, uplo, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(afp), ipiv,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb, hwyblas::lapack::As<hwyblas::c64>(x), ldx, rcond, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_zppequ_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_double* ap,
                                           double* s, double* scond,
                                           double* amax) {
  return lapacke::PpequWork<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_zppequ(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_double* ap,
                                      double* s, double* scond, double* amax) {
  return lapacke::Ppequ<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      s, scond, amax);
}

HWYBLAS_API lapack_int LAPACKE_ztptri_work(int matrix_layout, char uplo,
                                           char diag, lapack_int n,
                                           lapack_complex_double* ap) {
  return lapacke::TptriWork<hwyblas::c64>(
      matrix_layout, uplo, diag, n, hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_ztptri(int matrix_layout, char uplo, char diag,
                                      lapack_int n, lapack_complex_double* ap) {
  return lapacke::Tptri<hwyblas::c64>(matrix_layout, uplo, diag, n,
                                      hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_ztptrs_work(int matrix_layout, char uplo,
                                           char trans, char diag, lapack_int n,
                                           lapack_int nrhs,
                                           const lapack_complex_double* ap,
                                           lapack_complex_double* b,
                                           lapack_int ldb) {
  return lapacke::TptrsWork<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_ztptrs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const lapack_complex_double* ap,
                                      lapack_complex_double* b,
                                      lapack_int ldb) {
  return lapacke::Tptrs<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(b), ldb);
}

HWYBLAS_API lapack_int LAPACKE_ztpcon_work(int matrix_layout, char norm,
                                           char uplo, char diag, lapack_int n,
                                           const lapack_complex_double* ap,
                                           double* rcond,
                                           lapack_complex_double* work,
                                           double* rwork) {
  return lapacke::TpconWork<hwyblas::c64>(
      matrix_layout, norm, uplo, diag, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      rcond, hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ztpcon(int matrix_layout, char norm, char uplo,
                                      char diag, lapack_int n,
                                      const lapack_complex_double* ap,
                                      double* rcond) {
  return lapacke::Tpcon<hwyblas::c64>(
      matrix_layout, norm, uplo, diag, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      rcond);
}

HWYBLAS_API lapack_int LAPACKE_ztprfs_work(
    int matrix_layout, char uplo, char trans, char diag, lapack_int n,
    lapack_int nrhs, const lapack_complex_double* ap,
    const lapack_complex_double* b, lapack_int ldb,
    const lapack_complex_double* x, lapack_int ldx, double* ferr, double* berr,
    lapack_complex_double* work, double* rwork) {
  return lapacke::TprfsWork<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(x)),
      ldx, ferr, berr, hwyblas::lapack::As<hwyblas::c64>(work), rwork, nullptr);
}

HWYBLAS_API lapack_int LAPACKE_ztprfs(int matrix_layout, char uplo, char trans,
                                      char diag, lapack_int n, lapack_int nrhs,
                                      const lapack_complex_double* ap,
                                      const lapack_complex_double* b,
                                      lapack_int ldb,
                                      const lapack_complex_double* x,
                                      lapack_int ldx, double* ferr,
                                      double* berr) {
  return lapacke::Tprfs<hwyblas::c64>(
      matrix_layout, uplo, trans, diag, n, nrhs,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(b)),
      ldb,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(x)),
      ldx, ferr, berr);
}

HWYBLAS_API lapack_int LAPACKE_ztpttr_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_double* ap,
                                           lapack_complex_double* a,
                                           lapack_int lda) {
  return lapacke::TpttrWork<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(a), lda);
}

HWYBLAS_API lapack_int LAPACKE_ztpttr(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_double* ap,
                                      lapack_complex_double* a,
                                      lapack_int lda) {
  return lapacke::Tpttr<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(ap)),
      hwyblas::lapack::As<hwyblas::c64>(a), lda);
}

HWYBLAS_API lapack_int LAPACKE_ztrttp_work(int matrix_layout, char uplo,
                                           lapack_int n,
                                           const lapack_complex_double* a,
                                           lapack_int lda,
                                           lapack_complex_double* ap) {
  return lapacke::TrttpWork<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(a)),
      lda, hwyblas::lapack::As<hwyblas::c64>(ap));
}

HWYBLAS_API lapack_int LAPACKE_ztrttp(int matrix_layout, char uplo,
                                      lapack_int n,
                                      const lapack_complex_double* a,
                                      lapack_int lda,
                                      lapack_complex_double* ap) {
  return lapacke::Trttp<hwyblas::c64>(
      matrix_layout, uplo, n,
      hwyblas::lapack::As<hwyblas::c64>(const_cast<lapack_complex_double*>(a)),
      lda, hwyblas::lapack::As<hwyblas::c64>(ap));
}

}  // extern "C"
