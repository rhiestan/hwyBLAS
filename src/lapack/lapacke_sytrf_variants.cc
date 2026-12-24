// LAPACKE functions of the symmetric (Hermitian) indefinite variants: the
// factorizations with rook pivoting (xSYTRF_ROOK, xSYTRF_RK) and of Aasen
// (xSYTRF_AA), their solvers, condition estimators and inversions, and
// xSYTRI2, xSYTRI2X and xSYSWAPR (see lapacke.cc and lapacke_util.h). As the
// reference LAPACKE, there are none for xSYTRI_ROOK, xSYCON_ROOK, xSYCONVF
// and xHESV_ROOK.
//
// Derived from LAPACKE, Copyright (c) 2010, Intel Corp. (BSD license), and
// LAPACK, see LICENSE-LAPACK.
#include <string>

#include "hwyblas/lapacke.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"
#include "src/lapack/lapacke_util.h"

namespace hwyblas {
namespace lapacke {
namespace {

// "sytrs_3" or "hetrs_3" with the precision letter.
template <bool kHerm, typename T>
std::string SyHe(const char* rest) {
  return Name<T>((std::string(kHerm ? "he" : "sy") + rest).c_str());
}

// Calls he() for Hermitian matrices, else sy(). The argument makes the
// unused branch a template, so that he() is only compiled for complex T.
#define HWYBLAS_SY_OR_HE(he, sy) \
  do {                           \
    if constexpr (kHerm) {       \
      return he;                 \
    } else {                     \
      return sy;                 \
    }                            \
  } while (0)

template <bool kHerm, typename T>
lapack_int TrfRookWork(int matrix_layout, char uplo, lapack_int n, T* a,
                       lapack_int lda, lapack_int* ipiv, T* work,
                       lapack_int lwork) {
  return CallWork<T, 1>(
      matrix_layout, SyHe<kHerm, T>("trf_rook_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::HetrfRook(uplo, n, p[0], ld[0], ipiv, work, lwork),
            lapack::SytrfRook(uplo, n, p[0], ld[0], ipiv, work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int TrfRook(int matrix_layout, char uplo, lapack_int n, T* a,
                   lapack_int lda, lapack_int* ipiv) {
  const std::string name = SyHe<kHerm, T>("trf_rook");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return TrfRookWork<kHerm>(matrix_layout, uplo, n, a, lda, ipiv, work,
                              lwork);
  });
}

template <bool kHerm, typename T>
lapack_int TrfRkWork(int matrix_layout, char uplo, lapack_int n, T* a,
                     lapack_int lda, T* e, lapack_int* ipiv, T* work,
                     lapack_int lwork) {
  return CallWork<T, 1>(
      matrix_layout, SyHe<kHerm, T>("trf_rk_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::HetrfRk(uplo, n, p[0], ld[0], e, ipiv, work, lwork),
            lapack::SytrfRk(uplo, n, p[0], ld[0], e, ipiv, work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int TrfRk(int matrix_layout, char uplo, lapack_int n, T* a,
                 lapack_int lda, T* e, lapack_int* ipiv) {
  const std::string name = SyHe<kHerm, T>("trf_rk");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return TrfRkWork<kHerm>(matrix_layout, uplo, n, a, lda, e, ipiv, work,
                            lwork);
  });
}

template <bool kHerm, typename T>
lapack_int TrfAaWork(int matrix_layout, char uplo, lapack_int n, T* a,
                     lapack_int lda, lapack_int* ipiv, T* work,
                     lapack_int lwork) {
  return CallWork<T, 1>(
      matrix_layout, SyHe<kHerm, T>("trf_aa_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::HetrfAa(uplo, n, p[0], ld[0], ipiv, work, lwork),
            lapack::SytrfAa(uplo, n, p[0], ld[0], ipiv, work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int TrfAa(int matrix_layout, char uplo, lapack_int n, T* a,
                 lapack_int lda, lapack_int* ipiv) {
  const std::string name = SyHe<kHerm, T>("trf_aa");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
  }
  if (n == 0) {  // The query returns 0, which is rejected (complex).
    T work = T(0);
    return TrfAaWork<kHerm>(matrix_layout, uplo, n, a, lda, ipiv, &work, 1);
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return TrfAaWork<kHerm>(matrix_layout, uplo, n, a, lda, ipiv, work, lwork);
  });
}

template <bool kHerm, typename T>
lapack_int TrsRookWork(int matrix_layout, char uplo, lapack_int n,
                       lapack_int nrhs, const T* a, lapack_int lda,
                       const lapack_int* ipiv, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, SyHe<kHerm, T>("trs_rook_work"), false,
      {{Triangle(Input(a, n, n, lda, -6), uplo), {b, n, nrhs, ldb, -9}}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::HetrsRook(uplo, n, nrhs, p[0], ld[0], ipiv, p[1], ld[1]),
            lapack::SytrsRook(uplo, n, nrhs, p[0], ld[0], ipiv, p[1], ld[1]));
      });
}

template <bool kHerm, typename T>
lapack_int TrsRook(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                   const T* a, lapack_int lda, const lapack_int* ipiv, T* b,
                   lapack_int ldb) {
  const std::string name = SyHe<kHerm, T>("trs_rook");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
  }
  return TrsRookWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

template <bool kHerm, typename T>
lapack_int Trs3Work(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    const T* a, lapack_int lda, const T* e,
                    const lapack_int* ipiv, T* b, lapack_int ldb) {
  return CallWork<T, 2>(
      matrix_layout, SyHe<kHerm, T>("trs_3_work"), false,
      {{Triangle(Input(a, n, n, lda, -6), uplo), {b, n, nrhs, ldb, -10}}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::Hetrs3(uplo, n, nrhs, p[0], ld[0], e, ipiv, p[1], ld[1]),
            lapack::Sytrs3(uplo, n, nrhs, p[0], ld[0], e, ipiv, p[1], ld[1]));
      });
}

template <bool kHerm, typename T>
lapack_int Trs3(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                const T* a, lapack_int lda, const T* e, const lapack_int* ipiv,
                T* b, lapack_int ldb) {
  const std::string name = SyHe<kHerm, T>("trs_3");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -5;
    if (VectorNancheck(n, e, 1)) return -7;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -9;
  }
  return Trs3Work<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

template <bool kHerm, typename T>
lapack_int TrsAaWork(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const T* a, lapack_int lda,
                     const lapack_int* ipiv, T* b, lapack_int ldb, T* work,
                     lapack_int lwork) {
  return CallWork<T, 2>(
      matrix_layout, SyHe<kHerm, T>("trs_aa_work"), lwork == -1,
      {{Triangle(Input(a, n, n, lda, -6), uplo), {b, n, nrhs, ldb, -9}}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(lapack::HetrsAa(uplo, n, nrhs, p[0], ld[0], ipiv, p[1],
                                         ld[1], work, lwork),
                         lapack::SytrsAa(uplo, n, nrhs, p[0], ld[0], ipiv, p[1],
                                         ld[1], work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int TrsAa(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                 const T* a, lapack_int lda, const lapack_int* ipiv, T* b,
                 lapack_int ldb) {
  const std::string name = SyHe<kHerm, T>("trs_aa");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
  }
  // For N = 0 the complex routines' workspace queries return less than
  // they accept (here 3*N-2).
  if (n == 0) {
    T work = T(0);
    return TrsAaWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                            &work, 1);
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return TrsAaWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                            work, lwork);
  });
}

template <bool kHerm, typename T>
lapack_int Con3Work(int matrix_layout, char uplo, lapack_int n, const T* a,
                    lapack_int lda, const T* e, const lapack_int* ipiv,
                    RealT<T> anorm, RealT<T>* rcond, T* work,
                    lapack_int* iwork) {
  return CallWork<T, 1>(matrix_layout, SyHe<kHerm, T>("con_3_work"), false,
                        {{Triangle(Input(a, n, n, lda, -5), uplo)}},
                        [&](auto& p, auto& ld) -> lapack_int {
                          HWYBLAS_SY_OR_HE(
                              lapack::Hecon3(uplo, n, p[0], ld[0], e, ipiv,
                                             anorm, rcond, work, iwork),
                              lapack::Sycon3(uplo, n, p[0], ld[0], e, ipiv,
                                             anorm, rcond, work, iwork));
                        });
}

template <bool kHerm, typename T>
lapack_int Con3(int matrix_layout, char uplo, lapack_int n, const T* a,
                lapack_int lda, const T* e, const lapack_int* ipiv,
                RealT<T> anorm, RealT<T>* rcond) {
  const std::string name = SyHe<kHerm, T>("con_3");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
    if (VectorNancheck(n - 1, e + (lapack::Lsame(uplo, 'U') ? 1 : 0), 1))
      return -6;
    if (VectorNancheck(1, &anorm, 1)) return -8;
  }
  return WithWork<T>(name, 2 * n, n, 2 * n, 0,
                     [&](T* work, RealT<T>*, lapack_int* iwork) {
                       return Con3Work<kHerm>(matrix_layout, uplo, n, a, lda, e,
                                              ipiv, anorm, rcond, work, iwork);
                     });
}

template <bool kHerm, typename T>
lapack_int Tri3Work(int matrix_layout, char uplo, lapack_int n, T* a,
                    lapack_int lda, const T* e, const lapack_int* ipiv, T* work,
                    lapack_int lwork) {
  return CallWork<T, 1>(
      matrix_layout, SyHe<kHerm, T>("tri_3_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::Hetri3(uplo, n, p[0], ld[0], e, ipiv, work, lwork),
            lapack::Sytri3(uplo, n, p[0], ld[0], e, ipiv, work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int Tri3(int matrix_layout, char uplo, lapack_int n, T* a,
                lapack_int lda, const T* e, const lapack_int* ipiv) {
  const std::string name = SyHe<kHerm, T>("tri_3");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
    if (VectorNancheck(n - 1, e + (lapack::Lsame(uplo, 'U') ? 1 : 0), 1))
      return -6;
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return Tri3Work<kHerm>(matrix_layout, uplo, n, a, lda, e, ipiv, work,
                           lwork);
  });
}

template <bool kHerm, typename T>
lapack_int Tri2Work(int matrix_layout, char uplo, lapack_int n, T* a,
                    lapack_int lda, const lapack_int* ipiv, T* work,
                    lapack_int lwork) {
  return CallWork<T, 1>(
      matrix_layout, SyHe<kHerm, T>("tri2_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(
            lapack::Hetri2(uplo, n, p[0], ld[0], ipiv, work, lwork),
            lapack::Sytri2(uplo, n, p[0], ld[0], ipiv, work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int Tri2(int matrix_layout, char uplo, lapack_int n, T* a,
                lapack_int lda, const lapack_int* ipiv) {
  const std::string name = SyHe<kHerm, T>("tri2");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return Tri2Work<kHerm>(matrix_layout, uplo, n, a, lda, ipiv, work, lwork);
  });
}

template <bool kHerm, typename T>
lapack_int Tri2xWork(int matrix_layout, char uplo, lapack_int n, T* a,
                     lapack_int lda, const lapack_int* ipiv, T* work,
                     lapack_int nb) {
  return CallWork<T, 1>(
      matrix_layout, SyHe<kHerm, T>("tri2x_work"), false,
      {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(lapack::Hetri2x(uplo, n, p[0], ld[0], ipiv, work, nb),
                         lapack::Sytri2x(uplo, n, p[0], ld[0], ipiv, work, nb));
      });
}

template <bool kHerm, typename T>
lapack_int Tri2x(int matrix_layout, char uplo, lapack_int n, T* a,
                 lapack_int lda, const lapack_int* ipiv, lapack_int nb) {
  const std::string name = SyHe<kHerm, T>("tri2x");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
  }
  // The reference allocates N+NB+1 elements; the routine uses (N+NB+1)*(NB+3).
  const size_t m = static_cast<size_t>(std::max<lapack_int>(0, n)) +
                   std::max<lapack_int>(0, nb);
  return WithWorkArray<T>(
      name, (m + 1) * (std::max<lapack_int>(0, nb) + 3), [&](T* work) {
        return Tri2xWork<kHerm>(matrix_layout, uplo, n, a, lda, ipiv, work, nb);
      });
}

template <bool kHerm, typename T>
lapack_int SwaprWork(int matrix_layout, char uplo, lapack_int n, T* a,
                     lapack_int lda, lapack_int i1, lapack_int i2) {
  return CallWork<T, 1>(matrix_layout, SyHe<kHerm, T>("swapr_work"), false,
                        {{Triangle<T>({a, n, n, lda, -5}, uplo)}},
                        [&](auto& p, auto& ld) -> lapack_int {
                          if constexpr (kHerm) {
                            lapack::Heswapr(uplo, n, p[0], ld[0], i1, i2);
                          } else {
                            lapack::Syswapr(uplo, n, p[0], ld[0], i1, i2);
                          }
                          return 0;
                        });
}

template <bool kHerm, typename T>
lapack_int Swapr(int matrix_layout, char uplo, lapack_int n, T* a,
                 lapack_int lda, lapack_int i1, lapack_int i2) {
  const std::string name = SyHe<kHerm, T>("swapr");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck() && PoNancheck(matrix_layout, uplo, n, a, lda)) return -4;
  return SwaprWork<kHerm>(matrix_layout, uplo, n, a, lda, i1, i2);
}

template <bool kHerm, typename T>
lapack_int SvRookWork(int matrix_layout, char uplo, lapack_int n,
                      lapack_int nrhs, T* a, lapack_int lda, lapack_int* ipiv,
                      T* b, lapack_int ldb, T* work, lapack_int lwork) {
  return CallWork<T, 2>(
      matrix_layout, SyHe<kHerm, T>("sv_rook_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -6}, uplo), {b, n, nrhs, ldb, -9}}},
      [&](auto& p, auto& ld) -> lapack_int {
        return lapack::SysvRook(uplo, n, nrhs, p[0], ld[0], ipiv, p[1], ld[1],
                                work, lwork);
      });
}

template <bool kHerm, typename T>
lapack_int SvRook(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                  T* a, lapack_int lda, lapack_int* ipiv, T* b,
                  lapack_int ldb) {
  const std::string name = SyHe<kHerm, T>("sv_rook");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return SvRookWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                             work, lwork);
  });
}

template <bool kHerm, typename T>
lapack_int SvRkWork(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    T* a, lapack_int lda, T* e, lapack_int* ipiv, T* b,
                    lapack_int ldb, T* work, lapack_int lwork) {
  return CallWork<T, 2>(
      matrix_layout, SyHe<kHerm, T>("sv_rk_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -6}, uplo), {b, n, nrhs, ldb, -10}}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(lapack::HesvRk(uplo, n, nrhs, p[0], ld[0], e, ipiv,
                                        p[1], ld[1], work, lwork),
                         lapack::SysvRk(uplo, n, nrhs, p[0], ld[0], e, ipiv,
                                        p[1], ld[1], work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int SvRk(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                T* a, lapack_int lda, T* e, lapack_int* ipiv, T* b,
                lapack_int ldb) {
  const std::string name = SyHe<kHerm, T>("sv_rk");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -9;
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return SvRkWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                           ldb, work, lwork);
  });
}

template <bool kHerm, typename T>
lapack_int SvAaWork(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    T* a, lapack_int lda, lapack_int* ipiv, T* b,
                    lapack_int ldb, T* work, lapack_int lwork) {
  return CallWork<T, 2>(
      matrix_layout, SyHe<kHerm, T>("sv_aa_work"), lwork == -1,
      {{Triangle<T>({a, n, n, lda, -6}, uplo), {b, n, nrhs, ldb, -9}}},
      [&](auto& p, auto& ld) -> lapack_int {
        HWYBLAS_SY_OR_HE(lapack::HesvAa(uplo, n, nrhs, p[0], ld[0], ipiv, p[1],
                                        ld[1], work, lwork),
                         lapack::SysvAa(uplo, n, nrhs, p[0], ld[0], ipiv, p[1],
                                        ld[1], work, lwork));
      });
}

template <bool kHerm, typename T>
lapack_int SvAa(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                T* a, lapack_int lda, lapack_int* ipiv, T* b, lapack_int ldb) {
  const std::string name = SyHe<kHerm, T>("sv_aa");
  if (!ValidLayout(matrix_layout)) {
    Xerbla(name, -1);
    return -1;
  }
  if (NanCheck()) {
    if (PoNancheck(matrix_layout, uplo, n, a, lda)) return -5;
    if (GeNancheck(matrix_layout, n, nrhs, b, ldb)) return -8;
  }
  if (n == 0) {  // xSYSV_AA passes the query's 0 on to xSYTRF_AA (complex).
    T work = T(0);
    return SvAaWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                           &work, 1);
  }
  return WithWorkspace<T>(name, [&](T* work, lapack_int lwork) {
    return SvAaWork<kHerm>(matrix_layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                           work, lwork);
  });
}

#undef HWYBLAS_SY_OR_HE

}  // namespace
}  // namespace lapacke
}  // namespace hwyblas

namespace lapacke = hwyblas::lapacke;
using hwyblas::c32;
using hwyblas::c64;

extern "C" {

HWYBLAS_API lapack_int LAPACKE_ssytrf_rook(int layout, char uplo, lapack_int n,
                                           float* a, lapack_int lda,
                                           lapack_int* ipiv) {
  return lapacke::TrfRook<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssytrf_rook_work(int layout, char uplo,
                                                lapack_int n, float* a,
                                                lapack_int lda,
                                                lapack_int* ipiv, float* work,
                                                lapack_int lwork) {
  return lapacke::TrfRookWork<false>(layout, uplo, n, a, lda, ipiv, work,
                                     lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssytrf_rk(int layout, char uplo, lapack_int n,
                                         float* a, lapack_int lda, float* e,
                                         lapack_int* ipiv) {
  return lapacke::TrfRk<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssytrf_rk_work(int layout, char uplo,
                                              lapack_int n, float* a,
                                              lapack_int lda, float* e,
                                              lapack_int* ipiv, float* work,
                                              lapack_int lwork) {
  return lapacke::TrfRkWork<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                   lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssytrf_aa(int layout, char uplo, lapack_int n,
                                         float* a, lapack_int lda,
                                         lapack_int* ipiv) {
  return lapacke::TrfAa<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssytrf_aa_work(int layout, char uplo,
                                              lapack_int n, float* a,
                                              lapack_int lda, lapack_int* ipiv,
                                              float* work, lapack_int lwork) {
  return lapacke::TrfAaWork<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssytrs_rook(int layout, char uplo, lapack_int n,
                                           lapack_int nrhs, const float* a,
                                           lapack_int lda,
                                           const lapack_int* ipiv, float* b,
                                           lapack_int ldb) {
  return lapacke::TrsRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssytrs_rook_work(int layout, char uplo,
                                                lapack_int n, lapack_int nrhs,
                                                const float* a, lapack_int lda,
                                                const lapack_int* ipiv,
                                                float* b, lapack_int ldb) {
  return lapacke::TrsRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b,
                                     ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssytrs_3(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, const float* a,
                                        lapack_int lda, const float* e,
                                        const lapack_int* ipiv, float* b,
                                        lapack_int ldb) {
  return lapacke::Trs3<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssytrs_3_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             const float* a, lapack_int lda,
                                             const float* e,
                                             const lapack_int* ipiv, float* b,
                                             lapack_int ldb) {
  return lapacke::Trs3Work<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssytrs_aa(int layout, char uplo, lapack_int n,
                                         lapack_int nrhs, const float* a,
                                         lapack_int lda, const lapack_int* ipiv,
                                         float* b, lapack_int ldb) {
  return lapacke::TrsAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssytrs_aa_work(int layout, char uplo,
                                              lapack_int n, lapack_int nrhs,
                                              const float* a, lapack_int lda,
                                              const lapack_int* ipiv, float* b,
                                              lapack_int ldb, float* work,
                                              lapack_int lwork) {
  return lapacke::TrsAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                   work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssycon_3(int layout, char uplo, lapack_int n,
                                        const float* a, lapack_int lda,
                                        const float* e, const lapack_int* ipiv,
                                        float anorm, float* rcond) {
  return lapacke::Con3<false>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_ssycon_3_work(int layout, char uplo,
                                             lapack_int n, const float* a,
                                             lapack_int lda, const float* e,
                                             const lapack_int* ipiv,
                                             float anorm, float* rcond,
                                             float* work, lapack_int* iwork) {
  return lapacke::Con3Work<false>(layout, uplo, n, a, lda, e, ipiv, anorm,
                                  rcond, work, iwork);
}

HWYBLAS_API lapack_int LAPACKE_ssytri_3(int layout, char uplo, lapack_int n,
                                        float* a, lapack_int lda,
                                        const float* e,
                                        const lapack_int* ipiv) {
  return lapacke::Tri3<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssytri_3_work(int layout, char uplo,
                                             lapack_int n, float* a,
                                             lapack_int lda, const float* e,
                                             const lapack_int* ipiv,
                                             float* work, lapack_int lwork) {
  return lapacke::Tri3Work<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                  lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssytri2(int layout, char uplo, lapack_int n,
                                       float* a, lapack_int lda,
                                       const lapack_int* ipiv) {
  return lapacke::Tri2<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_ssytri2_work(int layout, char uplo, lapack_int n,
                                            float* a, lapack_int lda,
                                            const lapack_int* ipiv, float* work,
                                            lapack_int lwork) {
  return lapacke::Tri2Work<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssytri2x(int layout, char uplo, lapack_int n,
                                        float* a, lapack_int lda,
                                        const lapack_int* ipiv, lapack_int nb) {
  return lapacke::Tri2x<false>(layout, uplo, n, a, lda, ipiv, nb);
}

HWYBLAS_API lapack_int LAPACKE_ssytri2x_work(int layout, char uplo,
                                             lapack_int n, float* a,
                                             lapack_int lda,
                                             const lapack_int* ipiv,
                                             float* work, lapack_int nb) {
  return lapacke::Tri2xWork<false>(layout, uplo, n, a, lda, ipiv, work, nb);
}

HWYBLAS_API lapack_int LAPACKE_ssyswapr(int layout, char uplo, lapack_int n,
                                        float* a, lapack_int lda, lapack_int i1,
                                        lapack_int i2) {
  return lapacke::Swapr<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_ssyswapr_work(int layout, char uplo,
                                             lapack_int n, float* a,
                                             lapack_int lda, lapack_int i1,
                                             lapack_int i2) {
  return lapacke::SwaprWork<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_ssysv_rook(int layout, char uplo, lapack_int n,
                                          lapack_int nrhs, float* a,
                                          lapack_int lda, lapack_int* ipiv,
                                          float* b, lapack_int ldb) {
  return lapacke::SvRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssysv_rook_work(int layout, char uplo,
                                               lapack_int n, lapack_int nrhs,
                                               float* a, lapack_int lda,
                                               lapack_int* ipiv, float* b,
                                               lapack_int ldb, float* work,
                                               lapack_int lwork) {
  return lapacke::SvRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                    work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssysv_rk(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, float* a,
                                        lapack_int lda, float* e,
                                        lapack_int* ipiv, float* b,
                                        lapack_int ldb) {
  return lapacke::SvRk<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssysv_rk_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             float* a, lapack_int lda, float* e,
                                             lapack_int* ipiv, float* b,
                                             lapack_int ldb, float* work,
                                             lapack_int lwork) {
  return lapacke::SvRkWork<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_ssysv_aa(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, float* a,
                                        lapack_int lda, lapack_int* ipiv,
                                        float* b, lapack_int ldb) {
  return lapacke::SvAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_ssysv_aa_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             float* a, lapack_int lda,
                                             lapack_int* ipiv, float* b,
                                             lapack_int ldb, float* work,
                                             lapack_int lwork) {
  return lapacke::SvAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                  work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytrf_rook(int layout, char uplo, lapack_int n,
                                           double* a, lapack_int lda,
                                           lapack_int* ipiv) {
  return lapacke::TrfRook<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsytrf_rook_work(int layout, char uplo,
                                                lapack_int n, double* a,
                                                lapack_int lda,
                                                lapack_int* ipiv, double* work,
                                                lapack_int lwork) {
  return lapacke::TrfRookWork<false>(layout, uplo, n, a, lda, ipiv, work,
                                     lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytrf_rk(int layout, char uplo, lapack_int n,
                                         double* a, lapack_int lda, double* e,
                                         lapack_int* ipiv) {
  return lapacke::TrfRk<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsytrf_rk_work(int layout, char uplo,
                                              lapack_int n, double* a,
                                              lapack_int lda, double* e,
                                              lapack_int* ipiv, double* work,
                                              lapack_int lwork) {
  return lapacke::TrfRkWork<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                   lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytrf_aa(int layout, char uplo, lapack_int n,
                                         double* a, lapack_int lda,
                                         lapack_int* ipiv) {
  return lapacke::TrfAa<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsytrf_aa_work(int layout, char uplo,
                                              lapack_int n, double* a,
                                              lapack_int lda, lapack_int* ipiv,
                                              double* work, lapack_int lwork) {
  return lapacke::TrfAaWork<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytrs_rook(int layout, char uplo, lapack_int n,
                                           lapack_int nrhs, const double* a,
                                           lapack_int lda,
                                           const lapack_int* ipiv, double* b,
                                           lapack_int ldb) {
  return lapacke::TrsRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsytrs_rook_work(int layout, char uplo,
                                                lapack_int n, lapack_int nrhs,
                                                const double* a, lapack_int lda,
                                                const lapack_int* ipiv,
                                                double* b, lapack_int ldb) {
  return lapacke::TrsRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b,
                                     ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsytrs_3(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, const double* a,
                                        lapack_int lda, const double* e,
                                        const lapack_int* ipiv, double* b,
                                        lapack_int ldb) {
  return lapacke::Trs3<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsytrs_3_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             const double* a, lapack_int lda,
                                             const double* e,
                                             const lapack_int* ipiv, double* b,
                                             lapack_int ldb) {
  return lapacke::Trs3Work<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsytrs_aa(int layout, char uplo, lapack_int n,
                                         lapack_int nrhs, const double* a,
                                         lapack_int lda, const lapack_int* ipiv,
                                         double* b, lapack_int ldb) {
  return lapacke::TrsAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsytrs_aa_work(int layout, char uplo,
                                              lapack_int n, lapack_int nrhs,
                                              const double* a, lapack_int lda,
                                              const lapack_int* ipiv, double* b,
                                              lapack_int ldb, double* work,
                                              lapack_int lwork) {
  return lapacke::TrsAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                   work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsycon_3(int layout, char uplo, lapack_int n,
                                        const double* a, lapack_int lda,
                                        const double* e, const lapack_int* ipiv,
                                        double anorm, double* rcond) {
  return lapacke::Con3<false>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_dsycon_3_work(int layout, char uplo,
                                             lapack_int n, const double* a,
                                             lapack_int lda, const double* e,
                                             const lapack_int* ipiv,
                                             double anorm, double* rcond,
                                             double* work, lapack_int* iwork) {
  return lapacke::Con3Work<false>(layout, uplo, n, a, lda, e, ipiv, anorm,
                                  rcond, work, iwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytri_3(int layout, char uplo, lapack_int n,
                                        double* a, lapack_int lda,
                                        const double* e,
                                        const lapack_int* ipiv) {
  return lapacke::Tri3<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsytri_3_work(int layout, char uplo,
                                             lapack_int n, double* a,
                                             lapack_int lda, const double* e,
                                             const lapack_int* ipiv,
                                             double* work, lapack_int lwork) {
  return lapacke::Tri3Work<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                  lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytri2(int layout, char uplo, lapack_int n,
                                       double* a, lapack_int lda,
                                       const lapack_int* ipiv) {
  return lapacke::Tri2<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_dsytri2_work(int layout, char uplo, lapack_int n,
                                            double* a, lapack_int lda,
                                            const lapack_int* ipiv,
                                            double* work, lapack_int lwork) {
  return lapacke::Tri2Work<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsytri2x(int layout, char uplo, lapack_int n,
                                        double* a, lapack_int lda,
                                        const lapack_int* ipiv, lapack_int nb) {
  return lapacke::Tri2x<false>(layout, uplo, n, a, lda, ipiv, nb);
}

HWYBLAS_API lapack_int LAPACKE_dsytri2x_work(int layout, char uplo,
                                             lapack_int n, double* a,
                                             lapack_int lda,
                                             const lapack_int* ipiv,
                                             double* work, lapack_int nb) {
  return lapacke::Tri2xWork<false>(layout, uplo, n, a, lda, ipiv, work, nb);
}

HWYBLAS_API lapack_int LAPACKE_dsyswapr(int layout, char uplo, lapack_int n,
                                        double* a, lapack_int lda,
                                        lapack_int i1, lapack_int i2) {
  return lapacke::Swapr<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_dsyswapr_work(int layout, char uplo,
                                             lapack_int n, double* a,
                                             lapack_int lda, lapack_int i1,
                                             lapack_int i2) {
  return lapacke::SwaprWork<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_dsysv_rook(int layout, char uplo, lapack_int n,
                                          lapack_int nrhs, double* a,
                                          lapack_int lda, lapack_int* ipiv,
                                          double* b, lapack_int ldb) {
  return lapacke::SvRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsysv_rook_work(int layout, char uplo,
                                               lapack_int n, lapack_int nrhs,
                                               double* a, lapack_int lda,
                                               lapack_int* ipiv, double* b,
                                               lapack_int ldb, double* work,
                                               lapack_int lwork) {
  return lapacke::SvRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                    work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsysv_rk(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, double* a,
                                        lapack_int lda, double* e,
                                        lapack_int* ipiv, double* b,
                                        lapack_int ldb) {
  return lapacke::SvRk<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsysv_rk_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             double* a, lapack_int lda,
                                             double* e, lapack_int* ipiv,
                                             double* b, lapack_int ldb,
                                             double* work, lapack_int lwork) {
  return lapacke::SvRkWork<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_dsysv_aa(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, double* a,
                                        lapack_int lda, lapack_int* ipiv,
                                        double* b, lapack_int ldb) {
  return lapacke::SvAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_dsysv_aa_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             double* a, lapack_int lda,
                                             lapack_int* ipiv, double* b,
                                             lapack_int ldb, double* work,
                                             lapack_int lwork) {
  return lapacke::SvAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                  work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_csytrf_rook(int layout, char uplo, lapack_int n,
                                           c32* a, lapack_int lda,
                                           lapack_int* ipiv) {
  return lapacke::TrfRook<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csytrf_rook_work(int layout, char uplo,
                                                lapack_int n, c32* a,
                                                lapack_int lda,
                                                lapack_int* ipiv, c32* work,
                                                lapack_int lwork) {
  return lapacke::TrfRookWork<false>(layout, uplo, n, a, lda, ipiv, work,
                                     lwork);
}

HWYBLAS_API lapack_int LAPACKE_csytrf_rk(int layout, char uplo, lapack_int n,
                                         c32* a, lapack_int lda, c32* e,
                                         lapack_int* ipiv) {
  return lapacke::TrfRk<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csytrf_rk_work(int layout, char uplo,
                                              lapack_int n, c32* a,
                                              lapack_int lda, c32* e,
                                              lapack_int* ipiv, c32* work,
                                              lapack_int lwork) {
  return lapacke::TrfRkWork<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                   lwork);
}

HWYBLAS_API lapack_int LAPACKE_csytrf_aa(int layout, char uplo, lapack_int n,
                                         c32* a, lapack_int lda,
                                         lapack_int* ipiv) {
  return lapacke::TrfAa<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csytrf_aa_work(int layout, char uplo,
                                              lapack_int n, c32* a,
                                              lapack_int lda, lapack_int* ipiv,
                                              c32* work, lapack_int lwork) {
  return lapacke::TrfAaWork<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_csytrs_rook(int layout, char uplo, lapack_int n,
                                           lapack_int nrhs, const c32* a,
                                           lapack_int lda,
                                           const lapack_int* ipiv, c32* b,
                                           lapack_int ldb) {
  return lapacke::TrsRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_csytrs_rook_work(int layout, char uplo,
                                                lapack_int n, lapack_int nrhs,
                                                const c32* a, lapack_int lda,
                                                const lapack_int* ipiv, c32* b,
                                                lapack_int ldb) {
  return lapacke::TrsRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b,
                                     ldb);
}

HWYBLAS_API lapack_int LAPACKE_csytrs_3(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, const c32* a,
                                        lapack_int lda, const c32* e,
                                        const lapack_int* ipiv, c32* b,
                                        lapack_int ldb) {
  return lapacke::Trs3<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_csytrs_3_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             const c32* a, lapack_int lda,
                                             const c32* e,
                                             const lapack_int* ipiv, c32* b,
                                             lapack_int ldb) {
  return lapacke::Trs3Work<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb);
}

HWYBLAS_API lapack_int LAPACKE_csytrs_aa(int layout, char uplo, lapack_int n,
                                         lapack_int nrhs, const c32* a,
                                         lapack_int lda, const lapack_int* ipiv,
                                         c32* b, lapack_int ldb) {
  return lapacke::TrsAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_csytrs_aa_work(int layout, char uplo,
                                              lapack_int n, lapack_int nrhs,
                                              const c32* a, lapack_int lda,
                                              const lapack_int* ipiv, c32* b,
                                              lapack_int ldb, c32* work,
                                              lapack_int lwork) {
  return lapacke::TrsAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                   work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_csycon_3(int layout, char uplo, lapack_int n,
                                        const c32* a, lapack_int lda,
                                        const c32* e, const lapack_int* ipiv,
                                        float anorm, float* rcond) {
  return lapacke::Con3<false>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_csycon_3_work(int layout, char uplo,
                                             lapack_int n, const c32* a,
                                             lapack_int lda, const c32* e,
                                             const lapack_int* ipiv,
                                             float anorm, float* rcond,
                                             c32* work) {
  return lapacke::Con3Work<false>(layout, uplo, n, a, lda, e, ipiv, anorm,
                                  rcond, work,
                                  static_cast<lapack_int*>(nullptr));
}

HWYBLAS_API lapack_int LAPACKE_csytri_3(int layout, char uplo, lapack_int n,
                                        c32* a, lapack_int lda, const c32* e,
                                        const lapack_int* ipiv) {
  return lapacke::Tri3<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csytri_3_work(int layout, char uplo,
                                             lapack_int n, c32* a,
                                             lapack_int lda, const c32* e,
                                             const lapack_int* ipiv, c32* work,
                                             lapack_int lwork) {
  return lapacke::Tri3Work<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                  lwork);
}

HWYBLAS_API lapack_int LAPACKE_csytri2(int layout, char uplo, lapack_int n,
                                       c32* a, lapack_int lda,
                                       const lapack_int* ipiv) {
  return lapacke::Tri2<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_csytri2_work(int layout, char uplo, lapack_int n,
                                            c32* a, lapack_int lda,
                                            const lapack_int* ipiv, c32* work,
                                            lapack_int lwork) {
  return lapacke::Tri2Work<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_csytri2x(int layout, char uplo, lapack_int n,
                                        c32* a, lapack_int lda,
                                        const lapack_int* ipiv, lapack_int nb) {
  return lapacke::Tri2x<false>(layout, uplo, n, a, lda, ipiv, nb);
}

HWYBLAS_API lapack_int LAPACKE_csytri2x_work(int layout, char uplo,
                                             lapack_int n, c32* a,
                                             lapack_int lda,
                                             const lapack_int* ipiv, c32* work,
                                             lapack_int nb) {
  return lapacke::Tri2xWork<false>(layout, uplo, n, a, lda, ipiv, work, nb);
}

HWYBLAS_API lapack_int LAPACKE_csyswapr(int layout, char uplo, lapack_int n,
                                        c32* a, lapack_int lda, lapack_int i1,
                                        lapack_int i2) {
  return lapacke::Swapr<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_csyswapr_work(int layout, char uplo,
                                             lapack_int n, c32* a,
                                             lapack_int lda, lapack_int i1,
                                             lapack_int i2) {
  return lapacke::SwaprWork<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_csysv_rook(int layout, char uplo, lapack_int n,
                                          lapack_int nrhs, c32* a,
                                          lapack_int lda, lapack_int* ipiv,
                                          c32* b, lapack_int ldb) {
  return lapacke::SvRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_csysv_rook_work(int layout, char uplo,
                                               lapack_int n, lapack_int nrhs,
                                               c32* a, lapack_int lda,
                                               lapack_int* ipiv, c32* b,
                                               lapack_int ldb, c32* work,
                                               lapack_int lwork) {
  return lapacke::SvRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                    work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_csysv_rk(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c32* a, lapack_int lda,
                                        c32* e, lapack_int* ipiv, c32* b,
                                        lapack_int ldb) {
  return lapacke::SvRk<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_csysv_rk_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c32* a, lapack_int lda, c32* e,
                                             lapack_int* ipiv, c32* b,
                                             lapack_int ldb, c32* work,
                                             lapack_int lwork) {
  return lapacke::SvRkWork<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_csysv_aa(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c32* a, lapack_int lda,
                                        lapack_int* ipiv, c32* b,
                                        lapack_int ldb) {
  return lapacke::SvAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_csysv_aa_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c32* a, lapack_int lda,
                                             lapack_int* ipiv, c32* b,
                                             lapack_int ldb, c32* work,
                                             lapack_int lwork) {
  return lapacke::SvAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                  work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_chetrf_rook(int layout, char uplo, lapack_int n,
                                           c32* a, lapack_int lda,
                                           lapack_int* ipiv) {
  return lapacke::TrfRook<true>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chetrf_rook_work(int layout, char uplo,
                                                lapack_int n, c32* a,
                                                lapack_int lda,
                                                lapack_int* ipiv, c32* work,
                                                lapack_int lwork) {
  return lapacke::TrfRookWork<true>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_chetrf_rk(int layout, char uplo, lapack_int n,
                                         c32* a, lapack_int lda, c32* e,
                                         lapack_int* ipiv) {
  return lapacke::TrfRk<true>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chetrf_rk_work(int layout, char uplo,
                                              lapack_int n, c32* a,
                                              lapack_int lda, c32* e,
                                              lapack_int* ipiv, c32* work,
                                              lapack_int lwork) {
  return lapacke::TrfRkWork<true>(layout, uplo, n, a, lda, e, ipiv, work,
                                  lwork);
}

HWYBLAS_API lapack_int LAPACKE_chetrf_aa(int layout, char uplo, lapack_int n,
                                         c32* a, lapack_int lda,
                                         lapack_int* ipiv) {
  return lapacke::TrfAa<true>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chetrf_aa_work(int layout, char uplo,
                                              lapack_int n, c32* a,
                                              lapack_int lda, lapack_int* ipiv,
                                              c32* work, lapack_int lwork) {
  return lapacke::TrfAaWork<true>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_chetrs_rook(int layout, char uplo, lapack_int n,
                                           lapack_int nrhs, const c32* a,
                                           lapack_int lda,
                                           const lapack_int* ipiv, c32* b,
                                           lapack_int ldb) {
  return lapacke::TrsRook<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_chetrs_rook_work(int layout, char uplo,
                                                lapack_int n, lapack_int nrhs,
                                                const c32* a, lapack_int lda,
                                                const lapack_int* ipiv, c32* b,
                                                lapack_int ldb) {
  return lapacke::TrsRookWork<true>(layout, uplo, n, nrhs, a, lda, ipiv, b,
                                    ldb);
}

HWYBLAS_API lapack_int LAPACKE_chetrs_3(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, const c32* a,
                                        lapack_int lda, const c32* e,
                                        const lapack_int* ipiv, c32* b,
                                        lapack_int ldb) {
  return lapacke::Trs3<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_chetrs_3_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             const c32* a, lapack_int lda,
                                             const c32* e,
                                             const lapack_int* ipiv, c32* b,
                                             lapack_int ldb) {
  return lapacke::Trs3Work<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                 ldb);
}

HWYBLAS_API lapack_int LAPACKE_chetrs_aa(int layout, char uplo, lapack_int n,
                                         lapack_int nrhs, const c32* a,
                                         lapack_int lda, const lapack_int* ipiv,
                                         c32* b, lapack_int ldb) {
  return lapacke::TrsAa<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_chetrs_aa_work(int layout, char uplo,
                                              lapack_int n, lapack_int nrhs,
                                              const c32* a, lapack_int lda,
                                              const lapack_int* ipiv, c32* b,
                                              lapack_int ldb, c32* work,
                                              lapack_int lwork) {
  return lapacke::TrsAaWork<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                  work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_checon_3(int layout, char uplo, lapack_int n,
                                        const c32* a, lapack_int lda,
                                        const c32* e, const lapack_int* ipiv,
                                        float anorm, float* rcond) {
  return lapacke::Con3<true>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_checon_3_work(int layout, char uplo,
                                             lapack_int n, const c32* a,
                                             lapack_int lda, const c32* e,
                                             const lapack_int* ipiv,
                                             float anorm, float* rcond,
                                             c32* work) {
  return lapacke::Con3Work<true>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond,
                                 work, static_cast<lapack_int*>(nullptr));
}

HWYBLAS_API lapack_int LAPACKE_chetri_3(int layout, char uplo, lapack_int n,
                                        c32* a, lapack_int lda, const c32* e,
                                        const lapack_int* ipiv) {
  return lapacke::Tri3<true>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chetri_3_work(int layout, char uplo,
                                             lapack_int n, c32* a,
                                             lapack_int lda, const c32* e,
                                             const lapack_int* ipiv, c32* work,
                                             lapack_int lwork) {
  return lapacke::Tri3Work<true>(layout, uplo, n, a, lda, e, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_chetri2(int layout, char uplo, lapack_int n,
                                       c32* a, lapack_int lda,
                                       const lapack_int* ipiv) {
  return lapacke::Tri2<true>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_chetri2_work(int layout, char uplo, lapack_int n,
                                            c32* a, lapack_int lda,
                                            const lapack_int* ipiv, c32* work,
                                            lapack_int lwork) {
  return lapacke::Tri2Work<true>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_chetri2x(int layout, char uplo, lapack_int n,
                                        c32* a, lapack_int lda,
                                        const lapack_int* ipiv, lapack_int nb) {
  return lapacke::Tri2x<true>(layout, uplo, n, a, lda, ipiv, nb);
}

HWYBLAS_API lapack_int LAPACKE_chetri2x_work(int layout, char uplo,
                                             lapack_int n, c32* a,
                                             lapack_int lda,
                                             const lapack_int* ipiv, c32* work,
                                             lapack_int nb) {
  return lapacke::Tri2xWork<true>(layout, uplo, n, a, lda, ipiv, work, nb);
}

HWYBLAS_API lapack_int LAPACKE_cheswapr(int layout, char uplo, lapack_int n,
                                        c32* a, lapack_int lda, lapack_int i1,
                                        lapack_int i2) {
  return lapacke::Swapr<true>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_cheswapr_work(int layout, char uplo,
                                             lapack_int n, c32* a,
                                             lapack_int lda, lapack_int i1,
                                             lapack_int i2) {
  return lapacke::SwaprWork<true>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_chesv_rk(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c32* a, lapack_int lda,
                                        c32* e, lapack_int* ipiv, c32* b,
                                        lapack_int ldb) {
  return lapacke::SvRk<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_chesv_rk_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c32* a, lapack_int lda, c32* e,
                                             lapack_int* ipiv, c32* b,
                                             lapack_int ldb, c32* work,
                                             lapack_int lwork) {
  return lapacke::SvRkWork<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb,
                                 work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_chesv_aa(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c32* a, lapack_int lda,
                                        lapack_int* ipiv, c32* b,
                                        lapack_int ldb) {
  return lapacke::SvAa<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_chesv_aa_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c32* a, lapack_int lda,
                                             lapack_int* ipiv, c32* b,
                                             lapack_int ldb, c32* work,
                                             lapack_int lwork) {
  return lapacke::SvAaWork<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                 work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsytrf_rook(int layout, char uplo, lapack_int n,
                                           c64* a, lapack_int lda,
                                           lapack_int* ipiv) {
  return lapacke::TrfRook<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsytrf_rook_work(int layout, char uplo,
                                                lapack_int n, c64* a,
                                                lapack_int lda,
                                                lapack_int* ipiv, c64* work,
                                                lapack_int lwork) {
  return lapacke::TrfRookWork<false>(layout, uplo, n, a, lda, ipiv, work,
                                     lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsytrf_rk(int layout, char uplo, lapack_int n,
                                         c64* a, lapack_int lda, c64* e,
                                         lapack_int* ipiv) {
  return lapacke::TrfRk<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsytrf_rk_work(int layout, char uplo,
                                              lapack_int n, c64* a,
                                              lapack_int lda, c64* e,
                                              lapack_int* ipiv, c64* work,
                                              lapack_int lwork) {
  return lapacke::TrfRkWork<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                   lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsytrf_aa(int layout, char uplo, lapack_int n,
                                         c64* a, lapack_int lda,
                                         lapack_int* ipiv) {
  return lapacke::TrfAa<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsytrf_aa_work(int layout, char uplo,
                                              lapack_int n, c64* a,
                                              lapack_int lda, lapack_int* ipiv,
                                              c64* work, lapack_int lwork) {
  return lapacke::TrfAaWork<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsytrs_rook(int layout, char uplo, lapack_int n,
                                           lapack_int nrhs, const c64* a,
                                           lapack_int lda,
                                           const lapack_int* ipiv, c64* b,
                                           lapack_int ldb) {
  return lapacke::TrsRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsytrs_rook_work(int layout, char uplo,
                                                lapack_int n, lapack_int nrhs,
                                                const c64* a, lapack_int lda,
                                                const lapack_int* ipiv, c64* b,
                                                lapack_int ldb) {
  return lapacke::TrsRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b,
                                     ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsytrs_3(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, const c64* a,
                                        lapack_int lda, const c64* e,
                                        const lapack_int* ipiv, c64* b,
                                        lapack_int ldb) {
  return lapacke::Trs3<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsytrs_3_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             const c64* a, lapack_int lda,
                                             const c64* e,
                                             const lapack_int* ipiv, c64* b,
                                             lapack_int ldb) {
  return lapacke::Trs3Work<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsytrs_aa(int layout, char uplo, lapack_int n,
                                         lapack_int nrhs, const c64* a,
                                         lapack_int lda, const lapack_int* ipiv,
                                         c64* b, lapack_int ldb) {
  return lapacke::TrsAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsytrs_aa_work(int layout, char uplo,
                                              lapack_int n, lapack_int nrhs,
                                              const c64* a, lapack_int lda,
                                              const lapack_int* ipiv, c64* b,
                                              lapack_int ldb, c64* work,
                                              lapack_int lwork) {
  return lapacke::TrsAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                   work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsycon_3(int layout, char uplo, lapack_int n,
                                        const c64* a, lapack_int lda,
                                        const c64* e, const lapack_int* ipiv,
                                        double anorm, double* rcond) {
  return lapacke::Con3<false>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zsycon_3_work(int layout, char uplo,
                                             lapack_int n, const c64* a,
                                             lapack_int lda, const c64* e,
                                             const lapack_int* ipiv,
                                             double anorm, double* rcond,
                                             c64* work) {
  return lapacke::Con3Work<false>(layout, uplo, n, a, lda, e, ipiv, anorm,
                                  rcond, work,
                                  static_cast<lapack_int*>(nullptr));
}

HWYBLAS_API lapack_int LAPACKE_zsytri_3(int layout, char uplo, lapack_int n,
                                        c64* a, lapack_int lda, const c64* e,
                                        const lapack_int* ipiv) {
  return lapacke::Tri3<false>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsytri_3_work(int layout, char uplo,
                                             lapack_int n, c64* a,
                                             lapack_int lda, const c64* e,
                                             const lapack_int* ipiv, c64* work,
                                             lapack_int lwork) {
  return lapacke::Tri3Work<false>(layout, uplo, n, a, lda, e, ipiv, work,
                                  lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsytri2(int layout, char uplo, lapack_int n,
                                       c64* a, lapack_int lda,
                                       const lapack_int* ipiv) {
  return lapacke::Tri2<false>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zsytri2_work(int layout, char uplo, lapack_int n,
                                            c64* a, lapack_int lda,
                                            const lapack_int* ipiv, c64* work,
                                            lapack_int lwork) {
  return lapacke::Tri2Work<false>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsytri2x(int layout, char uplo, lapack_int n,
                                        c64* a, lapack_int lda,
                                        const lapack_int* ipiv, lapack_int nb) {
  return lapacke::Tri2x<false>(layout, uplo, n, a, lda, ipiv, nb);
}

HWYBLAS_API lapack_int LAPACKE_zsytri2x_work(int layout, char uplo,
                                             lapack_int n, c64* a,
                                             lapack_int lda,
                                             const lapack_int* ipiv, c64* work,
                                             lapack_int nb) {
  return lapacke::Tri2xWork<false>(layout, uplo, n, a, lda, ipiv, work, nb);
}

HWYBLAS_API lapack_int LAPACKE_zsyswapr(int layout, char uplo, lapack_int n,
                                        c64* a, lapack_int lda, lapack_int i1,
                                        lapack_int i2) {
  return lapacke::Swapr<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_zsyswapr_work(int layout, char uplo,
                                             lapack_int n, c64* a,
                                             lapack_int lda, lapack_int i1,
                                             lapack_int i2) {
  return lapacke::SwaprWork<false>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_zsysv_rook(int layout, char uplo, lapack_int n,
                                          lapack_int nrhs, c64* a,
                                          lapack_int lda, lapack_int* ipiv,
                                          c64* b, lapack_int ldb) {
  return lapacke::SvRook<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsysv_rook_work(int layout, char uplo,
                                               lapack_int n, lapack_int nrhs,
                                               c64* a, lapack_int lda,
                                               lapack_int* ipiv, c64* b,
                                               lapack_int ldb, c64* work,
                                               lapack_int lwork) {
  return lapacke::SvRookWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                    work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsysv_rk(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c64* a, lapack_int lda,
                                        c64* e, lapack_int* ipiv, c64* b,
                                        lapack_int ldb) {
  return lapacke::SvRk<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsysv_rk_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c64* a, lapack_int lda, c64* e,
                                             lapack_int* ipiv, c64* b,
                                             lapack_int ldb, c64* work,
                                             lapack_int lwork) {
  return lapacke::SvRkWork<false>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                  ldb, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zsysv_aa(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c64* a, lapack_int lda,
                                        lapack_int* ipiv, c64* b,
                                        lapack_int ldb) {
  return lapacke::SvAa<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zsysv_aa_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c64* a, lapack_int lda,
                                             lapack_int* ipiv, c64* b,
                                             lapack_int ldb, c64* work,
                                             lapack_int lwork) {
  return lapacke::SvAaWork<false>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                  work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhetrf_rook(int layout, char uplo, lapack_int n,
                                           c64* a, lapack_int lda,
                                           lapack_int* ipiv) {
  return lapacke::TrfRook<true>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhetrf_rook_work(int layout, char uplo,
                                                lapack_int n, c64* a,
                                                lapack_int lda,
                                                lapack_int* ipiv, c64* work,
                                                lapack_int lwork) {
  return lapacke::TrfRookWork<true>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhetrf_rk(int layout, char uplo, lapack_int n,
                                         c64* a, lapack_int lda, c64* e,
                                         lapack_int* ipiv) {
  return lapacke::TrfRk<true>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhetrf_rk_work(int layout, char uplo,
                                              lapack_int n, c64* a,
                                              lapack_int lda, c64* e,
                                              lapack_int* ipiv, c64* work,
                                              lapack_int lwork) {
  return lapacke::TrfRkWork<true>(layout, uplo, n, a, lda, e, ipiv, work,
                                  lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhetrf_aa(int layout, char uplo, lapack_int n,
                                         c64* a, lapack_int lda,
                                         lapack_int* ipiv) {
  return lapacke::TrfAa<true>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhetrf_aa_work(int layout, char uplo,
                                              lapack_int n, c64* a,
                                              lapack_int lda, lapack_int* ipiv,
                                              c64* work, lapack_int lwork) {
  return lapacke::TrfAaWork<true>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhetrs_rook(int layout, char uplo, lapack_int n,
                                           lapack_int nrhs, const c64* a,
                                           lapack_int lda,
                                           const lapack_int* ipiv, c64* b,
                                           lapack_int ldb) {
  return lapacke::TrsRook<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhetrs_rook_work(int layout, char uplo,
                                                lapack_int n, lapack_int nrhs,
                                                const c64* a, lapack_int lda,
                                                const lapack_int* ipiv, c64* b,
                                                lapack_int ldb) {
  return lapacke::TrsRookWork<true>(layout, uplo, n, nrhs, a, lda, ipiv, b,
                                    ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhetrs_3(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, const c64* a,
                                        lapack_int lda, const c64* e,
                                        const lapack_int* ipiv, c64* b,
                                        lapack_int ldb) {
  return lapacke::Trs3<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhetrs_3_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             const c64* a, lapack_int lda,
                                             const c64* e,
                                             const lapack_int* ipiv, c64* b,
                                             lapack_int ldb) {
  return lapacke::Trs3Work<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b,
                                 ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhetrs_aa(int layout, char uplo, lapack_int n,
                                         lapack_int nrhs, const c64* a,
                                         lapack_int lda, const lapack_int* ipiv,
                                         c64* b, lapack_int ldb) {
  return lapacke::TrsAa<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhetrs_aa_work(int layout, char uplo,
                                              lapack_int n, lapack_int nrhs,
                                              const c64* a, lapack_int lda,
                                              const lapack_int* ipiv, c64* b,
                                              lapack_int ldb, c64* work,
                                              lapack_int lwork) {
  return lapacke::TrsAaWork<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                  work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhecon_3(int layout, char uplo, lapack_int n,
                                        const c64* a, lapack_int lda,
                                        const c64* e, const lapack_int* ipiv,
                                        double anorm, double* rcond) {
  return lapacke::Con3<true>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond);
}

HWYBLAS_API lapack_int LAPACKE_zhecon_3_work(int layout, char uplo,
                                             lapack_int n, const c64* a,
                                             lapack_int lda, const c64* e,
                                             const lapack_int* ipiv,
                                             double anorm, double* rcond,
                                             c64* work) {
  return lapacke::Con3Work<true>(layout, uplo, n, a, lda, e, ipiv, anorm, rcond,
                                 work, static_cast<lapack_int*>(nullptr));
}

HWYBLAS_API lapack_int LAPACKE_zhetri_3(int layout, char uplo, lapack_int n,
                                        c64* a, lapack_int lda, const c64* e,
                                        const lapack_int* ipiv) {
  return lapacke::Tri3<true>(layout, uplo, n, a, lda, e, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhetri_3_work(int layout, char uplo,
                                             lapack_int n, c64* a,
                                             lapack_int lda, const c64* e,
                                             const lapack_int* ipiv, c64* work,
                                             lapack_int lwork) {
  return lapacke::Tri3Work<true>(layout, uplo, n, a, lda, e, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhetri2(int layout, char uplo, lapack_int n,
                                       c64* a, lapack_int lda,
                                       const lapack_int* ipiv) {
  return lapacke::Tri2<true>(layout, uplo, n, a, lda, ipiv);
}

HWYBLAS_API lapack_int LAPACKE_zhetri2_work(int layout, char uplo, lapack_int n,
                                            c64* a, lapack_int lda,
                                            const lapack_int* ipiv, c64* work,
                                            lapack_int lwork) {
  return lapacke::Tri2Work<true>(layout, uplo, n, a, lda, ipiv, work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhetri2x(int layout, char uplo, lapack_int n,
                                        c64* a, lapack_int lda,
                                        const lapack_int* ipiv, lapack_int nb) {
  return lapacke::Tri2x<true>(layout, uplo, n, a, lda, ipiv, nb);
}

HWYBLAS_API lapack_int LAPACKE_zhetri2x_work(int layout, char uplo,
                                             lapack_int n, c64* a,
                                             lapack_int lda,
                                             const lapack_int* ipiv, c64* work,
                                             lapack_int nb) {
  return lapacke::Tri2xWork<true>(layout, uplo, n, a, lda, ipiv, work, nb);
}

HWYBLAS_API lapack_int LAPACKE_zheswapr(int layout, char uplo, lapack_int n,
                                        c64* a, lapack_int lda, lapack_int i1,
                                        lapack_int i2) {
  return lapacke::Swapr<true>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_zheswapr_work(int layout, char uplo,
                                             lapack_int n, c64* a,
                                             lapack_int lda, lapack_int i1,
                                             lapack_int i2) {
  return lapacke::SwaprWork<true>(layout, uplo, n, a, lda, i1, i2);
}

HWYBLAS_API lapack_int LAPACKE_zhesv_rk(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c64* a, lapack_int lda,
                                        c64* e, lapack_int* ipiv, c64* b,
                                        lapack_int ldb) {
  return lapacke::SvRk<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhesv_rk_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c64* a, lapack_int lda, c64* e,
                                             lapack_int* ipiv, c64* b,
                                             lapack_int ldb, c64* work,
                                             lapack_int lwork) {
  return lapacke::SvRkWork<true>(layout, uplo, n, nrhs, a, lda, e, ipiv, b, ldb,
                                 work, lwork);
}

HWYBLAS_API lapack_int LAPACKE_zhesv_aa(int layout, char uplo, lapack_int n,
                                        lapack_int nrhs, c64* a, lapack_int lda,
                                        lapack_int* ipiv, c64* b,
                                        lapack_int ldb) {
  return lapacke::SvAa<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb);
}

HWYBLAS_API lapack_int LAPACKE_zhesv_aa_work(int layout, char uplo,
                                             lapack_int n, lapack_int nrhs,
                                             c64* a, lapack_int lda,
                                             lapack_int* ipiv, c64* b,
                                             lapack_int ldb, c64* work,
                                             lapack_int lwork) {
  return lapacke::SvAaWork<true>(layout, uplo, n, nrhs, a, lda, ipiv, b, ldb,
                                 work, lwork);
}

}  // extern "C"
