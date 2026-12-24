// LAPACKE for the routines of small_aux.cc: ?getf2 and ?lapmr.
//
// Derived from LAPACKE 3.12.1, Copyright (c) 2014, Intel Corp. Modified BSD
// license, see LICENSE-LAPACK.
#include <string>

#include "hwyblas/lapacke.h"
#include "src/lapack/lapack_routines.h"
#include "src/lapack/lapacke_util.h"

namespace hwyblas {
namespace lapacke {
namespace {

template <typename T>
lapack_int Getf2Work(int matrix_layout, lapack_int m, lapack_int n, T* a,
                     lapack_int lda, lapack_int* ipiv) {
  return CallWork<T, 1>(matrix_layout, Name<T>("getf2_work"), false,
                        {{{a, m, n, lda, -5}}}, [&](auto& p, auto& ld) {
                          return lapack::Getf2(m, n, p[0], ld[0], ipiv);
                        });
}

template <typename T>
lapack_int Getf2(int matrix_layout, lapack_int m, lapack_int n, T* a,
                 lapack_int lda, lapack_int* ipiv) {
  if (!ValidLayout(matrix_layout)) {
    Xerbla(Name<T>("getf2"), -1);
    return -1;
  }
  if (NanCheck() && GeNancheck(matrix_layout, m, n, a, lda)) return -4;
  return Getf2Work(matrix_layout, m, n, a, lda, ipiv);
}

template <typename T>
lapack_int LapmrWork(int matrix_layout, lapack_logical forwrd, lapack_int m,
                     lapack_int n, T* x, lapack_int ldx, lapack_int* k) {
  return CallWork<T, 1>(matrix_layout, Name<T>("lapmr_work"), false,
                        {{{x, m, n, ldx, -6}}}, [&](auto& p, auto& ld) {
                          lapack::Lapmr(forwrd != 0, m, n, p[0], ld[0], k);
                          return lapack_int{0};
                        });
}

template <typename T>
lapack_int Lapmr(int matrix_layout, lapack_logical forwrd, lapack_int m,
                 lapack_int n, T* x, lapack_int ldx, lapack_int* k) {
  if (!ValidLayout(matrix_layout)) {
    Xerbla(Name<T>("lapmr"), -1);
    return -1;
  }
  if (NanCheck() && GeNancheck(matrix_layout, m, n, x, ldx)) return -5;
  return LapmrWork(matrix_layout, forwrd, m, n, x, ldx, k);
}

}  // namespace
}  // namespace lapacke
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
namespace lapacke = hwyblas::lapacke;

extern "C" {

#define HWYBLAS_LAPACKE_SMALL(prefix, T)                                   \
  HWYBLAS_API lapack_int LAPACKE_##prefix##getf2(                          \
      int layout, lapack_int m, lapack_int n, T* a, lapack_int lda,        \
      lapack_int* ipiv) {                                                  \
    return lapacke::Getf2(layout, m, n, a, lda, ipiv);                     \
  }                                                                        \
  HWYBLAS_API lapack_int LAPACKE_##prefix##getf2_work(                     \
      int layout, lapack_int m, lapack_int n, T* a, lapack_int lda,        \
      lapack_int* ipiv) {                                                  \
    return lapacke::Getf2Work(layout, m, n, a, lda, ipiv);                 \
  }                                                                        \
  HWYBLAS_API lapack_int LAPACKE_##prefix##lapmr(                          \
      int layout, lapack_logical forwrd, lapack_int m, lapack_int n, T* x, \
      lapack_int ldx, lapack_int* k) {                                     \
    return lapacke::Lapmr(layout, forwrd, m, n, x, ldx, k);                \
  }                                                                        \
  HWYBLAS_API lapack_int LAPACKE_##prefix##lapmr_work(                     \
      int layout, lapack_logical forwrd, lapack_int m, lapack_int n, T* x, \
      lapack_int ldx, lapack_int* k) {                                     \
    return lapacke::LapmrWork(layout, forwrd, m, n, x, ldx, k);            \
  }

HWYBLAS_LAPACKE_SMALL(s, float)
HWYBLAS_LAPACKE_SMALL(d, double)
HWYBLAS_LAPACKE_SMALL(c, c32)
HWYBLAS_LAPACKE_SMALL(z, c64)

#undef HWYBLAS_LAPACKE_SMALL

}  // extern "C"
