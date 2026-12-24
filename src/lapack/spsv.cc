// Symmetric indefinite matrices in packed storage: the xSP routines.
//
// Derived from LAPACK 3.12.1, Copyright (c) 1992-2023 The University of
// Tennessee and The University of Tennessee Research Foundation, The
// University of California Berkeley, and The University of Colorado Denver.
// Modified BSD license, see LICENSE-LAPACK.
#include <cmath>
#include <complex>

#include "hwyblas/lapack.h"
#include "src/lapack/blas.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"

namespace hwyblas {
namespace lapack {

template <typename T>
blasint Sptrf(char uplo, blasint n, T* ap, blasint* ipiv) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R one = R(1.0);
  const R eight = R(8.0);
  const R sevten = R(17.0);
  const T cone = T(1);
  const Vector<T> AP(ap);
  const Vector<blasint> IPIV(ipiv);
  blasint i, imax, j, jmax, k, kc, kk, knc, kp, kpc, kstep, kx, npp;
  bool upper;
  R absakk, alpha, colmax, rowmax;
  T d11, d12, d21, d22, r1, t, wk, wkm1, wkp1;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  }
  if (info != 0) {
    Xerbla<T>("SPTRF", -info);
    return info;
  }
  // Initialize ALPHA for use in choosing pivot block size.
  alpha = (one + std::sqrt(sevten)) / eight;
  if (upper) {
    // Factorize A as U*D*U**T using the upper triangle of A
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2
    k = n;
    kc = (n - 1) * n / 2 + 1;
  L10:
    knc = kc;
    // If K < 1, exit from loop
    if (k < 1) goto L110;
    kstep = 1;
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = Cabs1(AP(kc + k - 1));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value
    if (k > 1) {
      imax = Iamax(k - 1, AP.ptr(kc), 1);
      colmax = Cabs1(AP(kc + imax - 1));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero: set INFO and continue
      if (info == 0) info = k;
      kp = k;
    } else {
      if (absakk >= alpha * colmax) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        rowmax = zero;
        // False positive: the path that would leave it unset cannot occur.
        jmax = imax;  // NOLINT(clang-analyzer-core.uninitialized.Assign)
        kx = imax * (imax + 1) / 2 + imax;
        for (j = imax + 1; j <= k; ++j) {
          if (Cabs1(AP(kx)) > rowmax) {
            rowmax = Cabs1(AP(kx));
            jmax = j;
          }
          kx = kx + j;
        }
        kpc = (imax - 1) * imax / 2 + 1;
        if (imax > 1) {
          jmax = Iamax(imax - 1, AP.ptr(kpc), 1);
          rowmax = Max(rowmax, Cabs1(AP(kpc + jmax - 1)));
        }
        if (absakk >= alpha * colmax * (colmax / rowmax)) {
          // no interchange, use 1-by-1 pivot block
          kp = k;
        } else if (Cabs1(AP(kpc + imax - 1)) >= alpha * rowmax) {
          // interchange rows and columns K and IMAX, use 1-by-1
          // pivot block
          kp = imax;
        } else {
          // interchange rows and columns K-1 and IMAX, use 2-by-2
          // pivot block
          kp = imax;
          kstep = 2;
        }
      }
      kk = k - kstep + 1;
      if (kstep == 2) knc = knc - k + 1;
      if (kp != kk) {
        // Interchange rows and columns KK and KP in the leading
        // submatrix A(1:k,1:k)
        // False positive: the path that would leave it unset cannot occur.
        // NOLINTNEXTLINE(clang-analyzer-*)
        Swap(kp - 1, AP.ptr(knc), 1, AP.ptr(kpc), 1);
        kx = kpc + kp - 1;
        for (j = kp + 1; j <= kk - 1; ++j) {
          kx = kx + j - 1;
          t = AP(knc + j - 1);
          AP(knc + j - 1) = AP(kx);
          AP(kx) = t;
        }
        t = AP(knc + kk - 1);
        AP(knc + kk - 1) = AP(kpc + kp - 1);
        AP(kpc + kp - 1) = t;
        if (kstep == 2) {
          t = AP(kc + k - 2);
          AP(kc + k - 2) = AP(kc + kp - 1);
          AP(kc + kp - 1) = t;
        }
      }
      // Update the leading submatrix
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k now holds
        // W(k) = U(k)*D(k)
        // where U(k) is the k-th column of U
        // Perform a rank-1 update of A(1:k-1,1:k-1) as
        // A := A - U(k)*D(k)*U(k)**T = A - W(k)*1/D(k)*W(k)**T
        r1 = cone / AP(kc + k - 1);
        Spr(uplo, k - 1, -r1, AP.ptr(kc), 1, ap);
        // Store U(k) in column k
        Scal(k - 1, r1, AP.ptr(kc), 1);
      } else {
        // 2-by-2 pivot block D(k): columns k and k-1 now hold
        // ( W(k-1) W(k) ) = ( U(k-1) U(k) )*D(k)
        // where U(k) and U(k-1) are the k-th and (k-1)-th columns
        // of U
        // Perform a rank-2 update of A(1:k-2,1:k-2) as
        // A := A - ( U(k-1) U(k) )*D(k)*( U(k-1) U(k) )**T
        // = A - ( W(k-1) W(k) )*inv(D(k))*( W(k-1) W(k) )**T
        if (k > 2) {
          d12 = AP(k - 1 + (k - 1) * k / 2);
          d22 = AP(k - 1 + (k - 2) * (k - 1) / 2) / d12;
          d11 = AP(k + (k - 1) * k / 2) / d12;
          t = cone / (d11 * d22 - cone);
          d12 = t / d12;
          for (j = k - 2; j >= 1; --j) {
            wkm1 = d12 * (d11 * AP(j + (k - 2) * (k - 1) / 2) -
                          AP(j + (k - 1) * k / 2));
            wk = d12 * (d22 * AP(j + (k - 1) * k / 2) -
                        AP(j + (k - 2) * (k - 1) / 2));
            for (i = j; i >= 1; --i) {
              AP(i + (j - 1) * j / 2) = AP(i + (j - 1) * j / 2) -
                                        AP(i + (k - 1) * k / 2) * wk -
                                        AP(i + (k - 2) * (k - 1) / 2) * wkm1;
            }
            AP(j + (k - 1) * k / 2) = wk;
            AP(j + (k - 2) * (k - 1) / 2) = wkm1;
          }
        }
      }
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -kp;
      IPIV(k - 1) = -kp;
    }
    // Decrease K and return to the start of the main loop
    k = k - kstep;
    kc = knc - k;
    goto L10;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2
    k = 1;
    kc = 1;
    npp = n * (n + 1) / 2;
  L60:
    knc = kc;
    // If K > N, exit from loop
    if (k > n) goto L110;
    kstep = 1;
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = Cabs1(AP(kc));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value
    if (k < n) {
      imax = k + Iamax(n - k, AP.ptr(kc + 1), 1);
      colmax = Cabs1(AP(kc + imax - k));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero: set INFO and continue
      if (info == 0) info = k;
      kp = k;
    } else {
      if (absakk >= alpha * colmax) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value
        rowmax = zero;
        // False positive: the path that would leave it unset cannot occur.
        // NOLINTNEXTLINE(clang-analyzer-*)
        kx = kc + imax - k;
        for (j = k; j <= imax - 1; ++j) {
          if (Cabs1(AP(kx)) > rowmax) {
            rowmax = Cabs1(AP(kx));
            jmax = j;
          }
          kx = kx + n - j;
        }
        kpc = npp - (n - imax + 1) * (n - imax + 2) / 2 + 1;
        if (imax < n) {
          jmax = imax + Iamax(n - imax, AP.ptr(kpc + 1), 1);
          rowmax = Max(rowmax, Cabs1(AP(kpc + jmax - imax)));
        }
        if (absakk >= alpha * colmax * (colmax / rowmax)) {
          // no interchange, use 1-by-1 pivot block
          kp = k;
        } else if (Cabs1(AP(kpc)) >= alpha * rowmax) {
          // interchange rows and columns K and IMAX, use 1-by-1
          // pivot block
          kp = imax;
        } else {
          // interchange rows and columns K+1 and IMAX, use 2-by-2
          // pivot block
          kp = imax;
          kstep = 2;
        }
      }
      kk = k + kstep - 1;
      if (kstep == 2) knc = knc + n - k + 1;
      if (kp != kk) {
        // Interchange rows and columns KK and KP in the trailing
        // submatrix A(k:n,k:n)
        if (kp < n)
          Swap(n - kp, AP.ptr(knc + kp - kk + 1), 1, AP.ptr(kpc + 1), 1);
        kx = knc + kp - kk;
        for (j = kk + 1; j <= kp - 1; ++j) {
          kx = kx + n - j + 1;
          t = AP(knc + j - kk);
          AP(knc + j - kk) = AP(kx);
          AP(kx) = t;
        }
        t = AP(knc);
        AP(knc) = AP(kpc);
        AP(kpc) = t;
        if (kstep == 2) {
          t = AP(kc + 1);
          AP(kc + 1) = AP(kc + kp - k);
          AP(kc + kp - k) = t;
        }
      }
      // Update the trailing submatrix
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k now holds
        // W(k) = L(k)*D(k)
        // where L(k) is the k-th column of L
        if (k < n) {
          // Perform a rank-1 update of A(k+1:n,k+1:n) as
          // A := A - L(k)*D(k)*L(k)**T = A - W(k)*(1/D(k))*W(k)**T
          r1 = cone / AP(kc);
          Spr(uplo, n - k, -r1, AP.ptr(kc + 1), 1, AP.ptr(kc + n - k + 1));
          // Store L(k) in column K
          Scal(n - k, r1, AP.ptr(kc + 1), 1);
        }
      } else {
        // 2-by-2 pivot block D(k): columns K and K+1 now hold
        // ( W(k) W(k+1) ) = ( L(k) L(k+1) )*D(k)
        // where L(k) and L(k+1) are the k-th and (k+1)-th columns
        // of L
        if (k < n - 1) {
          // Perform a rank-2 update of A(k+2:n,k+2:n) as
          // A := A - ( L(k) L(k+1) )*D(k)*( L(k) L(k+1) )**T
          // = A - ( W(k) W(k+1) )*inv(D(k))*( W(k) W(k+1) )**T
          // where L(k) and L(k+1) are the k-th and (k+1)-th
          // columns of L
          d21 = AP(k + 1 + (k - 1) * (2 * n - k) / 2);
          d11 = AP(k + 1 + k * (2 * n - k - 1) / 2) / d21;
          d22 = AP(k + (k - 1) * (2 * n - k) / 2) / d21;
          t = cone / (d11 * d22 - cone);
          d21 = t / d21;
          for (j = k + 2; j <= n; ++j) {
            wk = d21 * (d11 * AP(j + (k - 1) * (2 * n - k) / 2) -
                        AP(j + k * (2 * n - k - 1) / 2));
            wkp1 = d21 * (d22 * AP(j + k * (2 * n - k - 1) / 2) -
                          AP(j + (k - 1) * (2 * n - k) / 2));
            for (i = j; i <= n; ++i) {
              AP(i + (j - 1) * (2 * n - j) / 2) =
                  AP(i + (j - 1) * (2 * n - j) / 2) -
                  AP(i + (k - 1) * (2 * n - k) / 2) * wk -
                  AP(i + k * (2 * n - k - 1) / 2) * wkp1;
            }
            AP(j + (k - 1) * (2 * n - k) / 2) = wk;
            AP(j + k * (2 * n - k - 1) / 2) = wkp1;
          }
        }
      }
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -kp;
      IPIV(k + 1) = -kp;
    }
    // Increase K and return to the start of the main loop
    k = k + kstep;
    kc = knc + n - k + 2;
    goto L60;
  }
L110:
  return info;
}

template <typename T>
blasint Sptrs(char uplo, blasint n, blasint nrhs, const T* ap,
              const blasint* ipiv, T* b, blasint ldb) {
  const T one = T(1);
  const Vector<const T> AP(ap);
  const Matrix<T> B(b, ldb);
  const Vector<const blasint> IPIV(ipiv);
  blasint j, k, kc, kp;
  bool upper;
  T ak, akm1, akm1k, bk, bkm1, denom;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -7;
  }
  if (info != 0) {
    Xerbla<T>("SPTRS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Solve A*X = B, where A = U*D*U**T.
    // First solve U*D*X = B, overwriting B with X.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
    kc = n * (n + 1) / 2 + 1;
  L10:
    // If K < 1, exit from loop.
    if (k < 1) goto L30;
    kc = kc - k;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(U(K)), where U(K) is the transformation
      // stored in column K of A.
      Geru(k - 1, nrhs, -one, AP.ptr(kc), 1, B.ptr(k, 1), ldb, B.ptr(1, 1),
           ldb);
      // Multiply by the inverse of the diagonal block.
      Scal(nrhs, one / AP(kc + k - 1), B.ptr(k, 1), ldb);
      k = k - 1;
    } else {
      // 2 x 2 diagonal block
      // Interchange rows K-1 and -IPIV(K).
      kp = -IPIV(k);
      if (kp != k - 1) Swap(nrhs, B.ptr(k - 1, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(U(K)), where U(K) is the transformation
      // stored in columns K-1 and K of A.
      Geru(k - 2, nrhs, -one, AP.ptr(kc), 1, B.ptr(k, 1), ldb, B.ptr(1, 1),
           ldb);
      Geru(k - 2, nrhs, -one, AP.ptr(kc - (k - 1)), 1, B.ptr(k - 1, 1), ldb,
           B.ptr(1, 1), ldb);
      // Multiply by the inverse of the diagonal block.
      akm1k = AP(kc + k - 2);
      akm1 = AP(kc - 1) / akm1k;
      ak = AP(kc + k - 1) / akm1k;
      denom = akm1 * ak - one;
      for (j = 1; j <= nrhs; ++j) {
        bkm1 = B(k - 1, j) / akm1k;
        bk = B(k, j) / akm1k;
        B(k - 1, j) = (ak * bkm1 - bk) / denom;
        B(k, j) = (akm1 * bk - bkm1) / denom;
      }
      kc = kc - k + 1;
      k = k - 2;
    }
    goto L10;
  L30:
    // Next solve U**T*X = B, overwriting B with X.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
    kc = 1;
  L40:
    // If K > N, exit from loop.
    if (k > n) goto L50;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Multiply by inv(U**T(K)), where U(K) is the transformation
      // stored in column K of A.
      Gemv('T', k - 1, nrhs, -one, b, ldb, AP.ptr(kc), 1, one, B.ptr(k, 1),
           ldb);
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kc = kc + k;
      k = k + 1;
    } else {
      // 2 x 2 diagonal block
      // Multiply by inv(U**T(K+1)), where U(K+1) is the transformation
      // stored in columns K and K+1 of A.
      Gemv('T', k - 1, nrhs, -one, b, ldb, AP.ptr(kc), 1, one, B.ptr(k, 1),
           ldb);
      Gemv('T', k - 1, nrhs, -one, b, ldb, AP.ptr(kc + k), 1, one,
           B.ptr(k + 1, 1), ldb);
      // Interchange rows K and -IPIV(K).
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kc = kc + 2 * k + 1;
      k = k + 2;
    }
    goto L40;
  L50:;
  } else {
    // Solve A*X = B, where A = L*D*L**T.
    // First solve L*D*X = B, overwriting B with X.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
    kc = 1;
  L60:
    // If K > N, exit from loop.
    if (k > n) goto L80;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(L(K)), where L(K) is the transformation
      // stored in column K of A.
      if (k < n)
        Geru(n - k, nrhs, -one, AP.ptr(kc + 1), 1, B.ptr(k, 1), ldb,
             B.ptr(k + 1, 1), ldb);
      // Multiply by the inverse of the diagonal block.
      Scal(nrhs, one / AP(kc), B.ptr(k, 1), ldb);
      kc = kc + n - k + 1;
      k = k + 1;
    } else {
      // 2 x 2 diagonal block
      // Interchange rows K+1 and -IPIV(K).
      kp = -IPIV(k);
      if (kp != k + 1) Swap(nrhs, B.ptr(k + 1, 1), ldb, B.ptr(kp, 1), ldb);
      // Multiply by inv(L(K)), where L(K) is the transformation
      // stored in columns K and K+1 of A.
      if (k < n - 1) {
        Geru(n - k - 1, nrhs, -one, AP.ptr(kc + 2), 1, B.ptr(k, 1), ldb,
             B.ptr(k + 2, 1), ldb);
        Geru(n - k - 1, nrhs, -one, AP.ptr(kc + n - k + 2), 1, B.ptr(k + 1, 1),
             ldb, B.ptr(k + 2, 1), ldb);
      }
      // Multiply by the inverse of the diagonal block.
      akm1k = AP(kc + 1);
      akm1 = AP(kc) / akm1k;
      ak = AP(kc + n - k + 1) / akm1k;
      denom = akm1 * ak - one;
      for (j = 1; j <= nrhs; ++j) {
        bkm1 = B(k, j) / akm1k;
        bk = B(k + 1, j) / akm1k;
        B(k, j) = (ak * bkm1 - bk) / denom;
        B(k + 1, j) = (akm1 * bk - bkm1) / denom;
      }
      kc = kc + 2 * (n - k) + 1;
      k = k + 2;
    }
    goto L60;
  L80:
    // Next solve L**T*X = B, overwriting B with X.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = n;
    kc = n * (n + 1) / 2 + 1;
  L90:
    // If K < 1, exit from loop.
    if (k < 1) goto L100;
    kc = kc - (n - k + 1);
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Multiply by inv(L**T(K)), where L(K) is the transformation
      // stored in column K of A.
      if (k < n)
        Gemv('T', n - k, nrhs, -one, B.ptr(k + 1, 1), ldb, AP.ptr(kc + 1), 1,
             one, B.ptr(k, 1), ldb);
      // Interchange rows K and IPIV(K).
      kp = IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      k = k - 1;
    } else {
      // 2 x 2 diagonal block
      // Multiply by inv(L**T(K-1)), where L(K-1) is the transformation
      // stored in columns K-1 and K of A.
      if (k < n) {
        Gemv('T', n - k, nrhs, -one, B.ptr(k + 1, 1), ldb, AP.ptr(kc + 1), 1,
             one, B.ptr(k, 1), ldb);
        Gemv('T', n - k, nrhs, -one, B.ptr(k + 1, 1), ldb, AP.ptr(kc - (n - k)),
             1, one, B.ptr(k - 1, 1), ldb);
      }
      // Interchange rows K and -IPIV(K).
      kp = -IPIV(k);
      if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      kc = kc - (n - k + 2);
      k = k - 2;
    }
    goto L90;
  L100:;
  }
  return info;
}

template <typename T>
blasint Sptri(char uplo, blasint n, T* ap, const blasint* ipiv, T* work) {
  const T one = T(1);
  const T zero = T(0);
  const Vector<T> AP(ap);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint j, k, kc, kcnext, kp, kpc, kstep, kx, npp;
  bool upper;
  T ak, akkp1, akp1, d, t, temp;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  }
  if (info != 0) {
    Xerbla<T>("SPTRI", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    kp = n * (n + 1) / 2;
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && AP(kp) == zero) return info;
      kp = kp - info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    kp = 1;
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && AP(kp) == zero) return info;
      kp = kp + n - info + 1;
    }
  }
  info = 0;
  if (upper) {
    // Compute inv(A) from the factorization A = U*D*U**T.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    k = 1;
    kc = 1;
  L30:
    // If K > N, exit from loop.
    if (k > n) goto L50;
    kcnext = kc + k;
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Invert the diagonal block.
      AP(kc + k - 1) = one / AP(kc + k - 1);
      // Compute column K of the inverse.
      if (k > 1) {
        Copy(k - 1, AP.ptr(kc), 1, work, 1);
        Spmv(uplo, k - 1, -one, ap, work, 1, zero, AP.ptr(kc), 1);
        AP(kc + k - 1) = AP(kc + k - 1) - Dotu(k - 1, work, 1, AP.ptr(kc), 1);
      }
      kstep = 1;
    } else {
      // 2 x 2 diagonal block
      // Invert the diagonal block.
      t = AP(kcnext + k - 1);
      ak = AP(kc + k - 1) / t;
      akp1 = AP(kcnext + k) / t;
      akkp1 = AP(kcnext + k - 1) / t;
      d = t * (ak * akp1 - one);
      AP(kc + k - 1) = akp1 / d;
      AP(kcnext + k) = ak / d;
      AP(kcnext + k - 1) = -akkp1 / d;
      // Compute columns K and K+1 of the inverse.
      if (k > 1) {
        Copy(k - 1, AP.ptr(kc), 1, work, 1);
        Spmv(uplo, k - 1, -one, ap, work, 1, zero, AP.ptr(kc), 1);
        AP(kc + k - 1) = AP(kc + k - 1) - Dotu(k - 1, work, 1, AP.ptr(kc), 1);
        AP(kcnext + k - 1) =
            AP(kcnext + k - 1) - Dotu(k - 1, AP.ptr(kc), 1, AP.ptr(kcnext), 1);
        Copy(k - 1, AP.ptr(kcnext), 1, work, 1);
        Spmv(uplo, k - 1, -one, ap, work, 1, zero, AP.ptr(kcnext), 1);
        AP(kcnext + k) =
            AP(kcnext + k) - Dotu(k - 1, work, 1, AP.ptr(kcnext), 1);
      }
      kstep = 2;
      kcnext = kcnext + k + 1;
    }
    kp = std::abs(IPIV(k));
    if (kp != k) {
      // Interchange rows and columns K and KP in the leading
      // submatrix A(1:k+1,1:k+1)
      kpc = (kp - 1) * kp / 2 + 1;
      Swap(kp - 1, AP.ptr(kc), 1, AP.ptr(kpc), 1);
      kx = kpc + kp - 1;
      for (j = kp + 1; j <= k - 1; ++j) {
        kx = kx + j - 1;
        temp = AP(kc + j - 1);
        AP(kc + j - 1) = AP(kx);
        AP(kx) = temp;
      }
      temp = AP(kc + k - 1);
      AP(kc + k - 1) = AP(kpc + kp - 1);
      AP(kpc + kp - 1) = temp;
      if (kstep == 2) {
        temp = AP(kc + k + k - 1);
        AP(kc + k + k - 1) = AP(kc + k + kp - 1);
        AP(kc + k + kp - 1) = temp;
      }
    }
    k = k + kstep;
    kc = kcnext;
    goto L30;
  L50:;
  } else {
    // Compute inv(A) from the factorization A = L*D*L**T.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2, depending on the size of the diagonal blocks.
    npp = n * (n + 1) / 2;
    k = n;
    kc = npp;
  L60:
    // If K < 1, exit from loop.
    if (k < 1) goto L80;
    kcnext = kc - (n - k + 2);
    if (IPIV(k) > 0) {
      // 1 x 1 diagonal block
      // Invert the diagonal block.
      AP(kc) = one / AP(kc);
      // Compute column K of the inverse.
      if (k < n) {
        Copy(n - k, AP.ptr(kc + 1), 1, work, 1);
        Spmv(uplo, n - k, -one, AP.ptr(kc + n - k + 1), work, 1, zero,
             AP.ptr(kc + 1), 1);
        AP(kc) = AP(kc) - Dotu(n - k, work, 1, AP.ptr(kc + 1), 1);
      }
      kstep = 1;
    } else {
      // 2 x 2 diagonal block
      // Invert the diagonal block.
      t = AP(kcnext + 1);
      ak = AP(kcnext) / t;
      akp1 = AP(kc) / t;
      akkp1 = AP(kcnext + 1) / t;
      d = t * (ak * akp1 - one);
      AP(kcnext) = akp1 / d;
      AP(kc) = ak / d;
      AP(kcnext + 1) = -akkp1 / d;
      // Compute columns K-1 and K of the inverse.
      if (k < n) {
        Copy(n - k, AP.ptr(kc + 1), 1, work, 1);
        Spmv(uplo, n - k, -one, AP.ptr(kc + (n - k + 1)), work, 1, zero,
             AP.ptr(kc + 1), 1);
        AP(kc) = AP(kc) - Dotu(n - k, work, 1, AP.ptr(kc + 1), 1);
        AP(kcnext + 1) = AP(kcnext + 1) -
                         Dotu(n - k, AP.ptr(kc + 1), 1, AP.ptr(kcnext + 2), 1);
        Copy(n - k, AP.ptr(kcnext + 2), 1, work, 1);
        Spmv(uplo, n - k, -one, AP.ptr(kc + (n - k + 1)), work, 1, zero,
             AP.ptr(kcnext + 2), 1);
        AP(kcnext) = AP(kcnext) - Dotu(n - k, work, 1, AP.ptr(kcnext + 2), 1);
      }
      kstep = 2;
      kcnext = kcnext - (n - k + 3);
    }
    kp = std::abs(IPIV(k));
    if (kp != k) {
      // Interchange rows and columns K and KP in the trailing
      // submatrix A(k-1:n,k-1:n)
      kpc = npp - (n - kp + 1) * (n - kp + 2) / 2 + 1;
      if (kp < n) Swap(n - kp, AP.ptr(kc + kp - k + 1), 1, AP.ptr(kpc + 1), 1);
      kx = kc + kp - k;
      for (j = k + 1; j <= kp - 1; ++j) {
        kx = kx + n - j + 1;
        temp = AP(kc + j - k);
        AP(kc + j - k) = AP(kx);
        AP(kx) = temp;
      }
      temp = AP(kc);
      AP(kc) = AP(kpc);
      AP(kpc) = temp;
      if (kstep == 2) {
        temp = AP(kc - n + k - 1);
        AP(kc - n + k - 1) = AP(kc - n + kp - 1);
        AP(kc - n + kp - 1) = temp;
      }
    }
    k = k - kstep;
    kc = kcnext;
    goto L60;
  L80:;
  }
  return info;
}

template <typename T>
blasint Spsv(char uplo, blasint n, blasint nrhs, T* ap, blasint* ipiv, T* b,
             blasint ldb) {
  const Vector<T> AP(ap);
  const Matrix<T> B(b, ldb);
  const Vector<blasint> IPIV(ipiv);
  blasint info = 0;
  if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -7;
  }
  if (info != 0) {
    Xerbla<T>("SPSV", -info);
    return info;
  }
  // Compute the factorization A = U*D*U**T or A = L*D*L**T.
  info = Sptrf(uplo, n, ap, ipiv);
  if (info == 0) {
    // Solve the system A*X = B, overwriting B with X.
    info = Sptrs(uplo, n, nrhs, ap, ipiv, b, ldb);
  }
  return info;
}

template <typename T>
blasint Spcon(char uplo, blasint n, const T* ap, const blasint* ipiv,
              RealT<T> anorm, RealT<T>* rcond_out, T* work, blasint* iwork) {
  using R = RealT<T>;
  const auto lacn2 = [&](T* v, T* xv, R* est, blasint* kase_p, blasint* save) {
    if constexpr (IsComplex<T>::value) {
      Lacn2(n, v, xv, est, kase_p, save);
    } else {
      Lacn2(n, v, xv, iwork, est, kase_p, save);
    }
  };
  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const T> AP(ap);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<T> WORK(work);
  blasint i, ip, kase;
  bool upper;
  R ainvnm;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (anorm < zero) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("SPCON", -info);
    return info;
  }
  // Quick return if possible
  *rcond_out = zero;
  if (n == 0) {
    *rcond_out = one;
    return info;
  } else if (anorm <= zero) {
    return info;
  }
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    ip = n * (n + 1) / 2;
    for (i = n; i >= 1; --i) {
      if (IPIV(i) > 0 && AP(ip) == zero) return info;
      ip = ip - i;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    ip = 1;
    for (i = 1; i <= n; ++i) {
      if (IPIV(i) > 0 && AP(ip) == zero) return info;
      ip = ip + n - i + 1;
    }
  }
  // Estimate the 1-norm of the inverse.
  kase = 0;
L30:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    // Multiply by inv(L*D*L**T) or inv(U*D*U**T).
    info = Sptrs(uplo, n, 1, ap, ipiv, work, n);
    goto L30;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint Sprfs(char uplo, blasint n, blasint nrhs, const T* ap, const T* afp,
              const blasint* ipiv, const T* b, blasint ldb, T* x, blasint ldx,
              RealT<T>* ferr, RealT<T>* berr, T* work, RealT<T>* rwork,
              blasint* iwork) {
  using R = RealT<T>;
  T* wk = work;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) {
    wk = work + n;
    rw = work;
  }
  const auto lacn2 = [&](T* v, T* xv, R* est, blasint* kase_p, blasint* save) {
    if constexpr (IsComplex<T>::value) {
      Lacn2(n, v, xv, est, kase_p, save);
    } else {
      Lacn2(n, v, xv, iwork, est, kase_p, save);
    }
  };
  const blasint itmax = 5;
  const R zero = R(0.0);
  const T one = T(1);
  const R two = R(2.0);
  const R three = R(3.0);
  const Vector<const T> AFP(afp);
  const Vector<const T> AP(ap);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(wk);
  const Matrix<T> X(x, ldx);
  blasint count, i, ik, j, k, kase, kk, nz;
  bool upper;
  R eps, lstres, s, safe1, safe2, safmin, xk;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -10;
  }
  if (info != 0) {
    Xerbla<T>("SPRFS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) {
    for (j = 1; j <= nrhs; ++j) {
      FERR(j) = zero;
      BERR(j) = zero;
    }
    return info;
  }
  // NZ = maximum number of nonzero elements in each row of A, plus 1
  nz = n + 1;
  eps = Lamch<R>('E');
  safmin = Lamch<R>('S');
  safe1 = nz * safmin;
  safe2 = safe1 / eps;
  // Do for each right hand side
  for (j = 1; j <= nrhs; ++j) {
    count = 1;
    lstres = three;
  L20:
    // Loop until stopping criterion is satisfied.
    // Compute residual R = B - A * X
    Copy(n, B.ptr(1, j), 1, wk, 1);
    Spmv(uplo, n, -one, ap, X.ptr(1, j), 1, one, wk, 1);
    // Compute componentwise relative backward error from formula
    // max(i) ( abs(R(i)) / ( abs(A)*abs(X) + abs(B) )(i) )
    // where abs(Z) is the componentwise absolute value of the matrix
    // or vector Z.  If the i-th component of the denominator is less
    // than SAFE2, then SAFE1 is added to the i-th components of the
    // numerator and denominator before dividing.
    for (i = 1; i <= n; ++i) {
      RWORK(i) = Cabs1(B(i, j));
    }
    // Compute abs(A)*abs(X) + abs(B).
    kk = 1;
    if (upper) {
      for (k = 1; k <= n; ++k) {
        s = zero;
        xk = Cabs1(X(k, j));
        ik = kk;
        for (i = 1; i <= k - 1; ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AP(ik)) * xk;
          s = s + Cabs1(AP(ik)) * Cabs1(X(i, j));
          ik = ik + 1;
        }
        RWORK(k) = RWORK(k) + Cabs1(AP(kk + k - 1)) * xk + s;
        kk = kk + k;
      }
    } else {
      for (k = 1; k <= n; ++k) {
        s = zero;
        xk = Cabs1(X(k, j));
        RWORK(k) = RWORK(k) + Cabs1(AP(kk)) * xk;
        ik = kk + 1;
        for (i = k + 1; i <= n; ++i) {
          RWORK(i) = RWORK(i) + Cabs1(AP(ik)) * xk;
          s = s + Cabs1(AP(ik)) * Cabs1(X(i, j));
          ik = ik + 1;
        }
        RWORK(k) = RWORK(k) + s;
        kk = kk + (n - k + 1);
      }
    }
    s = zero;
    for (i = 1; i <= n; ++i) {
      if (RWORK(i) > safe2) {
        s = Max(s, Cabs1(WORK(i)) / RWORK(i));
      } else {
        s = Max(s, (Cabs1(WORK(i)) + safe1) / (RWORK(i) + safe1));
      }
    }
    BERR(j) = s;
    // Test stopping criterion. Continue iterating if
    // 1) The residual BERR(J) is larger than machine epsilon, and
    // 2) BERR(J) decreased by at least a factor of 2 during the
    // last iteration, and
    // 3) At most ITMAX iterations tried.
    if (BERR(j) > eps && two * BERR(j) <= lstres && count <= itmax) {
      // Update solution and try again.
      info = Sptrs(uplo, n, 1, afp, ipiv, wk, n);
      Axpy(n, one, wk, 1, X.ptr(1, j), 1);
      lstres = BERR(j);
      count = count + 1;
      goto L20;
    }
    // Bound error from formula
    // norm(X - XTRUE) / norm(X) .le. FERR =
    // norm( abs(inv(A))*
    // ( abs(R) + NZ*EPS*( abs(A)*abs(X)+abs(B) ))) / norm(X)
    // where
    // norm(Z) is the magnitude of the largest component of Z
    // inv(A) is the inverse of A
    // abs(Z) is the componentwise absolute value of the matrix or
    // vector Z
    // NZ is the maximum number of nonzeros in any row of A, plus 1
    // EPS is machine epsilon
    // The i-th component of abs(R)+NZ*EPS*(abs(A)*abs(X)+abs(B))
    // is incremented by SAFE1 if the i-th component of
    // abs(A)*abs(X) + abs(B) is less than SAFE2.
    // Use ZLACN2 to estimate the infinity-norm of the matrix
    // inv(A) * diag(W),
    // where W = abs(R) + NZ*EPS*( abs(A)*abs(X)+abs(B) )))
    for (i = 1; i <= n; ++i) {
      if (RWORK(i) > safe2) {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i);
      } else {
        RWORK(i) = Cabs1(WORK(i)) + nz * eps * RWORK(i) + safe1;
      }
    }
    kase = 0;
  L100:
    lacn2(WORK.ptr(n + 1), wk, FERR.ptr(j), &kase, isave);
    if (kase != 0) {
      if (kase == 1) {
        // Multiply by diag(W)*inv(A**T).
        info = Sptrs(uplo, n, 1, afp, ipiv, wk, n);
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
      } else if (kase == 2) {
        // Multiply by inv(A)*diag(W).
        for (i = 1; i <= n; ++i) {
          WORK(i) = RWORK(i) * WORK(i);
        }
        info = Sptrs(uplo, n, 1, afp, ipiv, wk, n);
      }
      goto L100;
    }
    // Normalize error.
    lstres = zero;
    for (i = 1; i <= n; ++i) {
      lstres = Max(lstres, Cabs1(X(i, j)));
    }
    if (lstres != zero) FERR(j) = FERR(j) / lstres;
  }
  return info;
}

template <typename T>
blasint Spsvx(char fact, char uplo, blasint n, blasint nrhs, const T* ap,
              T* afp, blasint* ipiv, const T* b, blasint ldb, T* x, blasint ldx,
              RealT<T>* rcond_out, RealT<T>* ferr, RealT<T>* berr, T* work,
              RealT<T>* rwork, blasint* iwork) {
  using R = RealT<T>;
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) rw = work;
  const R zero = R(0.0);
  const Vector<T> AFP(afp);
  const Vector<const T> AP(ap);
  const Matrix<const T> B(b, ldb);
  const Vector<R> BERR(berr);
  const Vector<R> FERR(ferr);
  const Vector<blasint> IPIV(ipiv);
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(work);
  const Matrix<T> X(x, ldx);
  bool nofact;
  R anorm;
  blasint info = 0;
  nofact = Lsame(fact, 'N');
  if (!nofact && !Lsame(fact, 'F')) {
    info = -1;
  } else if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (nrhs < 0) {
    info = -4;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -9;
  } else if (ldx < Max<blasint>(1, n)) {
    info = -11;
  }
  if (info != 0) {
    Xerbla<T>("SPSVX", -info);
    return info;
  }
  if (nofact) {
    // Compute the factorization A = U*D*U**T or A = L*D*L**T.
    Copy(n * (n + 1) / 2, ap, 1, afp, 1);
    info = Sptrf(uplo, n, afp, ipiv);
    // Return if INFO is non-zero.
    if (info > 0) {
      *rcond_out = zero;
      return info;
    }
  }
  // Compute the norm of the matrix A.
  anorm = Lansp('I', uplo, n, ap, rw);
  // Compute the reciprocal of the condition number of A.
  info = Spcon(uplo, n, afp, ipiv, anorm, rcond_out, work, iwork);
  // Compute the solution vectors X.
  Lacpy('F', n, nrhs, b, ldb, x, ldx);
  info = Sptrs(uplo, n, nrhs, afp, ipiv, x, ldx);
  // Use iterative refinement to improve the computed solutions and
  // compute error bounds and backward error estimates for them.
  info = Sprfs(uplo, n, nrhs, ap, afp, ipiv, b, ldb, x, ldx, ferr, berr, work,
               rwork, iwork);
  // Set INFO = N+1 if the matrix is singular to working precision.
  if (*rcond_out < Lamch<R>('E')) info = n + 1;
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                          \
  template blasint Sptrf<T>(char, blasint, T*, blasint*);                      \
  template blasint Sptrs<T>(char, blasint, blasint, const T*, const blasint*,  \
                            T*, blasint);                                      \
  template blasint Sptri<T>(char, blasint, T*, const blasint*, T*);            \
  template blasint Spsv<T>(char, blasint, blasint, T*, blasint*, T*, blasint); \
  template blasint Spcon<T>(char, blasint, const T*, const blasint*, RealT<T>, \
                            RealT<T>*, T*, blasint*);                          \
  template blasint Sprfs<T>(char, blasint, blasint, const T*, const T*,        \
                            const blasint*, const T*, blasint, T*, blasint,    \
                            RealT<T>*, RealT<T>*, T*, RealT<T>*, blasint*);    \
  template blasint Spsvx<T>(                                                   \
      char, char, blasint, blasint, const T*, T*, blasint*, const T*, blasint, \
      T*, blasint, RealT<T>*, RealT<T>*, RealT<T>*, T*, RealT<T>*, blasint*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void ssptrf_(const char* uplo, const hwyblas_int* n, float* ap,
                         hwyblas_int* ipiv, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrf<float>(*uplo, *n, ap, ipiv);
}

HWYBLAS_API void dsptrf_(const char* uplo, const hwyblas_int* n, double* ap,
                         hwyblas_int* ipiv, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrf<double>(*uplo, *n, ap, ipiv);
}

HWYBLAS_API void csptrf_(const char* uplo, const hwyblas_int* n, float* ap,
                         hwyblas_int* ipiv, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrf<c32>(*uplo, *n, As<c32>(ap), ipiv);
}

HWYBLAS_API void zsptrf_(const char* uplo, const hwyblas_int* n, double* ap,
                         hwyblas_int* ipiv, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrf<c64>(*uplo, *n, As<c64>(ap), ipiv);
}

HWYBLAS_API void ssptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap,
                         const hwyblas_int* ipiv, float* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrs<float>(*uplo, *n, *nrhs, ap, ipiv, b, *ldb);
}

HWYBLAS_API void dsptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap,
                         const hwyblas_int* ipiv, double* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrs<double>(*uplo, *n, *nrhs, ap, ipiv, b, *ldb);
}

HWYBLAS_API void csptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap,
                         const hwyblas_int* ipiv, float* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrs<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(ap)),
                             ipiv, As<c32>(b), *ldb);
}

HWYBLAS_API void zsptrs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap,
                         const hwyblas_int* ipiv, double* b,
                         const hwyblas_int* ldb, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sptrs<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(ap)),
                             ipiv, As<c64>(b), *ldb);
}

HWYBLAS_API void ssptri_(const char* uplo, const hwyblas_int* n, float* ap,
                         const hwyblas_int* ipiv, float* work,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sptri<float>(*uplo, *n, ap, ipiv, work);
}

HWYBLAS_API void dsptri_(const char* uplo, const hwyblas_int* n, double* ap,
                         const hwyblas_int* ipiv, double* work,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sptri<double>(*uplo, *n, ap, ipiv, work);
}

HWYBLAS_API void csptri_(const char* uplo, const hwyblas_int* n, float* ap,
                         const hwyblas_int* ipiv, float* work,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sptri<c32>(*uplo, *n, As<c32>(ap), ipiv, As<c32>(work));
}

HWYBLAS_API void zsptri_(const char* uplo, const hwyblas_int* n, double* ap,
                         const hwyblas_int* ipiv, double* work,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sptri<c64>(*uplo, *n, As<c64>(ap), ipiv, As<c64>(work));
}

HWYBLAS_API void sspsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, float* ap, hwyblas_int* ipiv,
                        float* b, const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info = lapack::Spsv<float>(*uplo, *n, *nrhs, ap, ipiv, b, *ldb);
}

HWYBLAS_API void dspsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, double* ap, hwyblas_int* ipiv,
                        double* b, const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info = lapack::Spsv<double>(*uplo, *n, *nrhs, ap, ipiv, b, *ldb);
}

HWYBLAS_API void cspsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, float* ap, hwyblas_int* ipiv,
                        float* b, const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info =
      lapack::Spsv<c32>(*uplo, *n, *nrhs, As<c32>(ap), ipiv, As<c32>(b), *ldb);
}

HWYBLAS_API void zspsv_(const char* uplo, const hwyblas_int* n,
                        const hwyblas_int* nrhs, double* ap, hwyblas_int* ipiv,
                        double* b, const hwyblas_int* ldb, hwyblas_int* info,
                        size_t /*uplo_len*/) {
  *info =
      lapack::Spsv<c64>(*uplo, *n, *nrhs, As<c64>(ap), ipiv, As<c64>(b), *ldb);
}

HWYBLAS_API void sspcon_(const char* uplo, const hwyblas_int* n,
                         const float* ap, const hwyblas_int* ipiv,
                         const float* anorm, float* rcond, float* work,
                         hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Spcon<float>(*uplo, *n, ap, ipiv, *anorm, rcond, work, iwork);
}

HWYBLAS_API void dspcon_(const char* uplo, const hwyblas_int* n,
                         const double* ap, const hwyblas_int* ipiv,
                         const double* anorm, double* rcond, double* work,
                         hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info =
      lapack::Spcon<double>(*uplo, *n, ap, ipiv, *anorm, rcond, work, iwork);
}

HWYBLAS_API void cspcon_(const char* uplo, const hwyblas_int* n,
                         const float* ap, const hwyblas_int* ipiv,
                         const float* anorm, float* rcond, float* work,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Spcon<c32>(*uplo, *n, As<c32>(const_cast<float*>(ap)), ipiv,
                             *anorm, rcond, As<c32>(work), nullptr);
}

HWYBLAS_API void zspcon_(const char* uplo, const hwyblas_int* n,
                         const double* ap, const hwyblas_int* ipiv,
                         const double* anorm, double* rcond, double* work,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Spcon<c64>(*uplo, *n, As<c64>(const_cast<double*>(ap)), ipiv,
                             *anorm, rcond, As<c64>(work), nullptr);
}

HWYBLAS_API void ssprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap,
                         const float* afp, const hwyblas_int* ipiv,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sprfs<float>(*uplo, *n, *nrhs, ap, afp, ipiv, b, *ldb, x,
                               *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dsprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap,
                         const double* afp, const hwyblas_int* ipiv,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, hwyblas_int* iwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sprfs<double>(*uplo, *n, *nrhs, ap, afp, ipiv, b, *ldb, x,
                                *ldx, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void csprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const float* ap,
                         const float* afp, const hwyblas_int* ipiv,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* ferr, float* berr,
                         float* work, float* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sprfs<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(ap)),
                             As<c32>(const_cast<float*>(afp)), ipiv,
                             As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x),
                             *ldx, ferr, berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zsprfs_(const char* uplo, const hwyblas_int* n,
                         const hwyblas_int* nrhs, const double* ap,
                         const double* afp, const hwyblas_int* ipiv,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* ferr, double* berr,
                         double* work, double* rwork, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Sprfs<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(ap)),
                             As<c64>(const_cast<double*>(afp)), ipiv,
                             As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x),
                             *ldx, ferr, berr, As<c64>(work), rwork, nullptr);
}

HWYBLAS_API void sspsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* ap, float* afp, hwyblas_int* ipiv,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/) {
  *info =
      lapack::Spsvx<float>(*fact, *uplo, *n, *nrhs, ap, afp, ipiv, b, *ldb, x,
                           *ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void dspsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* ap, double* afp, hwyblas_int* ipiv,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, hwyblas_int* iwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/) {
  *info =
      lapack::Spsvx<double>(*fact, *uplo, *n, *nrhs, ap, afp, ipiv, b, *ldb, x,
                            *ldx, rcond, ferr, berr, work, nullptr, iwork);
}

HWYBLAS_API void cspsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const float* ap, float* afp, hwyblas_int* ipiv,
                         const float* b, const hwyblas_int* ldb, float* x,
                         const hwyblas_int* ldx, float* rcond, float* ferr,
                         float* berr, float* work, float* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/) {
  *info = lapack::Spsvx<c32>(
      *fact, *uplo, *n, *nrhs, As<c32>(const_cast<float*>(ap)), As<c32>(afp),
      ipiv, As<c32>(const_cast<float*>(b)), *ldb, As<c32>(x), *ldx, rcond, ferr,
      berr, As<c32>(work), rwork, nullptr);
}

HWYBLAS_API void zspsvx_(const char* fact, const char* uplo,
                         const hwyblas_int* n, const hwyblas_int* nrhs,
                         const double* ap, double* afp, hwyblas_int* ipiv,
                         const double* b, const hwyblas_int* ldb, double* x,
                         const hwyblas_int* ldx, double* rcond, double* ferr,
                         double* berr, double* work, double* rwork,
                         hwyblas_int* info, size_t /*fact_len*/,
                         size_t /*uplo_len*/) {
  *info = lapack::Spsvx<c64>(
      *fact, *uplo, *n, *nrhs, As<c64>(const_cast<double*>(ap)), As<c64>(afp),
      ipiv, As<c64>(const_cast<double*>(b)), *ldb, As<c64>(x), *ldx, rcond,
      ferr, berr, As<c64>(work), rwork, nullptr);
}

}  // extern "C"
