// The bounded Bunch-Kaufman factorization with the off-diagonal of D in a
// separate array E: xSYTF2_RK, xLASYF_RK, xSYTRF_RK and the xHE routines.
//
// Derived from LAPACK 3.12.1, Copyright (c) 1992-2023 The University of
// Tennessee and The University of Tennessee Research Foundation, The
// University of California Berkeley, and The University of Colorado Denver.
// Modified BSD license, see LICENSE-LAPACK.
#include <cmath>
#include <cstdlib>

#include "hwyblas/lapack.h"
#include "src/lapack/blas.h"
#include "src/lapack/lapack_common.h"
#include "src/lapack/lapack_routines.h"

namespace hwyblas {
namespace lapack {

template <typename T>
blasint Sytf2Rk(char uplo, blasint n, T* a, blasint lda, T* e, blasint* ipiv) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R one = R(1.0);
  const R eight = R(8.0);
  const R sevten = R(17.0);
  const T cone = T(1);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  blasint i, ii, imax = 0, itemp, j, jmax = 0, k, kk, kp, kstep, p;
  bool done, upper;
  R absakk, alpha, colmax, dtemp, rowmax, sfmin;
  T d11, d12, d21, d22, t, wk, wkm1, wkp1;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("SYTF2_RK", -info);
    return info;
  }
  // Initialize ALPHA for use in choosing pivot block size.
  alpha = (one + std::sqrt(sevten)) / eight;
  // Compute machine safe minimum
  sfmin = Lamch<R>('S');
  if (upper) {
    // Factorize A as U*D*U**T using the upper triangle of A
    // Initialize the first entry of array E, where superdiagonal
    // elements of D are stored
    if (n > 0) E(1) = czero;  // Not for N = 0.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2
    k = n;
  L10:
    // If K < 1, exit from loop
    if (k < 1) goto L34;
    kstep = 1;
    p = k;
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = Cabs1(A(k, k));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k > 1) {
      imax = Iamax(k - 1, A.ptr(1, k), 1);
      colmax = Cabs1(A(imax, k));
    } else {
      colmax = zero;
    }
    if ((Max(absakk, colmax) == zero)) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      // Set E( K ) to zero
      if (k > 1) E(k) = czero;
    } else {
      // Test for interchange
      // Equivalent to testing for (used to handle NaN and Inf)
      // ABSAKK.GE.ALPHA*COLMAX
      if (!(absakk < alpha * colmax)) {
        // no interchange,
        // use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L12:
        // Begin pivot search loop body
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = imax + Iamax(k - imax, A.ptr(imax, imax + 1), lda);
          rowmax = Cabs1(A(imax, jmax));
        } else {
          rowmax = zero;
        }
        if (imax > 1) {
          itemp = Iamax(imax - 1, A.ptr(1, imax), 1);
          dtemp = Cabs1(A(itemp, imax));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Equivalent to testing for (used to handle NaN and Inf)
        // ABS( A( IMAX, IMAX ) ).GE.ALPHA*ROWMAX
        if (!(Cabs1(A(imax, imax)) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          done = true;
          // Equivalent to testing for ROWMAX .EQ. COLMAX,
          // used to handle NaN and Inf
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K+1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
        } else {
          // Pivot NOT found, set variables and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
        }
        // End pivot search loop body
        if (!done) goto L12;
      }
      // Swap TWO rows and TWO columns
      // First swap
      if ((kstep == 2) && (p != k)) {
        // Interchange rows and column K and P in the leading
        // submatrix A(1:k,1:k) if we have a 2-by-2 pivot
        if (p > 1) Swap(p - 1, A.ptr(1, k), 1, A.ptr(1, p), 1);
        if (p < (k - 1))
          Swap(k - p - 1, A.ptr(p + 1, k), 1, A.ptr(p, p + 1), lda);
        t = A(k, k);
        A(k, k) = A(p, p);
        A(p, p) = t;
        // Convert upper triangle of A into U form by applying
        // the interchanges in columns k+1:N.
        if (k < n) Swap(n - k, A.ptr(k, k + 1), lda, A.ptr(p, k + 1), lda);
      }
      // Second swap
      kk = k - kstep + 1;
      if (kp != kk) {
        // Interchange rows and columns KK and KP in the leading
        // submatrix A(1:k,1:k)
        if (kp > 1) Swap(kp - 1, A.ptr(1, kk), 1, A.ptr(1, kp), 1);
        if ((kk > 1) && (kp < (kk - 1)))
          Swap(kk - kp - 1, A.ptr(kp + 1, kk), 1, A.ptr(kp, kp + 1), lda);
        t = A(kk, kk);
        A(kk, kk) = A(kp, kp);
        A(kp, kp) = t;
        if (kstep == 2) {
          t = A(k - 1, k);
          A(k - 1, k) = A(kp, k);
          A(kp, k) = t;
        }
        // Convert upper triangle of A into U form by applying
        // the interchanges in columns k+1:N.
        if (k < n) Swap(n - k, A.ptr(kk, k + 1), lda, A.ptr(kp, k + 1), lda);
      }
      // Update the leading submatrix
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k now holds
        // W(k) = U(k)*D(k)
        // where U(k) is the k-th column of U
        if (k > 1) {
          // Perform a rank-1 update of A(1:k-1,1:k-1) and
          // store U(k) in column k
          if (Cabs1(A(k, k)) >= sfmin) {
            // Perform a rank-1 update of A(1:k-1,1:k-1) as
            // A := A - U(k)*D(k)*U(k)**T
            // = A - W(k)*1/D(k)*W(k)**T
            d11 = cone / A(k, k);
            Syr(uplo, k - 1, -d11, A.ptr(1, k), 1, a, lda);
            // Store U(k) in column k
            Scal(k - 1, d11, A.ptr(1, k), 1);
          } else {
            // Store L(k) in column K
            d11 = A(k, k);
            for (ii = 1; ii <= k - 1; ++ii) {
              A(ii, k) = A(ii, k) / d11;
            }
            // Perform a rank-1 update of A(k+1:n,k+1:n) as
            // A := A - U(k)*D(k)*U(k)**T
            // = A - W(k)*(1/D(k))*W(k)**T
            // = A - (W(k)/D(k))*(D(k))*(W(k)/D(K))**T
            Syr(uplo, k - 1, -d11, A.ptr(1, k), 1, a, lda);
          }
          // Store the superdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns k and k-1 now hold
        // ( W(k-1) W(k) ) = ( U(k-1) U(k) )*D(k)
        // where U(k) and U(k-1) are the k-th and (k-1)-th columns
        // of U
        // Perform a rank-2 update of A(1:k-2,1:k-2) as
        // A := A - ( U(k-1) U(k) )*D(k)*( U(k-1) U(k) )**T
        // = A - ( ( A(k-1)A(k) )*inv(D(k)) ) * ( A(k-1)A(k) )**T
        // and store L(k) and L(k+1) in columns k and k+1
        if (k > 2) {
          d12 = A(k - 1, k);
          d22 = A(k - 1, k - 1) / d12;
          d11 = A(k, k) / d12;
          t = cone / (d11 * d22 - cone);
          for (j = k - 2; j >= 1; --j) {
            wkm1 = t * (d11 * A(j, k - 1) - A(j, k));
            wk = t * (d22 * A(j, k) - A(j, k - 1));
            for (i = j; i >= 1; --i) {
              A(i, j) =
                  A(i, j) - (A(i, k) / d12) * wk - (A(i, k - 1) / d12) * wkm1;
            }
            // Store U(k) and U(k-1) in cols k and k-1 for row J
            A(j, k) = wk / d12;
            A(j, k - 1) = wkm1 / d12;
          }
        }
        // Copy superdiagonal elements of D(K) to E(K) and
        // ZERO out superdiagonal entry of A
        E(k) = A(k - 1, k);
        E(k - 1) = czero;
        A(k - 1, k) = czero;
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k - 1) = -kp;
    }
    // Decrease K and return to the start of the main loop
    k = k - kstep;
    goto L10;
  L34:;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
    // Initialize the unused last entry of the subdiagonal array E.
    if (n > 0) E(n) = czero;  // Not for N = 0.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2
    k = 1;
  L40:
    // If K > N, exit from loop
    if (k > n) goto L64;
    kstep = 1;
    p = k;
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = Cabs1(A(k, k));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k < n) {
      imax = k + Iamax(n - k, A.ptr(k + 1, k), 1);
      colmax = Cabs1(A(imax, k));
    } else {
      colmax = zero;
    }
    if ((Max(absakk, colmax) == zero)) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      // Set E( K ) to zero
      if (k < n) E(k) = czero;
    } else {
      // Test for interchange
      // Equivalent to testing for (used to handle NaN and Inf)
      // ABSAKK.GE.ALPHA*COLMAX
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L42:
        // Begin pivot search loop body
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = k - 1 + Iamax(imax - k, A.ptr(imax, k), lda);
          rowmax = Cabs1(A(imax, jmax));
        } else {
          rowmax = zero;
        }
        if (imax < n) {
          itemp = imax + Iamax(n - imax, A.ptr(imax + 1, imax), 1);
          dtemp = Cabs1(A(itemp, imax));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Equivalent to testing for (used to handle NaN and Inf)
        // ABS( A( IMAX, IMAX ) ).GE.ALPHA*ROWMAX
        if (!(Cabs1(A(imax, imax)) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          done = true;
          // Equivalent to testing for ROWMAX .EQ. COLMAX,
          // used to handle NaN and Inf
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K+1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
        } else {
          // Pivot NOT found, set variables and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
        }
        // End pivot search loop body
        if (!done) goto L42;
      }
      // Swap TWO rows and TWO columns
      // First swap
      if ((kstep == 2) && (p != k)) {
        // Interchange rows and column K and P in the trailing
        // submatrix A(k:n,k:n) if we have a 2-by-2 pivot
        if (p < n) Swap(n - p, A.ptr(p + 1, k), 1, A.ptr(p + 1, p), 1);
        if (p > (k + 1))
          Swap(p - k - 1, A.ptr(k + 1, k), 1, A.ptr(p, k + 1), lda);
        t = A(k, k);
        A(k, k) = A(p, p);
        A(p, p) = t;
        // Convert lower triangle of A into L form by applying
        // the interchanges in columns 1:k-1.
        if (k > 1) Swap(k - 1, A.ptr(k, 1), lda, A.ptr(p, 1), lda);
      }
      // Second swap
      kk = k + kstep - 1;
      if (kp != kk) {
        // Interchange rows and columns KK and KP in the trailing
        // submatrix A(k:n,k:n)
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, kk), 1, A.ptr(kp + 1, kp), 1);
        if ((kk < n) && (kp > (kk + 1)))
          Swap(kp - kk - 1, A.ptr(kk + 1, kk), 1, A.ptr(kp, kk + 1), lda);
        t = A(kk, kk);
        A(kk, kk) = A(kp, kp);
        A(kp, kp) = t;
        if (kstep == 2) {
          t = A(k + 1, k);
          A(k + 1, k) = A(kp, k);
          A(kp, k) = t;
        }
        // Convert lower triangle of A into L form by applying
        // the interchanges in columns 1:k-1.
        if (k > 1) Swap(k - 1, A.ptr(kk, 1), lda, A.ptr(kp, 1), lda);
      }
      // Update the trailing submatrix
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k now holds
        // W(k) = L(k)*D(k)
        // where L(k) is the k-th column of L
        if (k < n) {
          // Perform a rank-1 update of A(k+1:n,k+1:n) and
          // store L(k) in column k
          if (Cabs1(A(k, k)) >= sfmin) {
            // Perform a rank-1 update of A(k+1:n,k+1:n) as
            // A := A - L(k)*D(k)*L(k)**T
            // = A - W(k)*(1/D(k))*W(k)**T
            d11 = cone / A(k, k);
            Syr(uplo, n - k, -d11, A.ptr(k + 1, k), 1, A.ptr(k + 1, k + 1),
                lda);
            // Store L(k) in column k
            Scal(n - k, d11, A.ptr(k + 1, k), 1);
          } else {
            // Store L(k) in column k
            d11 = A(k, k);
            for (ii = k + 1; ii <= n; ++ii) {
              A(ii, k) = A(ii, k) / d11;
            }
            // Perform a rank-1 update of A(k+1:n,k+1:n) as
            // A := A - L(k)*D(k)*L(k)**T
            // = A - W(k)*(1/D(k))*W(k)**T
            // = A - (W(k)/D(k))*(D(k))*(W(k)/D(K))**T
            Syr(uplo, n - k, -d11, A.ptr(k + 1, k), 1, A.ptr(k + 1, k + 1),
                lda);
          }
          // Store the subdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns k and k+1 now hold
        // ( W(k) W(k+1) ) = ( L(k) L(k+1) )*D(k)
        // where L(k) and L(k+1) are the k-th and (k+1)-th columns
        // of L
        // Perform a rank-2 update of A(k+2:n,k+2:n) as
        // A := A - ( L(k) L(k+1) ) * D(k) * ( L(k) L(k+1) )**T
        // = A - ( ( A(k)A(k+1) )*inv(D(k) ) * ( A(k)A(k+1) )**T
        // and store L(k) and L(k+1) in columns k and k+1
        if (k < n - 1) {
          d21 = A(k + 1, k);
          d11 = A(k + 1, k + 1) / d21;
          d22 = A(k, k) / d21;
          t = cone / (d11 * d22 - cone);
          for (j = k + 2; j <= n; ++j) {
            // Compute  D21 * ( W(k)W(k+1) ) * inv(D(k)) for row J
            wk = t * (d11 * A(j, k) - A(j, k + 1));
            wkp1 = t * (d22 * A(j, k + 1) - A(j, k));
            // Perform a rank-2 update of A(k+2:n,k+2:n)
            for (i = j; i <= n; ++i) {
              A(i, j) =
                  A(i, j) - (A(i, k) / d21) * wk - (A(i, k + 1) / d21) * wkp1;
            }
            // Store L(k) and L(k+1) in cols k and k+1 for row J
            A(j, k) = wk / d21;
            A(j, k + 1) = wkp1 / d21;
          }
        }
        // Copy subdiagonal elements of D(K) to E(K) and
        // ZERO out subdiagonal entry of A
        E(k) = A(k + 1, k);
        E(k + 1) = czero;
        A(k + 1, k) = czero;
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k + 1) = -kp;
    }
    // Increase K and return to the start of the main loop
    k = k + kstep;
    goto L40;
  L64:;
  }
  return info;
}

template <typename T>
blasint LasyfRk(char uplo, blasint n, blasint nb, blasint* kb, T* a,
                blasint lda, T* e, blasint* ipiv, T* w, blasint ldw) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R one = R(1.0);
  const R eight = R(8.0);
  const R sevten = R(17.0);
  const T cone = T(1);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  const Matrix<T> W(w, ldw);
  blasint ii, imax = 0, itemp, j, jmax = 0, k, kk, kkw, kp, kstep, kw, p;
  bool done;
  R absakk, alpha, colmax, dtemp, rowmax, sfmin;
  T d11, d12, d21, d22, r1, t;
  blasint info = 0;
  // Initialize ALPHA for use in choosing pivot block size.
  alpha = (one + std::sqrt(sevten)) / eight;
  // Compute machine safe minimum
  sfmin = Lamch<R>('S');
  if (Lsame(uplo, 'U')) {
    // Factorize the trailing columns of A using the upper triangle
    // of A and working backwards, and compute the matrix W = U12*D
    // for use in updating A11
    // Initialize the first entry of array E, where superdiagonal
    // elements of D are stored
    if (n > 0) E(1) = czero;  // Not for N = 0.
    // K is the main loop index, decreasing from N in steps of 1 or 2
    k = n;
  L10:
    // KW is the column of W which corresponds to column K of A
    kw = nb + k - n;
    // Exit from loop
    if ((k <= n - nb + 1 && nb < n) || k < 1) goto L30;
    kstep = 1;
    p = k;
    // Copy column K of A to column KW of W and update it
    Copy(k, A.ptr(1, k), 1, W.ptr(1, kw), 1);
    if (k < n)
      Gemv('N', k, n - k, -cone, A.ptr(1, k + 1), lda, W.ptr(k, kw + 1), ldw,
           cone, W.ptr(1, kw), 1);
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = Cabs1(W(k, kw));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k > 1) {
      imax = Iamax(k - 1, W.ptr(1, kw), 1);
      colmax = Cabs1(W(imax, kw));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      Copy(k, W.ptr(1, kw), 1, A.ptr(1, k), 1);
      // Set E( K ) to zero
      if (k > 1) E(k) = czero;
    } else {
      // ============================================================
      // Test for interchange
      // Equivalent to testing for ABSAKK.GE.ALPHA*COLMAX
      // (used to handle NaN and Inf)
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L12:
        // Begin pivot search loop body
        // Copy column IMAX to column KW-1 of W and update it
        Copy(imax, A.ptr(1, imax), 1, W.ptr(1, kw - 1), 1);
        Copy(k - imax, A.ptr(imax, imax + 1), lda, W.ptr(imax + 1, kw - 1), 1);
        if (k < n)
          Gemv('N', k, n - k, -cone, A.ptr(1, k + 1), lda, W.ptr(imax, kw + 1),
               ldw, cone, W.ptr(1, kw - 1), 1);
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = imax + Iamax(k - imax, W.ptr(imax + 1, kw - 1), 1);
          rowmax = Cabs1(W(jmax, kw - 1));
        } else {
          rowmax = zero;
        }
        if (imax > 1) {
          itemp = Iamax(imax - 1, W.ptr(1, kw - 1), 1);
          dtemp = Cabs1(W(itemp, kw - 1));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Equivalent to testing for
        // CABS1( W( IMAX, KW-1 ) ).GE.ALPHA*ROWMAX
        // (used to handle NaN and Inf)
        if (!(Cabs1(W(imax, kw - 1)) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          // copy column KW-1 of W to column KW of W
          Copy(k, W.ptr(1, kw - 1), 1, W.ptr(1, kw), 1);
          done = true;
          // Equivalent to testing for ROWMAX.EQ.COLMAX,
          // (used to handle NaN and Inf)
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K-1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
        } else {
          // Pivot not found: set params and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
          // Copy updated JMAXth (next IMAXth) column to Kth of W
          Copy(k, W.ptr(1, kw - 1), 1, W.ptr(1, kw), 1);
        }
        // End pivot search loop body
        if (!done) goto L12;
      }
      // ============================================================
      kk = k - kstep + 1;
      // KKW is the column of W which corresponds to column KK of A
      kkw = nb + kk - n;
      if ((kstep == 2) && (p != k)) {
        // Copy non-updated column K to column P
        Copy(k - p, A.ptr(p + 1, k), 1, A.ptr(p, p + 1), lda);
        Copy(p, A.ptr(1, k), 1, A.ptr(1, p), 1);
        // Interchange rows K and P in last N-K+1 columns of A
        // and last N-K+2 columns of W
        Swap(n - k + 1, A.ptr(k, k), lda, A.ptr(p, k), lda);
        Swap(n - kk + 1, W.ptr(k, kkw), ldw, W.ptr(p, kkw), ldw);
      }
      // Updated column KP is already stored in column KKW of W
      if (kp != kk) {
        // Copy non-updated column KK to column KP
        A(kp, k) = A(kk, k);
        Copy(k - 1 - kp, A.ptr(kp + 1, kk), 1, A.ptr(kp, kp + 1), lda);
        Copy(kp, A.ptr(1, kk), 1, A.ptr(1, kp), 1);
        // Interchange rows KK and KP in last N-KK+1 columns
        // of A and W
        Swap(n - kk + 1, A.ptr(kk, kk), lda, A.ptr(kp, kk), lda);
        Swap(n - kk + 1, W.ptr(kk, kkw), ldw, W.ptr(kp, kkw), ldw);
      }
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column KW of W now holds
        // W(k) = U(k)*D(k)
        // where U(k) is the k-th column of U
        // Store U(k) in column k of A
        Copy(k, W.ptr(1, kw), 1, A.ptr(1, k), 1);
        if (k > 1) {
          if (Cabs1(A(k, k)) >= sfmin) {
            r1 = cone / A(k, k);
            Scal(k - 1, r1, A.ptr(1, k), 1);
          } else if (A(k, k) != czero) {
            for (ii = 1; ii <= k - 1; ++ii) {
              A(ii, k) = A(ii, k) / A(k, k);
            }
          }
          // Store the superdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns KW and KW-1 of W now
        // hold
        // ( W(k-1) W(k) ) = ( U(k-1) U(k) )*D(k)
        // where U(k) and U(k-1) are the k-th and (k-1)-th columns
        // of U
        if (k > 2) {
          // Store U(k) and U(k-1) in columns k and k-1 of A
          d12 = W(k - 1, kw);
          d11 = W(k, kw) / d12;
          d22 = W(k - 1, kw - 1) / d12;
          t = cone / (d11 * d22 - cone);
          for (j = 1; j <= k - 2; ++j) {
            A(j, k - 1) = t * ((d11 * W(j, kw - 1) - W(j, kw)) / d12);
            A(j, k) = t * ((d22 * W(j, kw) - W(j, kw - 1)) / d12);
          }
        }
        // Copy diagonal elements of D(K) to A,
        // copy superdiagonal element of D(K) to E(K) and
        // ZERO out superdiagonal entry of A
        A(k - 1, k - 1) = W(k - 1, kw - 1);
        A(k - 1, k) = czero;
        A(k, k) = W(k, kw);
        E(k) = W(k - 1, kw);
        E(k - 1) = czero;
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k - 1) = -kp;
    }
    // Decrease K and return to the start of the main loop
    k = k - kstep;
    goto L10;
  L30:
    // Update the upper triangle of A11 (= A(1:k,1:k)) as
    // A11 := A11 - U12*D*U12**T = A11 - U12*W**T
    Gemmtr('U', 'N', 'T', k, n - k, -cone, A.ptr(1, k + 1), lda,
           W.ptr(1, kw + 1), ldw, cone, A.ptr(1, 1), lda);
    // Set KB to the number of columns factorized
    *kb = n - k;
  } else {
    // Factorize the leading columns of A using the lower triangle
    // of A and working forwards, and compute the matrix W = L21*D
    // for use in updating A22
    // Initialize the unused last entry of the subdiagonal array E.
    if (n > 0) E(n) = czero;  // Not for N = 0.
    // K is the main loop index, increasing from 1 in steps of 1 or 2
    k = 1;
  L70:
    // Exit from loop
    if ((k >= nb && nb < n) || k > n) goto L90;
    kstep = 1;
    p = k;
    // Copy column K of A to column K of W and update it
    Copy(n - k + 1, A.ptr(k, k), 1, W.ptr(k, k), 1);
    if (k > 1)
      Gemv('N', n - k + 1, k - 1, -cone, A.ptr(k, 1), lda, W.ptr(k, 1), ldw,
           cone, W.ptr(k, k), 1);
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = Cabs1(W(k, k));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k < n) {
      imax = k + Iamax(n - k, W.ptr(k + 1, k), 1);
      colmax = Cabs1(W(imax, k));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      Copy(n - k + 1, W.ptr(k, k), 1, A.ptr(k, k), 1);
      // Set E( K ) to zero
      if (k < n) E(k) = czero;
    } else {
      // ============================================================
      // Test for interchange
      // Equivalent to testing for ABSAKK.GE.ALPHA*COLMAX
      // (used to handle NaN and Inf)
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L72:
        // Begin pivot search loop body
        // Copy column IMAX to column K+1 of W and update it
        Copy(imax - k, A.ptr(imax, k), lda, W.ptr(k, k + 1), 1);
        Copy(n - imax + 1, A.ptr(imax, imax), 1, W.ptr(imax, k + 1), 1);
        if (k > 1)
          Gemv('N', n - k + 1, k - 1, -cone, A.ptr(k, 1), lda, W.ptr(imax, 1),
               ldw, cone, W.ptr(k, k + 1), 1);
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = k - 1 + Iamax(imax - k, W.ptr(k, k + 1), 1);
          rowmax = Cabs1(W(jmax, k + 1));
        } else {
          rowmax = zero;
        }
        if (imax < n) {
          itemp = imax + Iamax(n - imax, W.ptr(imax + 1, k + 1), 1);
          dtemp = Cabs1(W(itemp, k + 1));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Equivalent to testing for
        // CABS1( W( IMAX, K+1 ) ).GE.ALPHA*ROWMAX
        // (used to handle NaN and Inf)
        if (!(Cabs1(W(imax, k + 1)) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          // copy column K+1 of W to column K of W
          Copy(n - k + 1, W.ptr(k, k + 1), 1, W.ptr(k, k), 1);
          done = true;
          // Equivalent to testing for ROWMAX.EQ.COLMAX,
          // (used to handle NaN and Inf)
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K+1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
        } else {
          // Pivot not found: set params and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
          // Copy updated JMAXth (next IMAXth) column to Kth of W
          Copy(n - k + 1, W.ptr(k, k + 1), 1, W.ptr(k, k), 1);
        }
        // End pivot search loop body
        if (!done) goto L72;
      }
      // ============================================================
      kk = k + kstep - 1;
      if ((kstep == 2) && (p != k)) {
        // Copy non-updated column K to column P
        Copy(p - k, A.ptr(k, k), 1, A.ptr(p, k), lda);
        Copy(n - p + 1, A.ptr(p, k), 1, A.ptr(p, p), 1);
        // Interchange rows K and P in first K columns of A
        // and first K+1 columns of W
        Swap(k, A.ptr(k, 1), lda, A.ptr(p, 1), lda);
        Swap(kk, W.ptr(k, 1), ldw, W.ptr(p, 1), ldw);
      }
      // Updated column KP is already stored in column KK of W
      if (kp != kk) {
        // Copy non-updated column KK to column KP
        A(kp, k) = A(kk, k);
        Copy(kp - k - 1, A.ptr(k + 1, kk), 1, A.ptr(kp, k + 1), lda);
        Copy(n - kp + 1, A.ptr(kp, kk), 1, A.ptr(kp, kp), 1);
        // Interchange rows KK and KP in first KK columns of A and W
        Swap(kk, A.ptr(kk, 1), lda, A.ptr(kp, 1), lda);
        Swap(kk, W.ptr(kk, 1), ldw, W.ptr(kp, 1), ldw);
      }
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k of W now holds
        // W(k) = L(k)*D(k)
        // where L(k) is the k-th column of L
        // Store L(k) in column k of A
        Copy(n - k + 1, W.ptr(k, k), 1, A.ptr(k, k), 1);
        if (k < n) {
          if (Cabs1(A(k, k)) >= sfmin) {
            r1 = cone / A(k, k);
            Scal(n - k, r1, A.ptr(k + 1, k), 1);
          } else if (A(k, k) != czero) {
            for (ii = k + 1; ii <= n; ++ii) {
              A(ii, k) = A(ii, k) / A(k, k);
            }
          }
          // Store the subdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns k and k+1 of W now hold
        // ( W(k) W(k+1) ) = ( L(k) L(k+1) )*D(k)
        // where L(k) and L(k+1) are the k-th and (k+1)-th columns
        // of L
        if (k < n - 1) {
          // Store L(k) and L(k+1) in columns k and k+1 of A
          d21 = W(k + 1, k);
          d11 = W(k + 1, k + 1) / d21;
          d22 = W(k, k) / d21;
          t = cone / (d11 * d22 - cone);
          for (j = k + 2; j <= n; ++j) {
            A(j, k) = t * ((d11 * W(j, k) - W(j, k + 1)) / d21);
            A(j, k + 1) = t * ((d22 * W(j, k + 1) - W(j, k)) / d21);
          }
        }
        // Copy diagonal elements of D(K) to A,
        // copy subdiagonal element of D(K) to E(K) and
        // ZERO out subdiagonal entry of A
        A(k, k) = W(k, k);
        A(k + 1, k) = czero;
        A(k + 1, k + 1) = W(k + 1, k + 1);
        E(k) = W(k + 1, k);
        E(k + 1) = czero;
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k + 1) = -kp;
    }
    // Increase K and return to the start of the main loop
    k = k + kstep;
    goto L70;
  L90:
    // Update the lower triangle of A22 (= A(k:n,k:n)) as
    // A22 := A22 - L21*D*L21**T = A22 - L21*W**T
    Gemmtr('L', 'N', 'T', n - k + 1, k - 1, -cone, A.ptr(k, 1), lda,
           W.ptr(k, 1), ldw, cone, A.ptr(k, k), lda);
    // Set KB to the number of columns factorized
    *kb = k - 1;
  }
  return info;
}

template <typename T>
blasint SytrfRk(char uplo, blasint n, T* a, blasint lda, T* e, blasint* ipiv,
                T* work, blasint lwork) {
  Wsize lwkopt = 0, iws = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint i, iinfo, ip, k, kb, ldwork, nb, nbmin;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < 1 && !lquery) {
    info = -8;
  }
  if (info == 0) {
    // Determine the block size
    nb = Ilaenv<T>(1, "SYTRF_RK", opts, n, -1, -1, -1);
    lwkopt = Max<Wsize>(1, static_cast<Wsize>(n) * nb);
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("SYTRF_RK", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  nbmin = 2;
  ldwork = n;
  if (nb > 1 && nb < n) {
    iws = static_cast<Wsize>(ldwork) * nb;
    if (lwork < iws) {
      nb = Max<blasint>(lwork / ldwork, 1);
      nbmin = Max(2, Ilaenv<T>(2, "SYTRF_RK", opts, n, -1, -1, -1));
    }
  } else {
    iws = 1;
  }
  if (nb < nbmin) nb = n;
  if (upper) {
    // Factorize A as U*D*U**T using the upper triangle of A
    // K is the main loop index, decreasing from N to 1 in steps of
    // KB, where KB is the number of columns factorized by ZLASYF_RK;
    // KB is either NB or NB-1, or K for the last block
    k = n;
  L10:
    // If K < 1, exit from loop
    if (k < 1) goto L15;
    if (k > nb) {
      // Factorize columns k-kb+1:k of A and use blocked code to
      // update columns 1:k-kb
      iinfo = LasyfRk(uplo, k, nb, &kb, a, lda, e, ipiv, work, ldwork);
    } else {
      // Use unblocked code to factorize columns 1:k of A
      iinfo = Sytf2Rk(uplo, k, a, lda, e, ipiv);
      kb = k;
    }
    // Set INFO on the first occurrence of a zero pivot
    if (info == 0 && iinfo > 0) info = iinfo;
    // No need to adjust IPIV
    // Apply permutations to the leading panel 1:k-1
    // Read IPIV from the last block factored, i.e.
    // indices  k-kb+1:k and apply row permutations to the
    // last k+1 colunms k+1:N after that block
    // (We can do the simple loop over IPIV with decrement -1,
    // since the ABS value of IPIV( I ) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    if (k < n) {
      for (i = k; i >= (k - kb + 1); --i) {
        ip = std::abs(IPIV(i));
        if (ip != i) {
          Swap(n - k, A.ptr(i, k + 1), lda, A.ptr(ip, k + 1), lda);
        }
      }
    }
    // Decrease K and return to the start of the main loop
    k = k - kb;
    goto L10;
    // This label is the exit from main loop over K decreasing
    // from N to 1 in steps of KB
  L15:;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
    // K is the main loop index, increasing from 1 to N in steps of
    // KB, where KB is the number of columns factorized by ZLASYF_RK;
    // KB is either NB or NB-1, or N-K+1 for the last block
    k = 1;
  L20:
    // If K > N, exit from loop
    if (k > n) goto L35;
    if (k <= n - nb) {
      // Factorize columns k:k+kb-1 of A and use blocked code to
      // update columns k+kb:n
      iinfo = LasyfRk(uplo, n - k + 1, nb, &kb, A.ptr(k, k), lda, E.ptr(k),
                      IPIV.ptr(k), work, ldwork);
    } else {
      // Use unblocked code to factorize columns k:n of A
      iinfo = Sytf2Rk(uplo, n - k + 1, A.ptr(k, k), lda, E.ptr(k), IPIV.ptr(k));
      kb = n - k + 1;
    }
    // Set INFO on the first occurrence of a zero pivot
    if (info == 0 && iinfo > 0) info = iinfo + k - 1;
    // Adjust IPIV
    for (i = k; i <= k + kb - 1; ++i) {
      if (IPIV(i) > 0) {
        IPIV(i) = IPIV(i) + k - 1;
      } else {
        IPIV(i) = IPIV(i) - k + 1;
      }
    }
    // Apply permutations to the leading panel 1:k-1
    // Read IPIV from the last block factored, i.e.
    // indices  k:k+kb-1 and apply row permutations to the
    // first k-1 colunms 1:k-1 before that block
    // (We can do the simple loop over IPIV with increment 1,
    // since the ABS value of IPIV( I ) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    if (k > 1) {
      for (i = k; i <= (k + kb - 1); i += 1) {
        ip = std::abs(IPIV(i));
        if (ip != i) {
          Swap(k - 1, A.ptr(i, 1), lda, A.ptr(ip, 1), lda);
        }
      }
    }
    // Increase K and return to the start of the main loop
    k = k + kb;
    goto L20;
    // This label is the exit from main loop over K increasing
    // from 1 to N in steps of KB
  L35:;
    // End Lower
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint Hetf2Rk(char uplo, blasint n, T* a, blasint lda, T* e, blasint* ipiv) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R one = R(1.0);
  const R eight = R(8.0);
  const R sevten = R(17.0);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  blasint i, ii, imax = 0, itemp, j, jmax = 0, k, kk, kp, kstep, p;
  bool done, upper;
  R absakk, alpha, colmax, d, d11, d22, dtemp, r1, rowmax, sfmin, tt;
  T d12, d21, t, wk, wkm1, wkp1;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("HETF2_RK", -info);
    return info;
  }
  // Initialize ALPHA for use in choosing pivot block size.
  alpha = (one + std::sqrt(sevten)) / eight;
  // Compute machine safe minimum
  sfmin = Lamch<R>('S');
  if (upper) {
    // Factorize A as U*D*U**H using the upper triangle of A
    // Initialize the first entry of array E, where superdiagonal
    // elements of D are stored
    if (n > 0) E(1) = czero;  // Not for N = 0.
    // K is the main loop index, decreasing from N to 1 in steps of
    // 1 or 2
    k = n;
  L10:
    // If K < 1, exit from loop
    if (k < 1) goto L34;
    kstep = 1;
    p = k;
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = std::abs(std::real(A(k, k)));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k > 1) {
      imax = Iamax(k - 1, A.ptr(1, k), 1);
      colmax = Cabs1(A(imax, k));
    } else {
      colmax = zero;
    }
    if ((Max(absakk, colmax) == zero)) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      A(k, k) = std::real(A(k, k));
      // Set E( K ) to zero
      if (k > 1) E(k) = czero;
    } else {
      // ============================================================
      // BEGIN pivot search
      // Case(1)
      // Equivalent to testing for ABSAKK.GE.ALPHA*COLMAX
      // (used to handle NaN and Inf)
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L12:
        // BEGIN pivot search loop body
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = imax + Iamax(k - imax, A.ptr(imax, imax + 1), lda);
          rowmax = Cabs1(A(imax, jmax));
        } else {
          rowmax = zero;
        }
        if (imax > 1) {
          itemp = Iamax(imax - 1, A.ptr(1, imax), 1);
          dtemp = Cabs1(A(itemp, imax));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Case(2)
        // Equivalent to testing for
        // ABS( DBLE( W( IMAX,KW-1 ) ) ).GE.ALPHA*ROWMAX
        // (used to handle NaN and Inf)
        if (!(std::abs(std::real(A(imax, imax))) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          done = true;
          // Case(3)
          // Equivalent to testing for ROWMAX.EQ.COLMAX,
          // (used to handle NaN and Inf)
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K-1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
          // Case(4)
        } else {
          // Pivot not found: set params and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
        }
        // END pivot search loop body
        if (!done) goto L12;
      }
      // END pivot search
      // ============================================================
      // KK is the column of A where pivoting step stopped
      kk = k - kstep + 1;
      // For only a 2x2 pivot, interchange rows and columns K and P
      // in the leading submatrix A(1:k,1:k)
      if ((kstep == 2) && (p != k)) {
        // (1) Swap columnar parts
        if (p > 1) Swap(p - 1, A.ptr(1, k), 1, A.ptr(1, p), 1);
        // (2) Swap and conjugate middle parts
        for (j = p + 1; j <= k - 1; ++j) {
          t = Conj(A(j, k));
          A(j, k) = Conj(A(p, j));
          A(p, j) = t;
        }
        // (3) Swap and conjugate corner elements at row-col intersection
        A(p, k) = Conj(A(p, k));
        // (4) Swap diagonal elements at row-col intersection
        r1 = std::real(A(k, k));
        A(k, k) = std::real(A(p, p));
        A(p, p) = r1;
        // Convert upper triangle of A into U form by applying
        // the interchanges in columns k+1:N.
        if (k < n) Swap(n - k, A.ptr(k, k + 1), lda, A.ptr(p, k + 1), lda);
      }
      // For both 1x1 and 2x2 pivots, interchange rows and
      // columns KK and KP in the leading submatrix A(1:k,1:k)
      if (kp != kk) {
        // (1) Swap columnar parts
        if (kp > 1) Swap(kp - 1, A.ptr(1, kk), 1, A.ptr(1, kp), 1);
        // (2) Swap and conjugate middle parts
        for (j = kp + 1; j <= kk - 1; ++j) {
          t = Conj(A(j, kk));
          A(j, kk) = Conj(A(kp, j));
          A(kp, j) = t;
        }
        // (3) Swap and conjugate corner elements at row-col intersection
        A(kp, kk) = Conj(A(kp, kk));
        // (4) Swap diagonal elements at row-col intersection
        r1 = std::real(A(kk, kk));
        A(kk, kk) = std::real(A(kp, kp));
        A(kp, kp) = r1;
        if (kstep == 2) {
          // (*) Make sure that diagonal element of pivot is real
          A(k, k) = std::real(A(k, k));
          // (5) Swap row elements
          t = A(k - 1, k);
          A(k - 1, k) = A(kp, k);
          A(kp, k) = t;
        }
        // Convert upper triangle of A into U form by applying
        // the interchanges in columns k+1:N.
        if (k < n) Swap(n - k, A.ptr(kk, k + 1), lda, A.ptr(kp, k + 1), lda);
      } else {
        // (*) Make sure that diagonal element of pivot is real
        A(k, k) = std::real(A(k, k));
        if (kstep == 2) A(k - 1, k - 1) = std::real(A(k - 1, k - 1));
      }
      // Update the leading submatrix
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k now holds
        // W(k) = U(k)*D(k)
        // where U(k) is the k-th column of U
        if (k > 1) {
          // Perform a rank-1 update of A(1:k-1,1:k-1) and
          // store U(k) in column k
          if (std::abs(std::real(A(k, k))) >= sfmin) {
            // Perform a rank-1 update of A(1:k-1,1:k-1) as
            // A := A - U(k)*D(k)*U(k)**T
            // = A - W(k)*1/D(k)*W(k)**T
            d11 = one / std::real(A(k, k));
            Her(uplo, k - 1, -d11, A.ptr(1, k), 1, a, lda);
            // Store U(k) in column k
            Rscal(k - 1, d11, A.ptr(1, k), 1);
          } else {
            // Store L(k) in column K
            d11 = std::real(A(k, k));
            for (ii = 1; ii <= k - 1; ++ii) {
              A(ii, k) = A(ii, k) / d11;
            }
            // Perform a rank-1 update of A(k+1:n,k+1:n) as
            // A := A - U(k)*D(k)*U(k)**T
            // = A - W(k)*(1/D(k))*W(k)**T
            // = A - (W(k)/D(k))*(D(k))*(W(k)/D(K))**T
            Her(uplo, k - 1, -d11, A.ptr(1, k), 1, a, lda);
          }
          // Store the superdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns k and k-1 now hold
        // ( W(k-1) W(k) ) = ( U(k-1) U(k) )*D(k)
        // where U(k) and U(k-1) are the k-th and (k-1)-th columns
        // of U
        // Perform a rank-2 update of A(1:k-2,1:k-2) as
        // A := A - ( U(k-1) U(k) )*D(k)*( U(k-1) U(k) )**T
        // = A - ( ( A(k-1)A(k) )*inv(D(k)) ) * ( A(k-1)A(k) )**T
        // and store L(k) and L(k+1) in columns k and k+1
        if (k > 2) {
          // D = |A12|
          d = Lapy2<R>(std::real(A(k - 1, k)), std::imag(A(k - 1, k)));
          d11 = std::real(A(k, k) / d);
          d22 = std::real(A(k - 1, k - 1) / d);
          d12 = A(k - 1, k) / d;
          tt = one / (d11 * d22 - one);
          for (j = k - 2; j >= 1; --j) {
            // Compute  D21 * ( W(k)W(k+1) ) * inv(D(k)) for row J
            wkm1 = tt * (d11 * A(j, k - 1) - Conj(d12) * A(j, k));
            wk = tt * (d22 * A(j, k) - d12 * A(j, k - 1));
            // Perform a rank-2 update of A(1:k-2,1:k-2)
            for (i = j; i >= 1; --i) {
              A(i, j) = A(i, j) - (A(i, k) / d) * Conj(wk) -
                        (A(i, k - 1) / d) * Conj(wkm1);
            }
            // Store U(k) and U(k-1) in cols k and k-1 for row J
            A(j, k) = wk / d;
            A(j, k - 1) = wkm1 / d;
            // (*) Make sure that diagonal element of pivot is real
            A(j, j) = T(std::real(A(j, j)), zero);
          }
        }
        // Copy superdiagonal elements of D(K) to E(K) and
        // ZERO out superdiagonal entry of A
        E(k) = A(k - 1, k);
        E(k - 1) = czero;
        A(k - 1, k) = czero;
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k - 1) = -kp;
    }
    // Decrease K and return to the start of the main loop
    k = k - kstep;
    goto L10;
  L34:;
  } else {
    // Factorize A as L*D*L**H using the lower triangle of A
    // Initialize the unused last entry of the subdiagonal array E.
    if (n > 0) E(n) = czero;  // Not for N = 0.
    // K is the main loop index, increasing from 1 to N in steps of
    // 1 or 2
    k = 1;
  L40:
    // If K > N, exit from loop
    if (k > n) goto L64;
    kstep = 1;
    p = k;
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = std::abs(std::real(A(k, k)));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k < n) {
      imax = k + Iamax(n - k, A.ptr(k + 1, k), 1);
      colmax = Cabs1(A(imax, k));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      A(k, k) = std::real(A(k, k));
      // Set E( K ) to zero
      if (k < n) E(k) = czero;
    } else {
      // ============================================================
      // BEGIN pivot search
      // Case(1)
      // Equivalent to testing for ABSAKK.GE.ALPHA*COLMAX
      // (used to handle NaN and Inf)
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L42:
        // BEGIN pivot search loop body
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = k - 1 + Iamax(imax - k, A.ptr(imax, k), lda);
          rowmax = Cabs1(A(imax, jmax));
        } else {
          rowmax = zero;
        }
        if (imax < n) {
          itemp = imax + Iamax(n - imax, A.ptr(imax + 1, imax), 1);
          dtemp = Cabs1(A(itemp, imax));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Case(2)
        // Equivalent to testing for
        // ABS( DBLE( W( IMAX,KW-1 ) ) ).GE.ALPHA*ROWMAX
        // (used to handle NaN and Inf)
        if (!(std::abs(std::real(A(imax, imax))) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          done = true;
          // Case(3)
          // Equivalent to testing for ROWMAX.EQ.COLMAX,
          // (used to handle NaN and Inf)
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K+1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
          // Case(4)
        } else {
          // Pivot not found: set params and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
        }
        // END pivot search loop body
        if (!done) goto L42;
      }
      // END pivot search
      // ============================================================
      // KK is the column of A where pivoting step stopped
      kk = k + kstep - 1;
      // For only a 2x2 pivot, interchange rows and columns K and P
      // in the trailing submatrix A(k:n,k:n)
      if ((kstep == 2) && (p != k)) {
        // (1) Swap columnar parts
        if (p < n) Swap(n - p, A.ptr(p + 1, k), 1, A.ptr(p + 1, p), 1);
        // (2) Swap and conjugate middle parts
        for (j = k + 1; j <= p - 1; ++j) {
          t = Conj(A(j, k));
          A(j, k) = Conj(A(p, j));
          A(p, j) = t;
        }
        // (3) Swap and conjugate corner elements at row-col intersection
        A(p, k) = Conj(A(p, k));
        // (4) Swap diagonal elements at row-col intersection
        r1 = std::real(A(k, k));
        A(k, k) = std::real(A(p, p));
        A(p, p) = r1;
        // Convert lower triangle of A into L form by applying
        // the interchanges in columns 1:k-1.
        if (k > 1) Swap(k - 1, A.ptr(k, 1), lda, A.ptr(p, 1), lda);
      }
      // For both 1x1 and 2x2 pivots, interchange rows and
      // columns KK and KP in the trailing submatrix A(k:n,k:n)
      if (kp != kk) {
        // (1) Swap columnar parts
        if (kp < n) Swap(n - kp, A.ptr(kp + 1, kk), 1, A.ptr(kp + 1, kp), 1);
        // (2) Swap and conjugate middle parts
        for (j = kk + 1; j <= kp - 1; ++j) {
          t = Conj(A(j, kk));
          A(j, kk) = Conj(A(kp, j));
          A(kp, j) = t;
        }
        // (3) Swap and conjugate corner elements at row-col intersection
        A(kp, kk) = Conj(A(kp, kk));
        // (4) Swap diagonal elements at row-col intersection
        r1 = std::real(A(kk, kk));
        A(kk, kk) = std::real(A(kp, kp));
        A(kp, kp) = r1;
        if (kstep == 2) {
          // (*) Make sure that diagonal element of pivot is real
          A(k, k) = std::real(A(k, k));
          // (5) Swap row elements
          t = A(k + 1, k);
          A(k + 1, k) = A(kp, k);
          A(kp, k) = t;
        }
        // Convert lower triangle of A into L form by applying
        // the interchanges in columns 1:k-1.
        if (k > 1) Swap(k - 1, A.ptr(kk, 1), lda, A.ptr(kp, 1), lda);
      } else {
        // (*) Make sure that diagonal element of pivot is real
        A(k, k) = std::real(A(k, k));
        if (kstep == 2) A(k + 1, k + 1) = std::real(A(k + 1, k + 1));
      }
      // Update the trailing submatrix
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k of A now holds
        // W(k) = L(k)*D(k),
        // where L(k) is the k-th column of L
        if (k < n) {
          // Perform a rank-1 update of A(k+1:n,k+1:n) and
          // store L(k) in column k
          // Handle division by a small number
          if (std::abs(std::real(A(k, k))) >= sfmin) {
            // Perform a rank-1 update of A(k+1:n,k+1:n) as
            // A := A - L(k)*D(k)*L(k)**T
            // = A - W(k)*(1/D(k))*W(k)**T
            d11 = one / std::real(A(k, k));
            Her(uplo, n - k, -d11, A.ptr(k + 1, k), 1, A.ptr(k + 1, k + 1),
                lda);
            // Store L(k) in column k
            Rscal(n - k, d11, A.ptr(k + 1, k), 1);
          } else {
            // Store L(k) in column k
            d11 = std::real(A(k, k));
            for (ii = k + 1; ii <= n; ++ii) {
              A(ii, k) = A(ii, k) / d11;
            }
            // Perform a rank-1 update of A(k+1:n,k+1:n) as
            // A := A - L(k)*D(k)*L(k)**T
            // = A - W(k)*(1/D(k))*W(k)**T
            // = A - (W(k)/D(k))*(D(k))*(W(k)/D(K))**T
            Her(uplo, n - k, -d11, A.ptr(k + 1, k), 1, A.ptr(k + 1, k + 1),
                lda);
          }
          // Store the subdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns k and k+1 now hold
        // ( W(k) W(k+1) ) = ( L(k) L(k+1) )*D(k)
        // where L(k) and L(k+1) are the k-th and (k+1)-th columns
        // of L
        // Perform a rank-2 update of A(k+2:n,k+2:n) as
        // A := A - ( L(k) L(k+1) ) * D(k) * ( L(k) L(k+1) )**T
        // = A - ( ( A(k)A(k+1) )*inv(D(k) ) * ( A(k)A(k+1) )**T
        // and store L(k) and L(k+1) in columns k and k+1
        if (k < n - 1) {
          // D = |A21|
          d = Lapy2<R>(std::real(A(k + 1, k)), std::imag(A(k + 1, k)));
          d11 = std::real(A(k + 1, k + 1)) / d;
          d22 = std::real(A(k, k)) / d;
          d21 = A(k + 1, k) / d;
          tt = one / (d11 * d22 - one);
          for (j = k + 2; j <= n; ++j) {
            // Compute  D21 * ( W(k)W(k+1) ) * inv(D(k)) for row J
            wk = tt * (d11 * A(j, k) - d21 * A(j, k + 1));
            wkp1 = tt * (d22 * A(j, k + 1) - Conj(d21) * A(j, k));
            // Perform a rank-2 update of A(k+2:n,k+2:n)
            for (i = j; i <= n; ++i) {
              A(i, j) = A(i, j) - (A(i, k) / d) * Conj(wk) -
                        (A(i, k + 1) / d) * Conj(wkp1);
            }
            // Store L(k) and L(k+1) in cols k and k+1 for row J
            A(j, k) = wk / d;
            A(j, k + 1) = wkp1 / d;
            // (*) Make sure that diagonal element of pivot is real
            A(j, j) = T(std::real(A(j, j)), zero);
          }
        }
        // Copy subdiagonal elements of D(K) to E(K) and
        // ZERO out subdiagonal entry of A
        E(k) = A(k + 1, k);
        E(k + 1) = czero;
        A(k + 1, k) = czero;
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k + 1) = -kp;
    }
    // Increase K and return to the start of the main loop
    k = k + kstep;
    goto L40;
  L64:;
  }
  return info;
}

template <typename T>
blasint LahefRk(char uplo, blasint n, blasint nb, blasint* kb, T* a,
                blasint lda, T* e, blasint* ipiv, T* w, blasint ldw) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R one = R(1.0);
  const T cone = T(1);
  const R eight = R(8.0);
  const R sevten = R(17.0);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  const Matrix<T> W(w, ldw);
  blasint ii, imax = 0, itemp, j, jmax = 0, k, kk, kkw, kp, kstep, kw, p;
  bool done;
  R absakk, alpha, colmax, dtemp, r1, rowmax, sfmin, t;
  T d11, d21, d22;
  blasint info = 0;
  // Initialize ALPHA for use in choosing pivot block size.
  alpha = (one + std::sqrt(sevten)) / eight;
  // Compute machine safe minimum
  sfmin = Lamch<R>('S');
  if (Lsame(uplo, 'U')) {
    // Factorize the trailing columns of A using the upper triangle
    // of A and working backwards, and compute the matrix W = U12*D
    // for use in updating A11 (note that conjg(W) is actually stored)
    // Initialize the first entry of array E, where superdiagonal
    // elements of D are stored
    if (n > 0) E(1) = czero;  // Not for N = 0.
    // K is the main loop index, decreasing from N in steps of 1 or 2
    k = n;
  L10:
    // KW is the column of W which corresponds to column K of A
    kw = nb + k - n;
    // Exit from loop
    if ((k <= n - nb + 1 && nb < n) || k < 1) goto L30;
    kstep = 1;
    p = k;
    // Copy column K of A to column KW of W and update it
    if (k > 1) Copy(k - 1, A.ptr(1, k), 1, W.ptr(1, kw), 1);
    W(k, kw) = std::real(A(k, k));
    if (k < n) {
      Gemv('N', k, n - k, -cone, A.ptr(1, k + 1), lda, W.ptr(k, kw + 1), ldw,
           cone, W.ptr(1, kw), 1);
      W(k, kw) = std::real(W(k, kw));
    }
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = std::abs(std::real(W(k, kw)));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k > 1) {
      imax = Iamax(k - 1, W.ptr(1, kw), 1);
      colmax = Cabs1(W(imax, kw));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      A(k, k) = std::real(W(k, kw));
      if (k > 1) Copy(k - 1, W.ptr(1, kw), 1, A.ptr(1, k), 1);
      // Set E( K ) to zero
      if (k > 1) E(k) = czero;
    } else {
      // ============================================================
      // BEGIN pivot search
      // Case(1)
      // Equivalent to testing for ABSAKK.GE.ALPHA*COLMAX
      // (used to handle NaN and Inf)
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        // Lop until pivot found
        done = false;
      L12:
        // BEGIN pivot search loop body
        // Copy column IMAX to column KW-1 of W and update it
        if (imax > 1) Copy(imax - 1, A.ptr(1, imax), 1, W.ptr(1, kw - 1), 1);
        W(imax, kw - 1) = std::real(A(imax, imax));
        Copy(k - imax, A.ptr(imax, imax + 1), lda, W.ptr(imax + 1, kw - 1), 1);
        Lacgv(k - imax, W.ptr(imax + 1, kw - 1), 1);
        if (k < n) {
          Gemv('N', k, n - k, -cone, A.ptr(1, k + 1), lda, W.ptr(imax, kw + 1),
               ldw, cone, W.ptr(1, kw - 1), 1);
          W(imax, kw - 1) = std::real(W(imax, kw - 1));
        }
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = imax + Iamax(k - imax, W.ptr(imax + 1, kw - 1), 1);
          rowmax = Cabs1(W(jmax, kw - 1));
        } else {
          rowmax = zero;
        }
        if (imax > 1) {
          itemp = Iamax(imax - 1, W.ptr(1, kw - 1), 1);
          dtemp = Cabs1(W(itemp, kw - 1));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Case(2)
        // Equivalent to testing for
        // ABS( DBLE( W( IMAX,KW-1 ) ) ).GE.ALPHA*ROWMAX
        // (used to handle NaN and Inf)
        if (!(std::abs(std::real(W(imax, kw - 1))) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          // copy column KW-1 of W to column KW of W
          Copy(k, W.ptr(1, kw - 1), 1, W.ptr(1, kw), 1);
          done = true;
          // Case(3)
          // Equivalent to testing for ROWMAX.EQ.COLMAX,
          // (used to handle NaN and Inf)
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K-1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
          // Case(4)
        } else {
          // Pivot not found: set params and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
          // Copy updated JMAXth (next IMAXth) column to Kth of W
          Copy(k, W.ptr(1, kw - 1), 1, W.ptr(1, kw), 1);
        }
        // END pivot search loop body
        if (!done) goto L12;
      }
      // END pivot search
      // ============================================================
      // KK is the column of A where pivoting step stopped
      kk = k - kstep + 1;
      // KKW is the column of W which corresponds to column KK of A
      kkw = nb + kk - n;
      // Interchange rows and columns P and K.
      // Updated column P is already stored in column KW of W.
      if ((kstep == 2) && (p != k)) {
        // Copy non-updated column K to column P of submatrix A
        // at step K. No need to copy element into columns
        // K and K-1 of A for 2-by-2 pivot, since these columns
        // will be later overwritten.
        A(p, p) = std::real(A(k, k));
        Copy(k - 1 - p, A.ptr(p + 1, k), 1, A.ptr(p, p + 1), lda);
        Lacgv(k - 1 - p, A.ptr(p, p + 1), lda);
        if (p > 1) Copy(p - 1, A.ptr(1, k), 1, A.ptr(1, p), 1);
        // Interchange rows K and P in the last K+1 to N columns of A
        // (columns K and K-1 of A for 2-by-2 pivot will be
        // later overwritten). Interchange rows K and P
        // in last KKW to NB columns of W.
        if (k < n) Swap(n - k, A.ptr(k, k + 1), lda, A.ptr(p, k + 1), lda);
        Swap(n - kk + 1, W.ptr(k, kkw), ldw, W.ptr(p, kkw), ldw);
      }
      // Interchange rows and columns KP and KK.
      // Updated column KP is already stored in column KKW of W.
      if (kp != kk) {
        // Copy non-updated column KK to column KP of submatrix A
        // at step K. No need to copy element into column K
        // (or K and K-1 for 2-by-2 pivot) of A, since these columns
        // will be later overwritten.
        A(kp, kp) = std::real(A(kk, kk));
        Copy(kk - 1 - kp, A.ptr(kp + 1, kk), 1, A.ptr(kp, kp + 1), lda);
        Lacgv(kk - 1 - kp, A.ptr(kp, kp + 1), lda);
        if (kp > 1) Copy(kp - 1, A.ptr(1, kk), 1, A.ptr(1, kp), 1);
        // Interchange rows KK and KP in last K+1 to N columns of A
        // (columns K (or K and K-1 for 2-by-2 pivot) of A will be
        // later overwritten). Interchange rows KK and KP
        // in last KKW to NB columns of W.
        if (k < n) Swap(n - k, A.ptr(kk, k + 1), lda, A.ptr(kp, k + 1), lda);
        Swap(n - kk + 1, W.ptr(kk, kkw), ldw, W.ptr(kp, kkw), ldw);
      }
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column kw of W now holds
        // W(kw) = U(k)*D(k),
        // where U(k) is the k-th column of U
        // (1) Store subdiag. elements of column U(k)
        // and 1-by-1 block D(k) in column k of A.
        // (NOTE: Diagonal element U(k,k) is a UNIT element
        // and not stored)
        // A(k,k) := D(k,k) = W(k,kw)
        // A(1:k-1,k) := U(1:k-1,k) = W(1:k-1,kw)/D(k,k)
        // (NOTE: No need to use for Hermitian matrix
        // A( K, K ) = DBLE( W( K, K) ) to separately copy diagonal
        // element D(k,k) from W (potentially saves only one load))
        Copy(k, W.ptr(1, kw), 1, A.ptr(1, k), 1);
        if (k > 1) {
          // (NOTE: No need to check if A(k,k) is NOT ZERO,
          // since that was ensured earlier in pivot search:
          // case A(k,k) = 0 falls into 2x2 pivot case(3))
          // Handle division by a small number
          t = std::real(A(k, k));
          if (std::abs(t) >= sfmin) {
            r1 = one / t;
            Rscal(k - 1, r1, A.ptr(1, k), 1);
          } else {
            for (ii = 1; ii <= k - 1; ++ii) {
              A(ii, k) = A(ii, k) / t;
            }
          }
          // (2) Conjugate column W(kw)
          Lacgv(k - 1, W.ptr(1, kw), 1);
          // Store the superdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns kw and kw-1 of W now hold
        // ( W(kw-1) W(kw) ) = ( U(k-1) U(k) )*D(k)
        // where U(k) and U(k-1) are the k-th and (k-1)-th columns
        // of U
        // (1) Store U(1:k-2,k-1) and U(1:k-2,k) and 2-by-2
        // block D(k-1:k,k-1:k) in columns k-1 and k of A.
        // (NOTE: 2-by-2 diagonal block U(k-1:k,k-1:k) is a UNIT
        // block and not stored)
        // A(k-1:k,k-1:k) := D(k-1:k,k-1:k) = W(k-1:k,kw-1:kw)
        // A(1:k-2,k-1:k) := U(1:k-2,k:k-1:k) =
        // = W(1:k-2,kw-1:kw) * ( D(k-1:k,k-1:k)**(-1) )
        if (k > 2) {
          // Factor out the columns of the inverse of 2-by-2 pivot
          // block D, so that each column contains 1, to reduce the
          // number of FLOPS when we multiply panel
          // ( W(kw-1) W(kw) ) by this inverse, i.e. by D**(-1).
          // D**(-1) = ( d11 cj(d21) )**(-1) =
          // ( d21    d22 )
          // = 1/(d11*d22-|d21|**2) * ( ( d22) (-cj(d21) ) ) =
          // ( (-d21) (     d11 ) )
          // = 1/(|d21|**2) * 1/((d11/cj(d21))*(d22/d21)-1) *
          // * ( d21*( d22/d21 ) conj(d21)*(           - 1 ) ) =
          // (     (      -1 )           ( d11/conj(d21) ) )
          // = 1/(|d21|**2) * 1/(D22*D11-1) *
          // * ( d21*( D11 ) conj(d21)*(  -1 ) ) =
          // (     (  -1 )           ( D22 ) )
          // = (1/|d21|**2) * T * ( d21*( D11 ) conj(d21)*(  -1 ) ) =
          // (     (  -1 )           ( D22 ) )
          // = ( (T/conj(d21))*( D11 ) (T/d21)*(  -1 ) ) =
          // (               (  -1 )         ( D22 ) )
          // Handle division by a small number. (NOTE: order of
          // operations is important)
          // = ( T*(( D11 )/conj(D21)) T*((  -1 )/D21 ) )
          // (   ((  -1 )          )   (( D22 )     ) ),
          // where D11 = d22/d21,
          // D22 = d11/conj(d21),
          // D21 = d21,
          // T = 1/(D22*D11-1).
          // (NOTE: No need to check for division by ZERO,
          // since that was ensured earlier in pivot search:
          // (a) d21 != 0 in 2x2 pivot case(4),
          // since |d21| should be larger than |d11| and |d22|;
          // (b) (D22*D11 - 1) != 0, since from (a),
          // both |D11| < 1, |D22| < 1, hence |D22*D11| << 1.)
          d21 = W(k - 1, kw);
          d11 = W(k, kw) / Conj(d21);
          d22 = W(k - 1, kw - 1) / d21;
          t = one / (std::real(d11 * d22) - one);
          // Update elements in columns A(k-1) and A(k) as
          // dot products of rows of ( W(kw-1) W(kw) ) and columns
          // of D**(-1)
          for (j = 1; j <= k - 2; ++j) {
            A(j, k - 1) = t * ((d11 * W(j, kw - 1) - W(j, kw)) / d21);
            A(j, k) = t * ((d22 * W(j, kw) - W(j, kw - 1)) / Conj(d21));
          }
        }
        // Copy diagonal elements of D(K) to A,
        // copy superdiagonal element of D(K) to E(K) and
        // ZERO out superdiagonal entry of A
        A(k - 1, k - 1) = W(k - 1, kw - 1);
        A(k - 1, k) = czero;
        A(k, k) = W(k, kw);
        E(k) = W(k - 1, kw);
        E(k - 1) = czero;
        // (2) Conjugate columns W(kw) and W(kw-1)
        Lacgv(k - 1, W.ptr(1, kw), 1);
        Lacgv(k - 2, W.ptr(1, kw - 1), 1);
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k - 1) = -kp;
    }
    // Decrease K and return to the start of the main loop
    k = k - kstep;
    goto L10;
  L30:
    // Update the upper triangle of A11 (= A(1:k,1:k)) as
    // A11 := A11 - U12*D*U12**H = A11 - U12*W**H
    // (note that conjg(W) is actually stored)
    Gemmtr('U', 'N', 'T', k, n - k, -cone, A.ptr(1, k + 1), lda,
           W.ptr(1, kw + 1), ldw, cone, A.ptr(1, 1), lda);
    // Set KB to the number of columns factorized
    *kb = n - k;
  } else {
    // Factorize the leading columns of A using the lower triangle
    // of A and working forwards, and compute the matrix W = L21*D
    // for use in updating A22 (note that conjg(W) is actually stored)
    // Initialize the unused last entry of the subdiagonal array E.
    if (n > 0) E(n) = czero;  // Not for N = 0.
    // K is the main loop index, increasing from 1 in steps of 1 or 2
    k = 1;
  L70:
    // Exit from loop
    if ((k >= nb && nb < n) || k > n) goto L90;
    kstep = 1;
    p = k;
    // Copy column K of A to column K of W and update column K of W
    W(k, k) = std::real(A(k, k));
    if (k < n) Copy(n - k, A.ptr(k + 1, k), 1, W.ptr(k + 1, k), 1);
    if (k > 1) {
      Gemv('N', n - k + 1, k - 1, -cone, A.ptr(k, 1), lda, W.ptr(k, 1), ldw,
           cone, W.ptr(k, k), 1);
      W(k, k) = std::real(W(k, k));
    }
    // Determine rows and columns to be interchanged and whether
    // a 1-by-1 or 2-by-2 pivot block will be used
    absakk = std::abs(std::real(W(k, k)));
    // IMAX is the row-index of the largest off-diagonal element in
    // column K, and COLMAX is its absolute value.
    // Determine both COLMAX and IMAX.
    if (k < n) {
      imax = k + Iamax(n - k, W.ptr(k + 1, k), 1);
      colmax = Cabs1(W(imax, k));
    } else {
      colmax = zero;
    }
    if (Max(absakk, colmax) == zero) {
      // Column K is zero or underflow: set INFO and continue
      if (info == 0) info = k;
      kp = k;
      A(k, k) = std::real(W(k, k));
      if (k < n) Copy(n - k, W.ptr(k + 1, k), 1, A.ptr(k + 1, k), 1);
      // Set E( K ) to zero
      if (k < n) E(k) = czero;
    } else {
      // ============================================================
      // BEGIN pivot search
      // Case(1)
      // Equivalent to testing for ABSAKK.GE.ALPHA*COLMAX
      // (used to handle NaN and Inf)
      if (!(absakk < alpha * colmax)) {
        // no interchange, use 1-by-1 pivot block
        kp = k;
      } else {
        done = false;
        // Loop until pivot found
      L72:
        // BEGIN pivot search loop body
        // Copy column IMAX to column k+1 of W and update it
        Copy(imax - k, A.ptr(imax, k), lda, W.ptr(k, k + 1), 1);
        Lacgv(imax - k, W.ptr(k, k + 1), 1);
        W(imax, k + 1) = std::real(A(imax, imax));
        if (imax < n)
          Copy(n - imax, A.ptr(imax + 1, imax), 1, W.ptr(imax + 1, k + 1), 1);
        if (k > 1) {
          Gemv('N', n - k + 1, k - 1, -cone, A.ptr(k, 1), lda, W.ptr(imax, 1),
               ldw, cone, W.ptr(k, k + 1), 1);
          W(imax, k + 1) = std::real(W(imax, k + 1));
        }
        // JMAX is the column-index of the largest off-diagonal
        // element in row IMAX, and ROWMAX is its absolute value.
        // Determine both ROWMAX and JMAX.
        if (imax != k) {
          jmax = k - 1 + Iamax(imax - k, W.ptr(k, k + 1), 1);
          rowmax = Cabs1(W(jmax, k + 1));
        } else {
          rowmax = zero;
        }
        if (imax < n) {
          itemp = imax + Iamax(n - imax, W.ptr(imax + 1, k + 1), 1);
          dtemp = Cabs1(W(itemp, k + 1));
          if (dtemp > rowmax) {
            rowmax = dtemp;
            jmax = itemp;
          }
        }
        // Case(2)
        // Equivalent to testing for
        // ABS( DBLE( W( IMAX,K+1 ) ) ).GE.ALPHA*ROWMAX
        // (used to handle NaN and Inf)
        if (!(std::abs(std::real(W(imax, k + 1))) < alpha * rowmax)) {
          // interchange rows and columns K and IMAX,
          // use 1-by-1 pivot block
          kp = imax;
          // copy column K+1 of W to column K of W
          Copy(n - k + 1, W.ptr(k, k + 1), 1, W.ptr(k, k), 1);
          done = true;
          // Case(3)
          // Equivalent to testing for ROWMAX.EQ.COLMAX,
          // (used to handle NaN and Inf)
        } else if ((p == jmax) || (rowmax <= colmax)) {
          // interchange rows and columns K+1 and IMAX,
          // use 2-by-2 pivot block
          kp = imax;
          kstep = 2;
          done = true;
          // Case(4)
        } else {
          // Pivot not found: set params and repeat
          p = imax;
          colmax = rowmax;
          imax = jmax;
          // Copy updated JMAXth (next IMAXth) column to Kth of W
          Copy(n - k + 1, W.ptr(k, k + 1), 1, W.ptr(k, k), 1);
        }
        // End pivot search loop body
        if (!done) goto L72;
      }
      // END pivot search
      // ============================================================
      // KK is the column of A where pivoting step stopped
      kk = k + kstep - 1;
      // Interchange rows and columns P and K (only for 2-by-2 pivot).
      // Updated column P is already stored in column K of W.
      if ((kstep == 2) && (p != k)) {
        // Copy non-updated column KK-1 to column P of submatrix A
        // at step K. No need to copy element into columns
        // K and K+1 of A for 2-by-2 pivot, since these columns
        // will be later overwritten.
        A(p, p) = std::real(A(k, k));
        Copy(p - k - 1, A.ptr(k + 1, k), 1, A.ptr(p, k + 1), lda);
        Lacgv(p - k - 1, A.ptr(p, k + 1), lda);
        if (p < n) Copy(n - p, A.ptr(p + 1, k), 1, A.ptr(p + 1, p), 1);
        // Interchange rows K and P in first K-1 columns of A
        // (columns K and K+1 of A for 2-by-2 pivot will be
        // later overwritten). Interchange rows K and P
        // in first KK columns of W.
        if (k > 1) Swap(k - 1, A.ptr(k, 1), lda, A.ptr(p, 1), lda);
        Swap(kk, W.ptr(k, 1), ldw, W.ptr(p, 1), ldw);
      }
      // Interchange rows and columns KP and KK.
      // Updated column KP is already stored in column KK of W.
      if (kp != kk) {
        // Copy non-updated column KK to column KP of submatrix A
        // at step K. No need to copy element into column K
        // (or K and K+1 for 2-by-2 pivot) of A, since these columns
        // will be later overwritten.
        A(kp, kp) = std::real(A(kk, kk));
        Copy(kp - kk - 1, A.ptr(kk + 1, kk), 1, A.ptr(kp, kk + 1), lda);
        Lacgv(kp - kk - 1, A.ptr(kp, kk + 1), lda);
        if (kp < n) Copy(n - kp, A.ptr(kp + 1, kk), 1, A.ptr(kp + 1, kp), 1);
        // Interchange rows KK and KP in first K-1 columns of A
        // (column K (or K and K+1 for 2-by-2 pivot) of A will be
        // later overwritten). Interchange rows KK and KP
        // in first KK columns of W.
        if (k > 1) Swap(k - 1, A.ptr(kk, 1), lda, A.ptr(kp, 1), lda);
        Swap(kk, W.ptr(kk, 1), ldw, W.ptr(kp, 1), ldw);
      }
      if (kstep == 1) {
        // 1-by-1 pivot block D(k): column k of W now holds
        // W(k) = L(k)*D(k),
        // where L(k) is the k-th column of L
        // (1) Store subdiag. elements of column L(k)
        // and 1-by-1 block D(k) in column k of A.
        // (NOTE: Diagonal element L(k,k) is a UNIT element
        // and not stored)
        // A(k,k) := D(k,k) = W(k,k)
        // A(k+1:N,k) := L(k+1:N,k) = W(k+1:N,k)/D(k,k)
        // (NOTE: No need to use for Hermitian matrix
        // A( K, K ) = DBLE( W( K, K) ) to separately copy diagonal
        // element D(k,k) from W (potentially saves only one load))
        Copy(n - k + 1, W.ptr(k, k), 1, A.ptr(k, k), 1);
        if (k < n) {
          // (NOTE: No need to check if A(k,k) is NOT ZERO,
          // since that was ensured earlier in pivot search:
          // case A(k,k) = 0 falls into 2x2 pivot case(3))
          // Handle division by a small number
          t = std::real(A(k, k));
          if (std::abs(t) >= sfmin) {
            r1 = one / t;
            Rscal(n - k, r1, A.ptr(k + 1, k), 1);
          } else {
            for (ii = k + 1; ii <= n; ++ii) {
              A(ii, k) = A(ii, k) / t;
            }
          }
          // (2) Conjugate column W(k)
          Lacgv(n - k, W.ptr(k + 1, k), 1);
          // Store the subdiagonal element of D in array E
          E(k) = czero;
        }
      } else {
        // 2-by-2 pivot block D(k): columns k and k+1 of W now hold
        // ( W(k) W(k+1) ) = ( L(k) L(k+1) )*D(k)
        // where L(k) and L(k+1) are the k-th and (k+1)-th columns
        // of L
        // (1) Store L(k+2:N,k) and L(k+2:N,k+1) and 2-by-2
        // block D(k:k+1,k:k+1) in columns k and k+1 of A.
        // NOTE: 2-by-2 diagonal block L(k:k+1,k:k+1) is a UNIT
        // block and not stored.
        // A(k:k+1,k:k+1) := D(k:k+1,k:k+1) = W(k:k+1,k:k+1)
        // A(k+2:N,k:k+1) := L(k+2:N,k:k+1) =
        // = W(k+2:N,k:k+1) * ( D(k:k+1,k:k+1)**(-1) )
        if (k < n - 1) {
          // Factor out the columns of the inverse of 2-by-2 pivot
          // block D, so that each column contains 1, to reduce the
          // number of FLOPS when we multiply panel
          // ( W(kw-1) W(kw) ) by this inverse, i.e. by D**(-1).
          // D**(-1) = ( d11 cj(d21) )**(-1) =
          // ( d21    d22 )
          // = 1/(d11*d22-|d21|**2) * ( ( d22) (-cj(d21) ) ) =
          // ( (-d21) (     d11 ) )
          // = 1/(|d21|**2) * 1/((d11/cj(d21))*(d22/d21)-1) *
          // * ( d21*( d22/d21 ) conj(d21)*(           - 1 ) ) =
          // (     (      -1 )           ( d11/conj(d21) ) )
          // = 1/(|d21|**2) * 1/(D22*D11-1) *
          // * ( d21*( D11 ) conj(d21)*(  -1 ) ) =
          // (     (  -1 )           ( D22 ) )
          // = (1/|d21|**2) * T * ( d21*( D11 ) conj(d21)*(  -1 ) ) =
          // (     (  -1 )           ( D22 ) )
          // = ( (T/conj(d21))*( D11 ) (T/d21)*(  -1 ) ) =
          // (               (  -1 )         ( D22 ) )
          // Handle division by a small number. (NOTE: order of
          // operations is important)
          // = ( T*(( D11 )/conj(D21)) T*((  -1 )/D21 ) )
          // (   ((  -1 )          )   (( D22 )     ) ),
          // where D11 = d22/d21,
          // D22 = d11/conj(d21),
          // D21 = d21,
          // T = 1/(D22*D11-1).
          // (NOTE: No need to check for division by ZERO,
          // since that was ensured earlier in pivot search:
          // (a) d21 != 0 in 2x2 pivot case(4),
          // since |d21| should be larger than |d11| and |d22|;
          // (b) (D22*D11 - 1) != 0, since from (a),
          // both |D11| < 1, |D22| < 1, hence |D22*D11| << 1.)
          d21 = W(k + 1, k);
          d11 = W(k + 1, k + 1) / d21;
          d22 = W(k, k) / Conj(d21);
          t = one / (std::real(d11 * d22) - one);
          // Update elements in columns A(k) and A(k+1) as
          // dot products of rows of ( W(k) W(k+1) ) and columns
          // of D**(-1)
          for (j = k + 2; j <= n; ++j) {
            A(j, k) = t * ((d11 * W(j, k) - W(j, k + 1)) / Conj(d21));
            A(j, k + 1) = t * ((d22 * W(j, k + 1) - W(j, k)) / d21);
          }
        }
        // Copy diagonal elements of D(K) to A,
        // copy subdiagonal element of D(K) to E(K) and
        // ZERO out subdiagonal entry of A
        A(k, k) = W(k, k);
        A(k + 1, k) = czero;
        A(k + 1, k + 1) = W(k + 1, k + 1);
        E(k) = W(k + 1, k);
        E(k + 1) = czero;
        // (2) Conjugate columns W(k) and W(k+1)
        Lacgv(n - k, W.ptr(k + 1, k), 1);
        Lacgv(n - k - 1, W.ptr(k + 2, k + 1), 1);
      }
      // End column K is nonsingular
    }
    // Store details of the interchanges in IPIV
    if (kstep == 1) {
      IPIV(k) = kp;
    } else {
      IPIV(k) = -p;
      IPIV(k + 1) = -kp;
    }
    // Increase K and return to the start of the main loop
    k = k + kstep;
    goto L70;
  L90:
    // Update the lower triangle of A22 (= A(k:n,k:n)) as
    // A22 := A22 - L21*D*L21**H = A22 - L21*W**H
    // (note that conjg(W) is actually stored)
    Gemmtr('L', 'N', 'T', n - k + 1, k - 1, -cone, A.ptr(k, 1), lda,
           W.ptr(k, 1), ldw, cone, A.ptr(k, k), lda);
    // Set KB to the number of columns factorized
    *kb = k - 1;
  }
  return info;
}

template <typename T>
blasint HetrfRk(char uplo, blasint n, T* a, blasint lda, T* e, blasint* ipiv,
                T* work, blasint lwork) {
  Wsize lwkopt = 0, iws = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint i, iinfo, ip, k, kb, ldwork, nb, nbmin;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < 1 && !lquery) {
    info = -8;
  }
  if (info == 0) {
    // Determine the block size
    nb = Ilaenv<T>(1, "HETRF_RK", opts, n, -1, -1, -1);
    lwkopt = Max<Wsize>(1, static_cast<Wsize>(n) * nb);
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("HETRF_RK", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  nbmin = 2;
  ldwork = n;
  if (nb > 1 && nb < n) {
    iws = static_cast<Wsize>(ldwork) * nb;
    if (lwork < iws) {
      nb = Max<blasint>(lwork / ldwork, 1);
      nbmin = Max(2, Ilaenv<T>(2, "HETRF_RK", opts, n, -1, -1, -1));
    }
  } else {
    iws = 1;
  }
  if (nb < nbmin) nb = n;
  if (upper) {
    // Factorize A as U*D*U**T using the upper triangle of A
    // K is the main loop index, decreasing from N to 1 in steps of
    // KB, where KB is the number of columns factorized by ZLAHEF_RK;
    // KB is either NB or NB-1, or K for the last block
    k = n;
  L10:
    // If K < 1, exit from loop
    if (k < 1) goto L15;
    if (k > nb) {
      // Factorize columns k-kb+1:k of A and use blocked code to
      // update columns 1:k-kb
      iinfo = LahefRk(uplo, k, nb, &kb, a, lda, e, ipiv, work, ldwork);
    } else {
      // Use unblocked code to factorize columns 1:k of A
      iinfo = Hetf2Rk(uplo, k, a, lda, e, ipiv);
      kb = k;
    }
    // Set INFO on the first occurrence of a zero pivot
    if (info == 0 && iinfo > 0) info = iinfo;
    // No need to adjust IPIV
    // Apply permutations to the leading panel 1:k-1
    // Read IPIV from the last block factored, i.e.
    // indices  k-kb+1:k and apply row permutations to the
    // last k+1 colunms k+1:N after that block
    // (We can do the simple loop over IPIV with decrement -1,
    // since the ABS value of IPIV( I ) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    if (k < n) {
      for (i = k; i >= (k - kb + 1); --i) {
        ip = std::abs(IPIV(i));
        if (ip != i) {
          Swap(n - k, A.ptr(i, k + 1), lda, A.ptr(ip, k + 1), lda);
        }
      }
    }
    // Decrease K and return to the start of the main loop
    k = k - kb;
    goto L10;
    // This label is the exit from main loop over K decreasing
    // from N to 1 in steps of KB
  L15:;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
    // K is the main loop index, increasing from 1 to N in steps of
    // KB, where KB is the number of columns factorized by ZLAHEF_RK;
    // KB is either NB or NB-1, or N-K+1 for the last block
    k = 1;
  L20:
    // If K > N, exit from loop
    if (k > n) goto L35;
    if (k <= n - nb) {
      // Factorize columns k:k+kb-1 of A and use blocked code to
      // update columns k+kb:n
      iinfo = LahefRk(uplo, n - k + 1, nb, &kb, A.ptr(k, k), lda, E.ptr(k),
                      IPIV.ptr(k), work, ldwork);
    } else {
      // Use unblocked code to factorize columns k:n of A
      iinfo = Hetf2Rk(uplo, n - k + 1, A.ptr(k, k), lda, E.ptr(k), IPIV.ptr(k));
      kb = n - k + 1;
    }
    // Set INFO on the first occurrence of a zero pivot
    if (info == 0 && iinfo > 0) info = iinfo + k - 1;
    // Adjust IPIV
    for (i = k; i <= k + kb - 1; ++i) {
      if (IPIV(i) > 0) {
        IPIV(i) = IPIV(i) + k - 1;
      } else {
        IPIV(i) = IPIV(i) - k + 1;
      }
    }
    // Apply permutations to the leading panel 1:k-1
    // Read IPIV from the last block factored, i.e.
    // indices  k:k+kb-1 and apply row permutations to the
    // first k-1 colunms 1:k-1 before that block
    // (We can do the simple loop over IPIV with increment 1,
    // since the ABS value of IPIV( I ) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    if (k > 1) {
      for (i = k; i <= (k + kb - 1); i += 1) {
        ip = std::abs(IPIV(i));
        if (ip != i) {
          Swap(k - 1, A.ptr(i, 1), lda, A.ptr(ip, 1), lda);
        }
      }
    }
    // Increase K and return to the start of the main loop
    k = k + kb;
    goto L20;
    // This label is the exit from main loop over K increasing
    // from 1 to N in steps of KB
  L35:;
    // End Lower
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                        \
  template blasint Sytf2Rk<T>(char, blasint, T*, blasint, T*, blasint*);     \
  template blasint LasyfRk<T>(char, blasint, blasint, blasint*, T*, blasint, \
                              T*, blasint*, T*, blasint);                    \
  template blasint SytrfRk<T>(char, blasint, T*, blasint, T*, blasint*, T*,  \
                              blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                                \
  template blasint Hetf2Rk<T>(char, blasint, T*, blasint, T*, blasint*);     \
  template blasint LahefRk<T>(char, blasint, blasint, blasint*, T*, blasint, \
                              T*, blasint*, T*, blasint);                    \
  template blasint HetrfRk<T>(char, blasint, T*, blasint, T*, blasint*, T*,  \
                              blasint);
HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(c32)
HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(c64)
#undef HWYBLAS_LAPACK_INSTANTIATE_COMPLEX

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void ssytf2_rk_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytf2Rk<float>(*uplo, *n, a, *lda, e, ipiv);
}

HWYBLAS_API void dsytf2_rk_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Sytf2Rk<double>(*uplo, *n, a, *lda, e, ipiv);
}

HWYBLAS_API void csytf2_rk_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytf2Rk<c32>(*uplo, *n, As<c32>(a), *lda, As<c32>(e), ipiv);
}

HWYBLAS_API void zsytf2_rk_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Sytf2Rk<c64>(*uplo, *n, As<c64>(a), *lda, As<c64>(e), ipiv);
}

HWYBLAS_API void slasyf_rk_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nb, hwyblas_int* kb, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            float* w, const hwyblas_int* ldw, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::LasyfRk<float>(*uplo, *n, *nb, kb, a, *lda, e, ipiv, w, *ldw);
}

HWYBLAS_API void dlasyf_rk_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nb, hwyblas_int* kb, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, double* w,
                            const hwyblas_int* ldw, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info =
      lapack::LasyfRk<double>(*uplo, *n, *nb, kb, a, *lda, e, ipiv, w, *ldw);
}

HWYBLAS_API void clasyf_rk_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nb, hwyblas_int* kb, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            float* w, const hwyblas_int* ldw, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::LasyfRk<c32>(*uplo, *n, *nb, kb, As<c32>(a), *lda, As<c32>(e),
                               ipiv, As<c32>(w), *ldw);
}

HWYBLAS_API void zlasyf_rk_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nb, hwyblas_int* kb, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, double* w,
                            const hwyblas_int* ldw, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::LasyfRk<c64>(*uplo, *n, *nb, kb, As<c64>(a), *lda, As<c64>(e),
                               ipiv, As<c64>(w), *ldw);
}

HWYBLAS_API void ssytrf_rk_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            float* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrfRk<float>(*uplo, *n, a, *lda, e, ipiv, work, *lwork);
}

HWYBLAS_API void dsytrf_rk_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, double* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::SytrfRk<double>(*uplo, *n, a, *lda, e, ipiv, work, *lwork);
}

HWYBLAS_API void csytrf_rk_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            float* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrfRk<c32>(*uplo, *n, As<c32>(a), *lda, As<c32>(e), ipiv,
                               As<c32>(work), *lwork);
}

HWYBLAS_API void zsytrf_rk_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, double* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::SytrfRk<c64>(*uplo, *n, As<c64>(a), *lda, As<c64>(e), ipiv,
                               As<c64>(work), *lwork);
}

HWYBLAS_API void chetf2_rk_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hetf2Rk<c32>(*uplo, *n, As<c32>(a), *lda, As<c32>(e), ipiv);
}

HWYBLAS_API void zhetf2_rk_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Hetf2Rk<c64>(*uplo, *n, As<c64>(a), *lda, As<c64>(e), ipiv);
}

HWYBLAS_API void clahef_rk_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nb, hwyblas_int* kb, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            float* w, const hwyblas_int* ldw, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::LahefRk<c32>(*uplo, *n, *nb, kb, As<c32>(a), *lda, As<c32>(e),
                               ipiv, As<c32>(w), *ldw);
}

HWYBLAS_API void zlahef_rk_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nb, hwyblas_int* kb, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, double* w,
                            const hwyblas_int* ldw, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::LahefRk<c64>(*uplo, *n, *nb, kb, As<c64>(a), *lda, As<c64>(e),
                               ipiv, As<c64>(w), *ldw);
}

HWYBLAS_API void chetrf_rk_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                            float* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::HetrfRk<c32>(*uplo, *n, As<c32>(a), *lda, As<c32>(e), ipiv,
                               As<c32>(work), *lwork);
}

HWYBLAS_API void zhetrf_rk_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, double* e,
                            hwyblas_int* ipiv, double* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::HetrfRk<c64>(*uplo, *n, As<c64>(a), *lda, As<c64>(e), ipiv,
                               As<c64>(work), *lwork);
}

}  // extern "C"
