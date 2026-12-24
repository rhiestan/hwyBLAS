// Aasen's factorization A = U**T*T*U or L*T*L**T with tridiagonal T:
// xLASYF_AA, xSYTRF_AA, xSYTRS_AA, xSYSV_AA and the xHE routines.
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
void LasyfAa(char uplo, blasint j1, blasint m, blasint nb, T* a, blasint lda,
             blasint* ipiv, T* h, blasint ldh, T* work) {
  using R = RealT<T>;
  const T zero = R(0.0);
  const T one = R(1.0);
  const Matrix<T> A(a, lda);
  const Matrix<T> H(h, ldh);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint i1, i2, j, k, k1, mj;
  T alpha, piv;
  j = 1;
  // K1 is the first column of the panel to be factorized
  // i.e.,  K1 is 2 for the first block column, and 1 for the rest of the blocks
  k1 = (2 - j1) + 1;
  if (Lsame(uplo, 'U')) {
    // Factorize A as U**T*D*U using the upper triangle of A
  L10:
    if (j > Min<blasint>(m, nb)) goto L20;
    // K is the column to be factorized
    // when being called from ZSYTRF_AA,
    // > for the first block column, J1 is 1, hence J1+J-1 is J,
    // > for the rest of the columns, J1 is 2, and J1+J-1 is J+1,
    k = j1 + j - 1;
    if (j == m) {
      // Only need to compute T(J, J)
      mj = 1;
    } else {
      mj = m - j + 1;
    }
    // H(J:M, J) := A(J, J:M) - H(J:M, 1:(J-1)) * L(J1:(J-1), J),
    // where H(J:M, J) has been initialized to be A(J, J:M)
    if (k > 2) {
      // K is the column to be factorized
      // > for the first block column, K is J, skipping the first two
      // columns
      // > for the rest of the columns, K is J+1, skipping only the
      // first column
      Gemv('N', mj, j - k1, -one, H.ptr(j, k1), ldh, A.ptr(1, j), 1, one,
           H.ptr(j, j), 1);
    }
    // Copy H(i:M, i) into WORK
    Copy(mj, H.ptr(j, j), 1, WORK.ptr(1), 1);
    if (j > k1) {
      // Compute WORK := WORK - L(J-1, J:M) * T(J-1,J),
      // where A(J-1, J) stores T(J-1, J) and A(J-2, J:M) stores U(J-1, J:M)
      alpha = -A(k - 1, j);
      Axpy(mj, alpha, A.ptr(k - 2, j), lda, WORK.ptr(1), 1);
    }
    // Set A(J, J) = T(J, J)
    A(k, j) = WORK(1);
    if (j < m) {
      // Compute WORK(2:M) = T(J, J) L(J, (J+1):M)
      // where A(J, J) stores T(J, J) and A(J-1, (J+1):M) stores U(J, (J+1):M)
      if (k > 1) {
        alpha = -A(k, j);
        Axpy(m - j, alpha, A.ptr(k - 1, j + 1), lda, WORK.ptr(2), 1);
      }
      // Find max(|WORK(2:M)|)
      i2 = Iamax(m - j, WORK.ptr(2), 1) + 1;
      piv = WORK(i2);
      // Apply symmetric pivot
      if ((i2 != 2) && (piv != T(0))) {
        // Swap WORK(I1) and WORK(I2)
        i1 = 2;
        WORK(i2) = WORK(i1);
        WORK(i1) = piv;
        // Swap A(I1, I1+1:M) with A(I1+1:M, I2)
        i1 = i1 + j - 1;
        i2 = i2 + j - 1;
        Swap(i2 - i1 - 1, A.ptr(j1 + i1 - 1, i1 + 1), lda, A.ptr(j1 + i1, i2),
             1);
        // Swap A(I1, I2+1:M) with A(I2, I2+1:M)
        if (i2 < m)
          Swap(m - i2, A.ptr(j1 + i1 - 1, i2 + 1), lda,
               A.ptr(j1 + i2 - 1, i2 + 1), lda);
        // Swap A(I1, I1) with A(I2,I2)
        piv = A(i1 + j1 - 1, i1);
        A(j1 + i1 - 1, i1) = A(j1 + i2 - 1, i2);
        A(j1 + i2 - 1, i2) = piv;
        // Swap H(I1, 1:J1) with H(I2, 1:J1)
        Swap(i1 - 1, H.ptr(i1, 1), ldh, H.ptr(i2, 1), ldh);
        IPIV(i1) = i2;
        if (i1 > (k1 - 1)) {
          // Swap L(1:I1-1, I1) with L(1:I1-1, I2),
          // skipping the first column
          Swap(i1 - k1 + 1, A.ptr(1, i1), 1, A.ptr(1, i2), 1);
        }
      } else {
        IPIV(j + 1) = j + 1;
      }
      // Set A(J, J+1) = T(J, J+1)
      A(k, j + 1) = WORK(2);
      if (j < nb) {
        // Copy A(J+1:M, J+1) into H(J:M, J),
        Copy(m - j, A.ptr(k + 1, j + 1), lda, H.ptr(j + 1, j + 1), 1);
      }
      // Compute L(J+2, J+1) = WORK( 3:M ) / T(J, J+1),
      // where A(J, J+1) = T(J, J+1) and A(J+2:M, J) = L(J+2:M, J+1)
      if (j < (m - 1)) {
        if (A(k, j + 1) != zero) {
          alpha = one / A(k, j + 1);
          Copy(m - j - 1, WORK.ptr(3), 1, A.ptr(k, j + 2), lda);
          Scal(m - j - 1, alpha, A.ptr(k, j + 2), lda);
        } else {
          Laset('F', 1, m - j - 1, zero, zero, A.ptr(k, j + 2), lda);
        }
      }
    }
    j = j + 1;
    goto L10;
  L20:;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
  L30:
    if (j > Min<blasint>(m, nb)) goto L40;
    // K is the column to be factorized
    // when being called from ZSYTRF_AA,
    // > for the first block column, J1 is 1, hence J1+J-1 is J,
    // > for the rest of the columns, J1 is 2, and J1+J-1 is J+1,
    k = j1 + j - 1;
    if (j == m) {
      // Only need to compute T(J, J)
      mj = 1;
    } else {
      mj = m - j + 1;
    }
    // H(J:M, J) := A(J:M, J) - H(J:M, 1:(J-1)) * L(J, J1:(J-1))^T,
    // where H(J:M, J) has been initialized to be A(J:M, J)
    if (k > 2) {
      // K is the column to be factorized
      // > for the first block column, K is J, skipping the first two
      // columns
      // > for the rest of the columns, K is J+1, skipping only the
      // first column
      Gemv('N', mj, j - k1, -one, H.ptr(j, k1), ldh, A.ptr(j, 1), lda, one,
           H.ptr(j, j), 1);
    }
    // Copy H(J:M, J) into WORK
    Copy(mj, H.ptr(j, j), 1, WORK.ptr(1), 1);
    if (j > k1) {
      // Compute WORK := WORK - L(J:M, J-1) * T(J-1,J),
      // where A(J-1, J) = T(J-1, J) and A(J, J-2) = L(J, J-1)
      alpha = -A(j, k - 1);
      Axpy(mj, alpha, A.ptr(j, k - 2), 1, WORK.ptr(1), 1);
    }
    // Set A(J, J) = T(J, J)
    A(j, k) = WORK(1);
    if (j < m) {
      // Compute WORK(2:M) = T(J, J) L((J+1):M, J)
      // where A(J, J) = T(J, J) and A((J+1):M, J-1) = L((J+1):M, J)
      if (k > 1) {
        alpha = -A(j, k);
        Axpy(m - j, alpha, A.ptr(j + 1, k - 1), 1, WORK.ptr(2), 1);
      }
      // Find max(|WORK(2:M)|)
      i2 = Iamax(m - j, WORK.ptr(2), 1) + 1;
      piv = WORK(i2);
      // Apply symmetric pivot
      if ((i2 != 2) && (piv != T(0))) {
        // Swap WORK(I1) and WORK(I2)
        i1 = 2;
        WORK(i2) = WORK(i1);
        WORK(i1) = piv;
        // Swap A(I1+1:M, I1) with A(I2, I1+1:M)
        i1 = i1 + j - 1;
        i2 = i2 + j - 1;
        Swap(i2 - i1 - 1, A.ptr(i1 + 1, j1 + i1 - 1), 1, A.ptr(i2, j1 + i1),
             lda);
        // Swap A(I2+1:M, I1) with A(I2+1:M, I2)
        if (i2 < m)
          Swap(m - i2, A.ptr(i2 + 1, j1 + i1 - 1), 1,
               A.ptr(i2 + 1, j1 + i2 - 1), 1);
        // Swap A(I1, I1) with A(I2, I2)
        piv = A(i1, j1 + i1 - 1);
        A(i1, j1 + i1 - 1) = A(i2, j1 + i2 - 1);
        A(i2, j1 + i2 - 1) = piv;
        // Swap H(I1, I1:J1) with H(I2, I2:J1)
        Swap(i1 - 1, H.ptr(i1, 1), ldh, H.ptr(i2, 1), ldh);
        IPIV(i1) = i2;
        if (i1 > (k1 - 1)) {
          // Swap L(1:I1-1, I1) with L(1:I1-1, I2),
          // skipping the first column
          Swap(i1 - k1 + 1, A.ptr(i1, 1), lda, A.ptr(i2, 1), lda);
        }
      } else {
        IPIV(j + 1) = j + 1;
      }
      // Set A(J+1, J) = T(J+1, J)
      A(j + 1, k) = WORK(2);
      if (j < nb) {
        // Copy A(J+1:M, J+1) into H(J+1:M, J),
        Copy(m - j, A.ptr(j + 1, k + 1), 1, H.ptr(j + 1, j + 1), 1);
      }
      // Compute L(J+2, J+1) = WORK( 3:M ) / T(J, J+1),
      // where A(J, J+1) = T(J, J+1) and A(J+2:M, J) = L(J+2:M, J+1)
      if (j < (m - 1)) {
        if (A(j + 1, k) != zero) {
          alpha = one / A(j + 1, k);
          Copy(m - j - 1, WORK.ptr(3), 1, A.ptr(j + 2, k), 1);
          Scal(m - j - 1, alpha, A.ptr(j + 2, k), 1);
        } else {
          Laset('F', m - j - 1, 1, zero, zero, A.ptr(j + 2, k), lda);
        }
      }
    }
    j = j + 1;
    goto L30;
  L40:;
  }
}

template <typename T>
blasint SytrfAa(char uplo, blasint n, T* a, blasint lda, blasint* ipiv, T* work,
                blasint lwork) {
  using R = RealT<T>;
  Wsize lwkopt = 0;
  const char opts[2] = {uplo, '\0'};
  const T one = R(1.0);
  const Matrix<T> A(a, lda);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint j, j1, j2, j3, jb, k1, k2, mj, nb, nj;
  bool lquery, upper;
  T alpha;
  nb = Ilaenv<T>(1, "SYTRF_AA", opts, n, -1, -1, -1);
  // The real and complex routines differ for N <= 1.
  const bool small = !IsComplex<T>::value && n <= 1;
  const Wsize lwkmin = small ? 1 : Max<Wsize>(1, static_cast<Wsize>(n) * 2);
  // Test the input parameters.
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < lwkmin && !lquery) {
    info = -7;
  }
  if (info == 0) {
    lwkopt = small ? 1 : (static_cast<Wsize>(nb) + 1) * n;
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("SYTRF_AA", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Quick return
  if (n == 0) {
    return info;
  }
  IPIV(1) = 1;
  if (n == 1) {
    return info;
  }
  // Adjust block size based on the workspace size
  if (lwork < ((1 + nb) * n)) {
    nb = (lwork - n) / n;
  }
  if (upper) {
    // Factorize A as U**T*D*U using the upper triangle of A
    // Copy first row A(1, 1:N) into H(1:n) (stored in WORK(1:N))
    Copy(n, A.ptr(1, 1), lda, WORK.ptr(1), 1);
    // J is the main loop index, increasing from 1 to N in steps of
    // JB, where JB is the number of columns factorized by ZLASYF;
    // JB is either NB, or N-J+1 for the last block
    j = 0;
  L10:
    if (j >= n) goto L20;
    // each step of the main loop
    // J is the last column of the previous panel
    // J1 is the first column of the current panel
    // K1 identifies if the previous column of the panel has been
    // explicitly stored, e.g., K1=1 for the first panel, and
    // K1=0 for the rest
    j1 = j + 1;
    jb = Min<blasint>(n - j1 + 1, nb);
    k1 = Max<blasint>(1, j) - j;
    // Panel factorization
    LasyfAa(uplo, 2 - k1, n - j, jb, A.ptr(Max<blasint>(1, j), j + 1), lda,
            IPIV.ptr(j + 1), work, n, WORK.ptr(static_cast<Wsize>(n) * nb + 1));
    // Adjust IPIV and apply it back (J-th step picks (J+1)-th pivot)
    for (j2 = j + 2; j2 <= Min<blasint>(n, j + jb + 1); ++j2) {
      IPIV(j2) = IPIV(j2) + j;
      if ((j2 != IPIV(j2)) && ((j1 - k1) > 2)) {
        Swap(j1 - k1 - 2, A.ptr(1, j2), 1, A.ptr(1, IPIV(j2)), 1);
      }
    }
    j = j + jb;
    // Trailing submatrix update, where
    // the row A(J1-1, J2-1:N) stores U(J1, J2+1:N) and
    // WORK stores the current block of the auxiriarly matrix H
    if (j < n) {
      // If first panel and JB=1 (NB=1), then nothing to do
      if (j1 > 1 || jb > 1) {
        // Merge rank-1 update with BLAS-3 update
        alpha = A(j, j + 1);
        A(j, j + 1) = one;
        Copy(n - j, A.ptr(j - 1, j + 1), lda,
             WORK.ptr((j + 1 - j1 + 1) + jb * n), 1);
        Scal(n - j, alpha, WORK.ptr((j + 1 - j1 + 1) + jb * n), 1);
        // K1 identifies if the previous column of the panel has been
        // explicitly stored, e.g., K1=1 and K2= 0 for the first panel,
        // while K1=0 and K2=1 for the rest
        if (j1 > 1) {
          // Not first panel
          k2 = 1;
        } else {
          // First panel
          k2 = 0;
          // First update skips the first column
          jb = jb - 1;
        }
        for (j2 = j + 1; nb > 0 ? j2 <= n : j2 >= n; j2 += nb) {
          nj = Min<blasint>(nb, n - j2 + 1);
          // Update (J2, J2) diagonal block with ZGEMV
          j3 = j2;
          for (mj = nj - 1; mj >= 1; --mj) {
            Gemv('N', mj, jb + 1, -one, WORK.ptr(j3 - j1 + 1 + k1 * n), n,
                 A.ptr(j1 - k2, j3), 1, one, A.ptr(j3, j3), lda);
            j3 = j3 + 1;
          }
          // Update off-diagonal block of J2-th block row with ZGEMM
          Gemm('T', 'T', nj, n - j3 + 1, jb + 1, -one, A.ptr(j1 - k2, j2), lda,
               WORK.ptr(j3 - j1 + 1 + k1 * n), n, one, A.ptr(j2, j3), lda);
        }
        // Recover T( J, J+1 )
        A(j, j + 1) = alpha;
      }
      // WORK(J+1, 1) stores H(J+1, 1)
      Copy(n - j, A.ptr(j + 1, j + 1), lda, WORK.ptr(1), 1);
    }
    goto L10;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
    // copy first column A(1:N, 1) into H(1:N, 1)
    // (stored in WORK(1:N))
    Copy(n, A.ptr(1, 1), 1, WORK.ptr(1), 1);
    // J is the main loop index, increasing from 1 to N in steps of
    // JB, where JB is the number of columns factorized by ZLASYF;
    // JB is either NB, or N-J+1 for the last block
    j = 0;
  L11:
    if (j >= n) goto L20;
    // each step of the main loop
    // J is the last column of the previous panel
    // J1 is the first column of the current panel
    // K1 identifies if the previous column of the panel has been
    // explicitly stored, e.g., K1=1 for the first panel, and
    // K1=0 for the rest
    j1 = j + 1;
    jb = Min<blasint>(n - j1 + 1, nb);
    k1 = Max<blasint>(1, j) - j;
    // Panel factorization
    LasyfAa(uplo, 2 - k1, n - j, jb, A.ptr(j + 1, Max<blasint>(1, j)), lda,
            IPIV.ptr(j + 1), work, n, WORK.ptr(static_cast<Wsize>(n) * nb + 1));
    // Adjust IPIV and apply it back (J-th step picks (J+1)-th pivot)
    for (j2 = j + 2; j2 <= Min<blasint>(n, j + jb + 1); ++j2) {
      IPIV(j2) = IPIV(j2) + j;
      if ((j2 != IPIV(j2)) && ((j1 - k1) > 2)) {
        Swap(j1 - k1 - 2, A.ptr(j2, 1), lda, A.ptr(IPIV(j2), 1), lda);
      }
    }
    j = j + jb;
    // Trailing submatrix update, where
    // A(J2+1, J1-1) stores L(J2+1, J1) and
    // WORK(J2+1, 1) stores H(J2+1, 1)
    if (j < n) {
      // if first panel and JB=1 (NB=1), then nothing to do
      if (j1 > 1 || jb > 1) {
        // Merge rank-1 update with BLAS-3 update
        alpha = A(j + 1, j);
        A(j + 1, j) = one;
        Copy(n - j, A.ptr(j + 1, j - 1), 1, WORK.ptr((j + 1 - j1 + 1) + jb * n),
             1);
        Scal(n - j, alpha, WORK.ptr((j + 1 - j1 + 1) + jb * n), 1);
        // K1 identifies if the previous column of the panel has been
        // explicitly stored, e.g., K1=1 and K2= 0 for the first panel,
        // while K1=0 and K2=1 for the rest
        if (j1 > 1) {
          // Not first panel
          k2 = 1;
        } else {
          // First panel
          k2 = 0;
          // First update skips the first column
          jb = jb - 1;
        }
        for (j2 = j + 1; nb > 0 ? j2 <= n : j2 >= n; j2 += nb) {
          nj = Min<blasint>(nb, n - j2 + 1);
          // Update (J2, J2) diagonal block with ZGEMV
          j3 = j2;
          for (mj = nj - 1; mj >= 1; --mj) {
            Gemv('N', mj, jb + 1, -one, WORK.ptr(j3 - j1 + 1 + k1 * n), n,
                 A.ptr(j3, j1 - k2), lda, one, A.ptr(j3, j3), 1);
            j3 = j3 + 1;
          }
          // Update off-diagonal block in J2-th block column with ZGEMM
          Gemm('N', 'T', n - j3 + 1, nj, jb + 1, -one,
               WORK.ptr(j3 - j1 + 1 + k1 * n), n, A.ptr(j2, j1 - k2), lda, one,
               A.ptr(j3, j2), lda);
        }
        // Recover T( J+1, J )
        A(j + 1, j) = alpha;
      }
      // WORK(J+1, 1) stores H(J+1, 1)
      Copy(n - j, A.ptr(j + 1, j + 1), 1, WORK.ptr(1), 1);
    }
    goto L11;
  }
L20:
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint SytrsAa(char uplo, blasint n, blasint nrhs, const T* a, blasint lda,
                const blasint* ipiv, T* b, blasint ldb, T* work,
                blasint lwork) {
  using R = RealT<T>;
  Wsize lwkopt = 0;
  const T one = R(1.0);
  const Matrix<const T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint k, kp;
  bool lquery, upper;
  // The real routine needs one element for an empty problem.
  const Wsize lwkmin = !IsComplex<T>::value && Min(n, nrhs) == 0
                           ? 1
                           : static_cast<Wsize>(n) * 3 - 2;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (lwork < Max<Wsize>(1, lwkmin) && !lquery) {
    info = -10;
  }
  if (info != 0) {
    Xerbla<T>("SYTRS_AA", -info);
    return info;
  } else if (lquery) {
    lwkopt = lwkmin;
    WORK(1) = WorkSize<T>(lwkopt);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Solve A*X = B, where A = U**T*T*U.
    // 1) Forward substitution with U**T
    if (n > 1) {
      // Pivot, P**T * B -> B
      for (k = 1; k <= n; ++k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
      // Compute U**T \ B -> B    [ (U**T \P**T * B) ]
      Trsm('L', 'U', 'T', 'U', n - 1, nrhs, one, A.ptr(1, 2), lda, B.ptr(2, 1),
           ldb);
    }
    // 2) Solve with triangular matrix T
    // Compute T \ B -> B   [ T \ (U**T \P**T * B) ]
    Lacpy('F', 1, n, A.ptr(1, 1), lda + 1, WORK.ptr(n), 1);
    if (n > 1) {
      Lacpy('F', 1, n - 1, A.ptr(1, 2), lda + 1, WORK.ptr(1), 1);
      Lacpy('F', 1, n - 1, A.ptr(1, 2), lda + 1, WORK.ptr(2 * n), 1);
    }
    info = Gtsv(n, nrhs, WORK.ptr(1), WORK.ptr(n), WORK.ptr(2 * n), b, ldb);
    // 3) Backward substitution with U
    if (n > 1) {
      // Compute U \ B -> B   [ U \ (T \ (U**T \P**T * B) ) ]
      Trsm('L', 'U', 'N', 'U', n - 1, nrhs, one, A.ptr(1, 2), lda, B.ptr(2, 1),
           ldb);
      // Pivot, P * B -> B  [ P * (U \ (T \ (U**T \P**T * B) )) ]
      for (k = n; k >= 1; --k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
  } else {
    // Solve A*X = B, where A = L*T*L**T.
    // 1) Forward substitution with L
    if (n > 1) {
      // Pivot, P**T * B -> B
      for (k = 1; k <= n; ++k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
      // Compute L \ B -> B    [ (L \P**T * B) ]
      Trsm('L', 'L', 'N', 'U', n - 1, nrhs, one, A.ptr(2, 1), lda, B.ptr(2, 1),
           ldb);
    }
    // 2) Solve with triangular matrix T
    // Compute T \ B -> B   [ T \ (L \P**T * B) ]
    Lacpy('F', 1, n, A.ptr(1, 1), lda + 1, WORK.ptr(n), 1);
    if (n > 1) {
      Lacpy('F', 1, n - 1, A.ptr(2, 1), lda + 1, WORK.ptr(1), 1);
      Lacpy('F', 1, n - 1, A.ptr(2, 1), lda + 1, WORK.ptr(2 * n), 1);
    }
    info = Gtsv(n, nrhs, WORK.ptr(1), WORK.ptr(n), WORK.ptr(2 * n), b, ldb);
    // 3) Backward substitution with L**T
    if (n > 1) {
      // Compute (L**T \ B) -> B   [ L**T \ (T \ (L \P**T * B) ) ]
      Trsm('L', 'L', 'T', 'U', n - 1, nrhs, one, A.ptr(2, 1), lda, B.ptr(2, 1),
           ldb);
      // Pivot, P * B -> B  [ P * (L**T \ (T \ (L \P**T * B) )) ]
      for (k = n; k >= 1; --k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
  }
  return info;
}

template <typename T>
blasint SysvAa(char uplo, blasint n, blasint nrhs, T* a, blasint lda,
               blasint* ipiv, T* b, blasint ldb, T* work, blasint lwork) {
  Wsize lwkopt = 0, lwkopt_sytrf = 0, lwkopt_sytrs = 0;
  const Matrix<T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  bool lquery;
  const Wsize lwkmin =
      Max<Wsize>(static_cast<Wsize>(n) * 2, static_cast<Wsize>(n) * 3 - 2);
  blasint info = 0;
  lquery = (lwork == -1);
  if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (lwork < (IsComplex<T>::value ? lwkmin : Max<Wsize>(1, lwkmin)) &&
             !lquery) {
    info = -10;
  }
  if (info == 0) {
    info = SytrfAa(uplo, n, a, lda, ipiv, work, -1);
    lwkopt_sytrf = static_cast<Wsize>(std::real(WORK(1)));
    info = SytrsAa(uplo, n, nrhs, a, lda, ipiv, b, ldb, work, -1);
    lwkopt_sytrs = static_cast<Wsize>(std::real(WORK(1)));
    lwkopt = Max<Wsize>(lwkopt_sytrf, lwkopt_sytrs);
    if constexpr (!IsComplex<T>::value) lwkopt = Max<Wsize>(1, lwkmin, lwkopt);
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("SYSV_AA", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Compute the factorization A = U**T*T*U or A = L*T*L**T.
  info = SytrfAa(uplo, n, a, lda, ipiv, work, lwork);
  if (info == 0) {
    // Solve the system A*X = B, overwriting B with X.
    info = SytrsAa(uplo, n, nrhs, a, lda, ipiv, b, ldb, work, lwork);
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
void LahefAa(char uplo, blasint j1, blasint m, blasint nb, T* a, blasint lda,
             blasint* ipiv, T* h, blasint ldh, T* work) {
  const T zero = T(0);
  const T one = T(1);
  const Matrix<T> A(a, lda);
  const Matrix<T> H(h, ldh);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint i1, i2, j, k, k1, mj;
  T alpha, piv;
  j = 1;
  // K1 is the first column of the panel to be factorized
  // i.e.,  K1 is 2 for the first block column, and 1 for the rest of the blocks
  k1 = (2 - j1) + 1;
  if (Lsame(uplo, 'U')) {
    // Factorize A as U**T*D*U using the upper triangle of A
  L10:
    if (j > Min<blasint>(m, nb)) goto L20;
    // K is the column to be factorized
    // when being called from ZHETRF_AA,
    // > for the first block column, J1 is 1, hence J1+J-1 is J,
    // > for the rest of the columns, J1 is 2, and J1+J-1 is J+1,
    k = j1 + j - 1;
    if (j == m) {
      // Only need to compute T(J, J)
      mj = 1;
    } else {
      mj = m - j + 1;
    }
    // H(J:N, J) := A(J, J:N) - H(J:N, 1:(J-1)) * L(J1:(J-1), J),
    // where H(J:N, J) has been initialized to be A(J, J:N)
    if (k > 2) {
      // K is the column to be factorized
      // > for the first block column, K is J, skipping the first two
      // columns
      // > for the rest of the columns, K is J+1, skipping only the
      // first column
      Lacgv(j - k1, A.ptr(1, j), 1);
      Gemv('N', mj, j - k1, -one, H.ptr(j, k1), ldh, A.ptr(1, j), 1, one,
           H.ptr(j, j), 1);
      Lacgv(j - k1, A.ptr(1, j), 1);
    }
    // Copy H(i:n, i) into WORK
    Copy(mj, H.ptr(j, j), 1, WORK.ptr(1), 1);
    if (j > k1) {
      // Compute WORK := WORK - L(J-1, J:N) * T(J-1,J),
      // where A(J-1, J) stores T(J-1, J) and A(J-2, J:N) stores U(J-1, J:N)
      alpha = -Conj(A(k - 1, j));
      Axpy(mj, alpha, A.ptr(k - 2, j), lda, WORK.ptr(1), 1);
    }
    // Set A(J, J) = T(J, J)
    A(k, j) = std::real(WORK(1));
    if (j < m) {
      // Compute WORK(2:N) = T(J, J) L(J, (J+1):N)
      // where A(J, J) stores T(J, J) and A(J-1, (J+1):N) stores U(J, (J+1):N)
      if (k > 1) {
        alpha = -A(k, j);
        Axpy(m - j, alpha, A.ptr(k - 1, j + 1), lda, WORK.ptr(2), 1);
      }
      // Find max(|WORK(2:n)|)
      i2 = Iamax(m - j, WORK.ptr(2), 1) + 1;
      piv = WORK(i2);
      // Apply hermitian pivot
      if ((i2 != 2) && (piv != T(0))) {
        // Swap WORK(I1) and WORK(I2)
        i1 = 2;
        WORK(i2) = WORK(i1);
        WORK(i1) = piv;
        // Swap A(I1, I1+1:N) with A(I1+1:N, I2)
        i1 = i1 + j - 1;
        i2 = i2 + j - 1;
        Swap(i2 - i1 - 1, A.ptr(j1 + i1 - 1, i1 + 1), lda, A.ptr(j1 + i1, i2),
             1);
        Lacgv(i2 - i1, A.ptr(j1 + i1 - 1, i1 + 1), lda);
        Lacgv(i2 - i1 - 1, A.ptr(j1 + i1, i2), 1);
        // Swap A(I1, I2+1:N) with A(I2, I2+1:N)
        if (i2 < m)
          Swap(m - i2, A.ptr(j1 + i1 - 1, i2 + 1), lda,
               A.ptr(j1 + i2 - 1, i2 + 1), lda);
        // Swap A(I1, I1) with A(I2,I2)
        piv = A(i1 + j1 - 1, i1);
        A(j1 + i1 - 1, i1) = A(j1 + i2 - 1, i2);
        A(j1 + i2 - 1, i2) = piv;
        // Swap H(I1, 1:J1) with H(I2, 1:J1)
        Swap(i1 - 1, H.ptr(i1, 1), ldh, H.ptr(i2, 1), ldh);
        IPIV(i1) = i2;
        if (i1 > (k1 - 1)) {
          // Swap L(1:I1-1, I1) with L(1:I1-1, I2),
          // skipping the first column
          Swap(i1 - k1 + 1, A.ptr(1, i1), 1, A.ptr(1, i2), 1);
        }
      } else {
        IPIV(j + 1) = j + 1;
      }
      // Set A(J, J+1) = T(J, J+1)
      A(k, j + 1) = WORK(2);
      if (j < nb) {
        // Copy A(J+1:N, J+1) into H(J:N, J),
        Copy(m - j, A.ptr(k + 1, j + 1), lda, H.ptr(j + 1, j + 1), 1);
      }
      // Compute L(J+2, J+1) = WORK( 3:N ) / T(J, J+1),
      // where A(J, J+1) = T(J, J+1) and A(J+2:N, J) = L(J+2:N, J+1)
      if (j < (m - 1)) {
        if (A(k, j + 1) != zero) {
          alpha = one / A(k, j + 1);
          Copy(m - j - 1, WORK.ptr(3), 1, A.ptr(k, j + 2), lda);
          Scal(m - j - 1, alpha, A.ptr(k, j + 2), lda);
        } else {
          Laset('F', 1, m - j - 1, zero, zero, A.ptr(k, j + 2), lda);
        }
      }
    }
    j = j + 1;
    goto L10;
  L20:;
  } else {
    // Factorize A as L*D*L**T using the lower triangle of A
  L30:
    if (j > Min<blasint>(m, nb)) goto L40;
    // K is the column to be factorized
    // when being called from ZHETRF_AA,
    // > for the first block column, J1 is 1, hence J1+J-1 is J,
    // > for the rest of the columns, J1 is 2, and J1+J-1 is J+1,
    k = j1 + j - 1;
    if (j == m) {
      // Only need to compute T(J, J)
      mj = 1;
    } else {
      mj = m - j + 1;
    }
    // H(J:N, J) := A(J:N, J) - H(J:N, 1:(J-1)) * L(J, J1:(J-1))^T,
    // where H(J:N, J) has been initialized to be A(J:N, J)
    if (k > 2) {
      // K is the column to be factorized
      // > for the first block column, K is J, skipping the first two
      // columns
      // > for the rest of the columns, K is J+1, skipping only the
      // first column
      Lacgv(j - k1, A.ptr(j, 1), lda);
      Gemv('N', mj, j - k1, -one, H.ptr(j, k1), ldh, A.ptr(j, 1), lda, one,
           H.ptr(j, j), 1);
      Lacgv(j - k1, A.ptr(j, 1), lda);
    }
    // Copy H(J:N, J) into WORK
    Copy(mj, H.ptr(j, j), 1, WORK.ptr(1), 1);
    if (j > k1) {
      // Compute WORK := WORK - L(J:N, J-1) * T(J-1,J),
      // where A(J-1, J) = T(J-1, J) and A(J, J-2) = L(J, J-1)
      alpha = -Conj(A(j, k - 1));
      Axpy(mj, alpha, A.ptr(j, k - 2), 1, WORK.ptr(1), 1);
    }
    // Set A(J, J) = T(J, J)
    A(j, k) = std::real(WORK(1));
    if (j < m) {
      // Compute WORK(2:N) = T(J, J) L((J+1):N, J)
      // where A(J, J) = T(J, J) and A((J+1):N, J-1) = L((J+1):N, J)
      if (k > 1) {
        alpha = -A(j, k);
        Axpy(m - j, alpha, A.ptr(j + 1, k - 1), 1, WORK.ptr(2), 1);
      }
      // Find max(|WORK(2:n)|)
      i2 = Iamax(m - j, WORK.ptr(2), 1) + 1;
      piv = WORK(i2);
      // Apply hermitian pivot
      if ((i2 != 2) && (piv != T(0))) {
        // Swap WORK(I1) and WORK(I2)
        i1 = 2;
        WORK(i2) = WORK(i1);
        WORK(i1) = piv;
        // Swap A(I1+1:N, I1) with A(I2, I1+1:N)
        i1 = i1 + j - 1;
        i2 = i2 + j - 1;
        Swap(i2 - i1 - 1, A.ptr(i1 + 1, j1 + i1 - 1), 1, A.ptr(i2, j1 + i1),
             lda);
        Lacgv(i2 - i1, A.ptr(i1 + 1, j1 + i1 - 1), 1);
        Lacgv(i2 - i1 - 1, A.ptr(i2, j1 + i1), lda);
        // Swap A(I2+1:N, I1) with A(I2+1:N, I2)
        if (i2 < m)
          Swap(m - i2, A.ptr(i2 + 1, j1 + i1 - 1), 1,
               A.ptr(i2 + 1, j1 + i2 - 1), 1);
        // Swap A(I1, I1) with A(I2, I2)
        piv = A(i1, j1 + i1 - 1);
        A(i1, j1 + i1 - 1) = A(i2, j1 + i2 - 1);
        A(i2, j1 + i2 - 1) = piv;
        // Swap H(I1, I1:J1) with H(I2, I2:J1)
        Swap(i1 - 1, H.ptr(i1, 1), ldh, H.ptr(i2, 1), ldh);
        IPIV(i1) = i2;
        if (i1 > (k1 - 1)) {
          // Swap L(1:I1-1, I1) with L(1:I1-1, I2),
          // skipping the first column
          Swap(i1 - k1 + 1, A.ptr(i1, 1), lda, A.ptr(i2, 1), lda);
        }
      } else {
        IPIV(j + 1) = j + 1;
      }
      // Set A(J+1, J) = T(J+1, J)
      A(j + 1, k) = WORK(2);
      if (j < nb) {
        // Copy A(J+1:N, J+1) into H(J+1:N, J),
        Copy(m - j, A.ptr(j + 1, k + 1), 1, H.ptr(j + 1, j + 1), 1);
      }
      // Compute L(J+2, J+1) = WORK( 3:N ) / T(J, J+1),
      // where A(J, J+1) = T(J, J+1) and A(J+2:N, J) = L(J+2:N, J+1)
      if (j < (m - 1)) {
        if (A(j + 1, k) != zero) {
          alpha = one / A(j + 1, k);
          Copy(m - j - 1, WORK.ptr(3), 1, A.ptr(j + 2, k), 1);
          Scal(m - j - 1, alpha, A.ptr(j + 2, k), 1);
        } else {
          Laset('F', m - j - 1, 1, zero, zero, A.ptr(j + 2, k), lda);
        }
      }
    }
    j = j + 1;
    goto L30;
  L40:;
  }
}

template <typename T>
blasint HetrfAa(char uplo, blasint n, T* a, blasint lda, blasint* ipiv, T* work,
                blasint lwork) {
  Wsize lwkopt = 0, lwkmin = 0;
  const char opts[2] = {uplo, '\0'};
  const T one = T(1);
  const Matrix<T> A(a, lda);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint j, j1, j2, j3, jb, k1, k2, mj, nb, nj;
  bool lquery, upper;
  T alpha;
  nb = Ilaenv<T>(1, "HETRF_AA", opts, n, -1, -1, -1);
  // Test the input parameters.
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  if (n <= 1) {
    lwkmin = 1;
    lwkopt = 1;
  } else {
    lwkmin = static_cast<Wsize>(n) * 2;
    lwkopt = (static_cast<Wsize>(nb) + 1) * n;
  }
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < lwkmin && !lquery) {
    info = -7;
  }
  if (info == 0) {
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("HETRF_AA", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Quick return
  if (n == 0) {
    return info;
  }
  IPIV(1) = 1;
  if (n == 1) {
    A(1, 1) = std::real(A(1, 1));
    return info;
  }
  // Adjust block size based on the workspace size
  if (lwork < ((1 + nb) * n)) {
    nb = (lwork - n) / n;
  }
  if (upper) {
    // Factorize A as U**H*D*U using the upper triangle of A
    // copy first row A(1, 1:N) into H(1:n) (stored in WORK(1:N))
    Copy(n, A.ptr(1, 1), lda, WORK.ptr(1), 1);
    // J is the main loop index, increasing from 1 to N in steps of
    // JB, where JB is the number of columns factorized by ZLAHEF;
    // JB is either NB, or N-J+1 for the last block
    j = 0;
  L10:
    if (j >= n) goto L20;
    // each step of the main loop
    // J is the last column of the previous panel
    // J1 is the first column of the current panel
    // K1 identifies if the previous column of the panel has been
    // explicitly stored, e.g., K1=1 for the first panel, and
    // K1=0 for the rest
    j1 = j + 1;
    jb = Min<blasint>(n - j1 + 1, nb);
    k1 = Max<blasint>(1, j) - j;
    // Panel factorization
    LahefAa(uplo, 2 - k1, n - j, jb, A.ptr(Max<blasint>(1, j), j + 1), lda,
            IPIV.ptr(j + 1), work, n, WORK.ptr(static_cast<Wsize>(n) * nb + 1));
    // Adjust IPIV and apply it back (J-th step picks (J+1)-th pivot)
    for (j2 = j + 2; j2 <= Min<blasint>(n, j + jb + 1); ++j2) {
      IPIV(j2) = IPIV(j2) + j;
      if ((j2 != IPIV(j2)) && ((j1 - k1) > 2)) {
        Swap(j1 - k1 - 2, A.ptr(1, j2), 1, A.ptr(1, IPIV(j2)), 1);
      }
    }
    j = j + jb;
    // Trailing submatrix update, where
    // the row A(J1-1, J2-1:N) stores U(J1, J2+1:N) and
    // WORK stores the current block of the auxiriarly matrix H
    if (j < n) {
      // if the first panel and JB=1 (NB=1), then nothing to do
      if (j1 > 1 || jb > 1) {
        // Merge rank-1 update with BLAS-3 update
        alpha = Conj(A(j, j + 1));
        A(j, j + 1) = one;
        Copy(n - j, A.ptr(j - 1, j + 1), lda,
             WORK.ptr((j + 1 - j1 + 1) + jb * n), 1);
        Scal(n - j, alpha, WORK.ptr((j + 1 - j1 + 1) + jb * n), 1);
        // K1 identifies if the previous column of the panel has been
        // explicitly stored, e.g., K1=0 and K2=1 for the first panel,
        // and K1=1 and K2=0 for the rest
        if (j1 > 1) {
          // Not first panel
          k2 = 1;
        } else {
          // First panel
          k2 = 0;
          // First update skips the first column
          jb = jb - 1;
        }
        for (j2 = j + 1; nb > 0 ? j2 <= n : j2 >= n; j2 += nb) {
          nj = Min<blasint>(nb, n - j2 + 1);
          // Update (J2, J2) diagonal block with ZGEMV
          j3 = j2;
          for (mj = nj - 1; mj >= 1; --mj) {
            Gemm('C', 'T', 1, mj, jb + 1, -one, A.ptr(j1 - k2, j3), lda,
                 WORK.ptr((j3 - j1 + 1) + k1 * n), n, one, A.ptr(j3, j3), lda);
            j3 = j3 + 1;
          }
          // Update off-diagonal block of J2-th block row with ZGEMM
          Gemm('C', 'T', nj, n - j3 + 1, jb + 1, -one, A.ptr(j1 - k2, j2), lda,
               WORK.ptr((j3 - j1 + 1) + k1 * n), n, one, A.ptr(j2, j3), lda);
        }
        // Recover T( J, J+1 )
        A(j, j + 1) = Conj(alpha);
      }
      // WORK(J+1, 1) stores H(J+1, 1)
      Copy(n - j, A.ptr(j + 1, j + 1), lda, WORK.ptr(1), 1);
    }
    goto L10;
  } else {
    // Factorize A as L*D*L**H using the lower triangle of A
    // copy first column A(1:N, 1) into H(1:N, 1)
    // (stored in WORK(1:N))
    Copy(n, A.ptr(1, 1), 1, WORK.ptr(1), 1);
    // J is the main loop index, increasing from 1 to N in steps of
    // JB, where JB is the number of columns factorized by ZLAHEF;
    // JB is either NB, or N-J+1 for the last block
    j = 0;
  L11:
    if (j >= n) goto L20;
    // each step of the main loop
    // J is the last column of the previous panel
    // J1 is the first column of the current panel
    // K1 identifies if the previous column of the panel has been
    // explicitly stored, e.g., K1=1 for the first panel, and
    // K1=0 for the rest
    j1 = j + 1;
    jb = Min<blasint>(n - j1 + 1, nb);
    k1 = Max<blasint>(1, j) - j;
    // Panel factorization
    LahefAa(uplo, 2 - k1, n - j, jb, A.ptr(j + 1, Max<blasint>(1, j)), lda,
            IPIV.ptr(j + 1), work, n, WORK.ptr(static_cast<Wsize>(n) * nb + 1));
    // Adjust IPIV and apply it back (J-th step picks (J+1)-th pivot)
    for (j2 = j + 2; j2 <= Min<blasint>(n, j + jb + 1); ++j2) {
      IPIV(j2) = IPIV(j2) + j;
      if ((j2 != IPIV(j2)) && ((j1 - k1) > 2)) {
        Swap(j1 - k1 - 2, A.ptr(j2, 1), lda, A.ptr(IPIV(j2), 1), lda);
      }
    }
    j = j + jb;
    // Trailing submatrix update, where
    // A(J2+1, J1-1) stores L(J2+1, J1) and
    // WORK(J2+1, 1) stores H(J2+1, 1)
    if (j < n) {
      // if the first panel and JB=1 (NB=1), then nothing to do
      if (j1 > 1 || jb > 1) {
        // Merge rank-1 update with BLAS-3 update
        alpha = Conj(A(j + 1, j));
        A(j + 1, j) = one;
        Copy(n - j, A.ptr(j + 1, j - 1), 1, WORK.ptr((j + 1 - j1 + 1) + jb * n),
             1);
        Scal(n - j, alpha, WORK.ptr((j + 1 - j1 + 1) + jb * n), 1);
        // K1 identifies if the previous column of the panel has been
        // explicitly stored, e.g., K1=0 and K2=1 for the first panel,
        // and K1=1 and K2=0 for the rest
        if (j1 > 1) {
          // Not first panel
          k2 = 1;
        } else {
          // First panel
          k2 = 0;
          // First update skips the first column
          jb = jb - 1;
        }
        for (j2 = j + 1; nb > 0 ? j2 <= n : j2 >= n; j2 += nb) {
          nj = Min<blasint>(nb, n - j2 + 1);
          // Update (J2, J2) diagonal block with ZGEMV
          j3 = j2;
          for (mj = nj - 1; mj >= 1; --mj) {
            Gemm('N', 'C', mj, 1, jb + 1, -one,
                 WORK.ptr((j3 - j1 + 1) + k1 * n), n, A.ptr(j3, j1 - k2), lda,
                 one, A.ptr(j3, j3), lda);
            j3 = j3 + 1;
          }
          // Update off-diagonal block of J2-th block column with ZGEMM
          Gemm('N', 'C', n - j3 + 1, nj, jb + 1, -one,
               WORK.ptr((j3 - j1 + 1) + k1 * n), n, A.ptr(j2, j1 - k2), lda,
               one, A.ptr(j3, j2), lda);
        }
        // Recover T( J+1, J )
        A(j + 1, j) = Conj(alpha);
      }
      // WORK(J+1, 1) stores H(J+1, 1)
      Copy(n - j, A.ptr(j + 1, j + 1), 1, WORK.ptr(1), 1);
    }
    goto L11;
  }
L20:
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint HetrsAa(char uplo, blasint n, blasint nrhs, const T* a, blasint lda,
                const blasint* ipiv, T* b, blasint ldb, T* work,
                blasint lwork) {
  using R = RealT<T>;
  Wsize lwkmin = 0;
  const T one = R(1.0);
  const Matrix<const T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint k, kp;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  if (Min<blasint>(n, nrhs) == 0) {
    lwkmin = 1;
  } else {
    lwkmin = 3 * n - 2;
  }
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (lwork < lwkmin && !lquery) {
    info = -10;
  }
  if (info != 0) {
    Xerbla<T>("HETRS_AA", -info);
    return info;
  } else if (lquery) {
    WORK(1) = WorkSize<T>(lwkmin);
    return info;
  }
  // Quick return if possible
  if (Min<blasint>(n, nrhs) == 0) return info;
  if (upper) {
    // Solve A*X = B, where A = U**H*T*U.
    // 1) Forward substitution with U**H
    if (n > 1) {
      // Pivot, P**T * B -> B
      for (k = 1; k <= n; ++k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
      // Compute U**H \ B -> B    [ (U**H \P**T * B) ]
      Trsm('L', 'U', 'C', 'U', n - 1, nrhs, one, A.ptr(1, 2), lda, B.ptr(2, 1),
           ldb);
    }
    // 2) Solve with triangular matrix T
    // Compute T \ B -> B   [ T \ (U**H \P**T * B) ]
    Lacpy('F', 1, n, A.ptr(1, 1), lda + 1, WORK.ptr(n), 1);
    if (n > 1) {
      Lacpy('F', 1, n - 1, A.ptr(1, 2), lda + 1, WORK.ptr(2 * n), 1);
      Lacpy('F', 1, n - 1, A.ptr(1, 2), lda + 1, WORK.ptr(1), 1);
      Lacgv(n - 1, WORK.ptr(1), 1);
    }
    info = Gtsv(n, nrhs, WORK.ptr(1), WORK.ptr(n), WORK.ptr(2 * n), b, ldb);
    // 3) Backward substitution with U
    if (n > 1) {
      // Compute U \ B -> B   [ U \ (T \ (U**H \P**T * B) ) ]
      Trsm('L', 'U', 'N', 'U', n - 1, nrhs, one, A.ptr(1, 2), lda, B.ptr(2, 1),
           ldb);
      // Pivot, P * B  [ P * (U**H \ (T \ (U \P**T * B) )) ]
      for (k = n; k >= 1; --k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
  } else {
    // Solve A*X = B, where A = L*T*L**H.
    // 1) Forward substitution with L
    if (n > 1) {
      // Pivot, P**T * B -> B
      for (k = 1; k <= n; ++k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
      // Compute L \ B -> B    [ (L \P**T * B) ]
      Trsm('L', 'L', 'N', 'U', n - 1, nrhs, one, A.ptr(2, 1), lda, B.ptr(2, 1),
           ldb);
    }
    // 2) Solve with triangular matrix T
    // Compute T \ B -> B   [ T \ (L \P**T * B) ]
    Lacpy('F', 1, n, A.ptr(1, 1), lda + 1, WORK.ptr(n), 1);
    if (n > 1) {
      Lacpy('F', 1, n - 1, A.ptr(2, 1), lda + 1, WORK.ptr(1), 1);
      Lacpy('F', 1, n - 1, A.ptr(2, 1), lda + 1, WORK.ptr(2 * n), 1);
      Lacgv(n - 1, WORK.ptr(2 * n), 1);
    }
    info = Gtsv(n, nrhs, WORK.ptr(1), WORK.ptr(n), WORK.ptr(2 * n), b, ldb);
    // 3) Backward substitution with L**H
    if (n > 1) {
      // Compute L**H \ B -> B   [ L**H \ (T \ (L \P**T * B) ) ]
      Trsm('L', 'L', 'C', 'U', n - 1, nrhs, one, A.ptr(2, 1), lda, B.ptr(2, 1),
           ldb);
      // Pivot, P * B  [ P * (L**H \ (T \ (L \P**T * B) )) ]
      for (k = n; k >= 1; --k) {
        kp = IPIV(k);
        if (kp != k) Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
  }
  return info;
}

template <typename T>
blasint HesvAa(char uplo, blasint n, blasint nrhs, T* a, blasint lda,
               blasint* ipiv, T* b, blasint ldb, T* work, blasint lwork) {
  Wsize lwkopt = 0, lwkmin = 0, lwkopt_hetrf = 0, lwkopt_hetrs = 0;
  const Matrix<T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  bool lquery;
  blasint info = 0;
  lquery = (lwork == -1);
  lwkmin = Max<blasint>(1, 2 * n, 3 * n - 2);
  if (!Lsame(uplo, 'U') && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -8;
  } else if (lwork < lwkmin && !lquery) {
    info = -10;
  }
  if (info == 0) {
    info = HetrfAa(uplo, n, a, lda, ipiv, work, -1);
    lwkopt_hetrf = static_cast<Wsize>(std::real(WORK(1)));
    info = HetrsAa(uplo, n, nrhs, a, lda, ipiv, b, ldb, work, -1);
    lwkopt_hetrs = static_cast<Wsize>(std::real(WORK(1)));
    lwkopt = Max<Wsize>(lwkmin, lwkopt_hetrf, lwkopt_hetrs);
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("HESV_AA", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Compute the factorization A = U**H*T*U or A = L*T*L**H.
  info = HetrfAa(uplo, n, a, lda, ipiv, work, lwork);
  if (info == 0) {
    // Solve the system A*X = B, overwriting B with X.
    info = HetrsAa(uplo, n, nrhs, a, lda, ipiv, b, ldb, work, lwork);
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                       \
  template void LasyfAa<T>(char, blasint, blasint, blasint, T*, blasint,    \
                           blasint*, T*, blasint, T*);                      \
  template blasint SytrfAa<T>(char, blasint, T*, blasint, blasint*, T*,     \
                              blasint);                                     \
  template blasint SytrsAa<T>(char, blasint, blasint, const T*, blasint,    \
                              const blasint*, T*, blasint, T*, blasint);    \
  template blasint SysvAa<T>(char, blasint, blasint, T*, blasint, blasint*, \
                             T*, blasint, T*, blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                               \
  template void LahefAa<T>(char, blasint, blasint, blasint, T*, blasint,    \
                           blasint*, T*, blasint, T*);                      \
  template blasint HetrfAa<T>(char, blasint, T*, blasint, blasint*, T*,     \
                              blasint);                                     \
  template blasint HetrsAa<T>(char, blasint, blasint, const T*, blasint,    \
                              const blasint*, T*, blasint, T*, blasint);    \
  template blasint HesvAa<T>(char, blasint, blasint, T*, blasint, blasint*, \
                             T*, blasint, T*, blasint);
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

HWYBLAS_API void slasyf_aa_(const char* uplo, const hwyblas_int* j1,
                            const hwyblas_int* m, const hwyblas_int* nb,
                            float* a, const hwyblas_int* lda, hwyblas_int* ipiv,
                            float* h, const hwyblas_int* ldh, float* work,
                            size_t /*uplo_len*/) {
  lapack::LasyfAa<float>(*uplo, *j1, *m, *nb, a, *lda, ipiv, h, *ldh, work);
}

HWYBLAS_API void dlasyf_aa_(const char* uplo, const hwyblas_int* j1,
                            const hwyblas_int* m, const hwyblas_int* nb,
                            double* a, const hwyblas_int* lda,
                            hwyblas_int* ipiv, double* h,
                            const hwyblas_int* ldh, double* work,
                            size_t /*uplo_len*/) {
  lapack::LasyfAa<double>(*uplo, *j1, *m, *nb, a, *lda, ipiv, h, *ldh, work);
}

HWYBLAS_API void clasyf_aa_(const char* uplo, const hwyblas_int* j1,
                            const hwyblas_int* m, const hwyblas_int* nb,
                            float* a, const hwyblas_int* lda, hwyblas_int* ipiv,
                            float* h, const hwyblas_int* ldh, float* work,
                            size_t /*uplo_len*/) {
  lapack::LasyfAa<c32>(*uplo, *j1, *m, *nb, As<c32>(a), *lda, ipiv, As<c32>(h),
                       *ldh, As<c32>(work));
}

HWYBLAS_API void zlasyf_aa_(const char* uplo, const hwyblas_int* j1,
                            const hwyblas_int* m, const hwyblas_int* nb,
                            double* a, const hwyblas_int* lda,
                            hwyblas_int* ipiv, double* h,
                            const hwyblas_int* ldh, double* work,
                            size_t /*uplo_len*/) {
  lapack::LasyfAa<c64>(*uplo, *j1, *m, *nb, As<c64>(a), *lda, ipiv, As<c64>(h),
                       *ldh, As<c64>(work));
}

HWYBLAS_API void ssytrf_aa_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, hwyblas_int* ipiv,
                            float* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrfAa<float>(*uplo, *n, a, *lda, ipiv, work, *lwork);
}

HWYBLAS_API void dsytrf_aa_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, hwyblas_int* ipiv,
                            double* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrfAa<double>(*uplo, *n, a, *lda, ipiv, work, *lwork);
}

HWYBLAS_API void csytrf_aa_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, hwyblas_int* ipiv,
                            float* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrfAa<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work),
                               *lwork);
}

HWYBLAS_API void zsytrf_aa_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, hwyblas_int* ipiv,
                            double* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::SytrfAa<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work),
                               *lwork);
}

HWYBLAS_API void ssytrs_aa_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nrhs, const float* a,
                            const hwyblas_int* lda, const hwyblas_int* ipiv,
                            float* b, const hwyblas_int* ldb, float* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::SytrsAa<float>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb, work,
                                 *lwork);
}

HWYBLAS_API void dsytrs_aa_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nrhs, const double* a,
                            const hwyblas_int* lda, const hwyblas_int* ipiv,
                            double* b, const hwyblas_int* ldb, double* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::SytrsAa<double>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb,
                                  work, *lwork);
}

HWYBLAS_API void csytrs_aa_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nrhs, const float* a,
                            const hwyblas_int* lda, const hwyblas_int* ipiv,
                            float* b, const hwyblas_int* ldb, float* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info =
      lapack::SytrsAa<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(a)),
                           *lda, ipiv, As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zsytrs_aa_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nrhs, const double* a,
                            const hwyblas_int* lda, const hwyblas_int* ipiv,
                            double* b, const hwyblas_int* ldb, double* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info =
      lapack::SytrsAa<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(a)),
                           *lda, ipiv, As<c64>(b), *ldb, As<c64>(work), *lwork);
}

HWYBLAS_API void ssysv_aa_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, float* a,
                           const hwyblas_int* lda, hwyblas_int* ipiv, float* b,
                           const hwyblas_int* ldb, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvAa<float>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb, work,
                                *lwork);
}

HWYBLAS_API void dsysv_aa_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, double* a,
                           const hwyblas_int* lda, hwyblas_int* ipiv, double* b,
                           const hwyblas_int* ldb, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvAa<double>(*uplo, *n, *nrhs, a, *lda, ipiv, b, *ldb, work,
                                 *lwork);
}

HWYBLAS_API void csysv_aa_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, float* a,
                           const hwyblas_int* lda, hwyblas_int* ipiv, float* b,
                           const hwyblas_int* ldb, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvAa<c32>(*uplo, *n, *nrhs, As<c32>(a), *lda, ipiv,
                              As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zsysv_aa_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, double* a,
                           const hwyblas_int* lda, hwyblas_int* ipiv, double* b,
                           const hwyblas_int* ldb, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvAa<c64>(*uplo, *n, *nrhs, As<c64>(a), *lda, ipiv,
                              As<c64>(b), *ldb, As<c64>(work), *lwork);
}

HWYBLAS_API void clahef_aa_(const char* uplo, const hwyblas_int* j1,
                            const hwyblas_int* m, const hwyblas_int* nb,
                            float* a, const hwyblas_int* lda, hwyblas_int* ipiv,
                            float* h, const hwyblas_int* ldh, float* work,
                            size_t /*uplo_len*/) {
  lapack::LahefAa<c32>(*uplo, *j1, *m, *nb, As<c32>(a), *lda, ipiv, As<c32>(h),
                       *ldh, As<c32>(work));
}

HWYBLAS_API void zlahef_aa_(const char* uplo, const hwyblas_int* j1,
                            const hwyblas_int* m, const hwyblas_int* nb,
                            double* a, const hwyblas_int* lda,
                            hwyblas_int* ipiv, double* h,
                            const hwyblas_int* ldh, double* work,
                            size_t /*uplo_len*/) {
  lapack::LahefAa<c64>(*uplo, *j1, *m, *nb, As<c64>(a), *lda, ipiv, As<c64>(h),
                       *ldh, As<c64>(work));
}

HWYBLAS_API void chetrf_aa_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, hwyblas_int* ipiv,
                            float* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::HetrfAa<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work),
                               *lwork);
}

HWYBLAS_API void zhetrf_aa_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, hwyblas_int* ipiv,
                            double* work, const hwyblas_int* lwork,
                            hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::HetrfAa<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work),
                               *lwork);
}

HWYBLAS_API void chetrs_aa_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nrhs, const float* a,
                            const hwyblas_int* lda, const hwyblas_int* ipiv,
                            float* b, const hwyblas_int* ldb, float* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info =
      lapack::HetrsAa<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(a)),
                           *lda, ipiv, As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zhetrs_aa_(const char* uplo, const hwyblas_int* n,
                            const hwyblas_int* nrhs, const double* a,
                            const hwyblas_int* lda, const hwyblas_int* ipiv,
                            double* b, const hwyblas_int* ldb, double* work,
                            const hwyblas_int* lwork, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info =
      lapack::HetrsAa<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(a)),
                           *lda, ipiv, As<c64>(b), *ldb, As<c64>(work), *lwork);
}

HWYBLAS_API void chesv_aa_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, float* a,
                           const hwyblas_int* lda, hwyblas_int* ipiv, float* b,
                           const hwyblas_int* ldb, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::HesvAa<c32>(*uplo, *n, *nrhs, As<c32>(a), *lda, ipiv,
                              As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zhesv_aa_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, double* a,
                           const hwyblas_int* lda, hwyblas_int* ipiv, double* b,
                           const hwyblas_int* ldb, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::HesvAa<c64>(*uplo, *n, *nrhs, As<c64>(a), *lda, ipiv,
                              As<c64>(b), *ldb, As<c64>(work), *lwork);
}

}  // extern "C"
