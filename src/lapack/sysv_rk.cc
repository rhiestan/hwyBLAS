// Solving, inversion and condition estimation with the factorization of
// xSYTRF_RK / xHETRF_RK (xSYTRS_3, xSYTRI_3, xSYTRI_3X, xSYCON_3, xSYSV_RK and
// the xHE routines) and the conversions xSYCONVF and xSYCONVF_ROOK.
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
blasint Syconvf(char uplo, char way, blasint n, T* a, blasint lda, T* e,
                blasint* ipiv) {
  const T zero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  blasint i, ip;
  bool convert, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  convert = Lsame(way, 'C');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!convert && !Lsame(way, 'R')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("SYCONVF", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  if (upper) {
    // Begin A is UPPER
    if (convert) {
      // Convert A (A is upper)
      // Convert VALUE
      // Assign superdiagonal entries of D to array E and zero out
      // corresponding entries in input storage A
      i = n;
      E(1) = zero;
      while (i > 1) {
        if (IPIV(i) < 0) {
          E(i) = A(i - 1, i);
          E(i - 1) = zero;
          A(i - 1, i) = zero;
          i = i - 1;
        } else {
          E(i) = zero;
        }
        i = i - 1;
      }
      // Convert PERMUTATIONS and IPIV
      // Apply permutations to submatrices of upper part of A
      // in factorization order where i decreases from N to 1
      i = n;
      while (i >= 1) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(1:i,N-i:N)
          ip = IPIV(i);
          if (i < n) {
            if (ip != i) {
              Swap(n - i, A.ptr(i, i + 1), lda, A.ptr(ip, i + 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i-1 and IPIV(i) in A(1:i,N-i:N)
          ip = -IPIV(i);
          if (i < n) {
            if (ip != (i - 1)) {
              Swap(n - i, A.ptr(i - 1, i + 1), lda, A.ptr(ip, i + 1), lda);
            }
          }
          // Convert IPIV
          // There is no interchange of rows i and and IPIV(i),
          // so this should be reflected in IPIV format (negative, unlike
          // the reference) for
          // *SYTRF_RK ( or *SYTRF_BK)
          IPIV(i) = -i;
          i = i - 1;
        }
        i = i - 1;
      }
    } else {
      // Revert A (A is upper)
      // Revert PERMUTATIONS and IPIV
      // Apply permutations to submatrices of upper part of A
      // in reverse factorization order where i increases from 1 to N
      i = 1;
      while (i <= n) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(1:i,N-i:N)
          ip = IPIV(i);
          if (i < n) {
            if (ip != i) {
              Swap(n - i, A.ptr(ip, i + 1), lda, A.ptr(i, i + 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i-1 and IPIV(i) in A(1:i,N-i:N)
          i = i + 1;
          ip = -IPIV(i - 1);
          if (i < n) {
            if (ip != (i - 1)) {
              Swap(n - i, A.ptr(ip, i + 1), lda, A.ptr(i - 1, i + 1), lda);
            }
          }
          // Convert IPIV
          // There is one interchange of rows i-1 and IPIV(i-1),
          // so this should be recorded in two consecutive entries
          // in IPIV format for *SYTRF
          IPIV(i) = IPIV(i - 1);
        }
        i = i + 1;
      }
      // Revert VALUE
      // Assign superdiagonal entries of D from array E to
      // superdiagonal entries of A.
      i = n;
      while (i > 1) {
        if (IPIV(i) < 0) {
          A(i - 1, i) = E(i);
          i = i - 1;
        }
        i = i - 1;
      }
      // End A is UPPER
    }
  } else {
    // Begin A is LOWER
    if (convert) {
      // Convert A (A is lower)
      // Convert VALUE
      // Assign subdiagonal entries of D to array E and zero out
      // corresponding entries in input storage A
      i = 1;
      E(n) = zero;
      while (i <= n) {
        if (i < n && IPIV(i) < 0) {
          E(i) = A(i + 1, i);
          E(i + 1) = zero;
          A(i + 1, i) = zero;
          i = i + 1;
        } else {
          E(i) = zero;
        }
        i = i + 1;
      }
      // Convert PERMUTATIONS and IPIV
      // Apply permutations to submatrices of lower part of A
      // in factorization order where k increases from 1 to N
      i = 1;
      while (i <= n) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(i:N,1:i-1)
          ip = IPIV(i);
          if (i > 1) {
            if (ip != i) {
              Swap(i - 1, A.ptr(i, 1), lda, A.ptr(ip, 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i+1 and IPIV(i) in A(i:N,1:i-1)
          ip = -IPIV(i);
          if (i > 1) {
            if (ip != (i + 1)) {
              Swap(i - 1, A.ptr(i + 1, 1), lda, A.ptr(ip, 1), lda);
            }
          }
          // Convert IPIV
          // There is no interchange of rows i and and IPIV(i),
          // so this should be reflected in IPIV format (negative, unlike
          // the reference) for
          // *SYTRF_RK ( or *SYTRF_BK)
          IPIV(i) = -i;
          i = i + 1;
        }
        i = i + 1;
      }
    } else {
      // Revert A (A is lower)
      // Revert PERMUTATIONS and IPIV
      // Apply permutations to submatrices of lower part of A
      // in reverse factorization order where i decreases from N to 1
      i = n;
      while (i >= 1) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(i:N,1:i-1)
          ip = IPIV(i);
          if (i > 1) {
            if (ip != i) {
              Swap(i - 1, A.ptr(ip, 1), lda, A.ptr(i, 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i+1 and IPIV(i) in A(i:N,1:i-1)
          i = i - 1;
          ip = -IPIV(i + 1);
          if (i > 1) {
            if (ip != (i + 1)) {
              Swap(i - 1, A.ptr(ip, 1), lda, A.ptr(i + 1, 1), lda);
            }
          }
          // Convert IPIV
          // There is one interchange of rows i+1 and IPIV(i+1),
          // so this should be recorded in consecutive entries
          // in IPIV format for *SYTRF
          IPIV(i) = IPIV(i + 1);
        }
        i = i - 1;
      }
      // Revert VALUE
      // Assign subdiagonal entries of D from array E to
      // subdiagonal entries of A.
      i = 1;
      while (i <= n - 1) {
        if (IPIV(i) < 0) {
          A(i + 1, i) = E(i);
          i = i + 1;
        }
        i = i + 1;
      }
    }
    // End A is LOWER
  }
  return info;
}

template <typename T>
blasint SyconvfRook(char uplo, char way, blasint n, T* a, blasint lda, T* e,
                    const blasint* ipiv) {
  const T zero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  blasint i, ip, ip2;
  bool convert, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  convert = Lsame(way, 'C');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!convert && !Lsame(way, 'R')) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("SYCONVF_ROOK", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  if (upper) {
    // Begin A is UPPER
    if (convert) {
      // Convert A (A is upper)
      // Convert VALUE
      // Assign superdiagonal entries of D to array E and zero out
      // corresponding entries in input storage A
      i = n;
      E(1) = zero;
      while (i > 1) {
        if (IPIV(i) < 0) {
          E(i) = A(i - 1, i);
          E(i - 1) = zero;
          A(i - 1, i) = zero;
          i = i - 1;
        } else {
          E(i) = zero;
        }
        i = i - 1;
      }
      // Convert PERMUTATIONS
      // Apply permutations to submatrices of upper part of A
      // in factorization order where i decreases from N to 1
      i = n;
      while (i >= 1) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(1:i,N-i:N)
          ip = IPIV(i);
          if (i < n) {
            if (ip != i) {
              Swap(n - i, A.ptr(i, i + 1), lda, A.ptr(ip, i + 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i and IPIV(i) and i-1 and IPIV(i-1)
          // in A(1:i,N-i:N)
          ip = -IPIV(i);
          ip2 = -IPIV(i - 1);
          if (i < n) {
            if (ip != i) {
              Swap(n - i, A.ptr(i, i + 1), lda, A.ptr(ip, i + 1), lda);
            }
            if (ip2 != (i - 1)) {
              Swap(n - i, A.ptr(i - 1, i + 1), lda, A.ptr(ip2, i + 1), lda);
            }
          }
          i = i - 1;
        }
        i = i - 1;
      }
    } else {
      // Revert A (A is upper)
      // Revert PERMUTATIONS
      // Apply permutations to submatrices of upper part of A
      // in reverse factorization order where i increases from 1 to N
      i = 1;
      while (i <= n) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(1:i,N-i:N)
          ip = IPIV(i);
          if (i < n) {
            if (ip != i) {
              Swap(n - i, A.ptr(ip, i + 1), lda, A.ptr(i, i + 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i-1 and IPIV(i-1) and i and IPIV(i)
          // in A(1:i,N-i:N)
          i = i + 1;
          ip = -IPIV(i);
          ip2 = -IPIV(i - 1);
          if (i < n) {
            if (ip2 != (i - 1)) {
              Swap(n - i, A.ptr(ip2, i + 1), lda, A.ptr(i - 1, i + 1), lda);
            }
            if (ip != i) {
              Swap(n - i, A.ptr(ip, i + 1), lda, A.ptr(i, i + 1), lda);
            }
          }
        }
        i = i + 1;
      }
      // Revert VALUE
      // Assign superdiagonal entries of D from array E to
      // superdiagonal entries of A.
      i = n;
      while (i > 1) {
        if (IPIV(i) < 0) {
          A(i - 1, i) = E(i);
          i = i - 1;
        }
        i = i - 1;
      }
      // End A is UPPER
    }
  } else {
    // Begin A is LOWER
    if (convert) {
      // Convert A (A is lower)
      // Convert VALUE
      // Assign subdiagonal entries of D to array E and zero out
      // corresponding entries in input storage A
      i = 1;
      E(n) = zero;
      while (i <= n) {
        if (i < n && IPIV(i) < 0) {
          E(i) = A(i + 1, i);
          E(i + 1) = zero;
          A(i + 1, i) = zero;
          i = i + 1;
        } else {
          E(i) = zero;
        }
        i = i + 1;
      }
      // Convert PERMUTATIONS
      // Apply permutations to submatrices of lower part of A
      // in factorization order where i increases from 1 to N
      i = 1;
      while (i <= n) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(i:N,1:i-1)
          ip = IPIV(i);
          if (i > 1) {
            if (ip != i) {
              Swap(i - 1, A.ptr(i, 1), lda, A.ptr(ip, 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i and IPIV(i) and i+1 and IPIV(i+1)
          // in A(i:N,1:i-1)
          ip = -IPIV(i);
          ip2 = -IPIV(i + 1);
          if (i > 1) {
            if (ip != i) {
              Swap(i - 1, A.ptr(i, 1), lda, A.ptr(ip, 1), lda);
            }
            if (ip2 != (i + 1)) {
              Swap(i - 1, A.ptr(i + 1, 1), lda, A.ptr(ip2, 1), lda);
            }
          }
          i = i + 1;
        }
        i = i + 1;
      }
    } else {
      // Revert A (A is lower)
      // Revert PERMUTATIONS
      // Apply permutations to submatrices of lower part of A
      // in reverse factorization order where i decreases from N to 1
      i = n;
      while (i >= 1) {
        if (IPIV(i) > 0) {
          // 1-by-1 pivot interchange
          // Swap rows i and IPIV(i) in A(i:N,1:i-1)
          ip = IPIV(i);
          if (i > 1) {
            if (ip != i) {
              Swap(i - 1, A.ptr(ip, 1), lda, A.ptr(i, 1), lda);
            }
          }
        } else {
          // 2-by-2 pivot interchange
          // Swap rows i+1 and IPIV(i+1) and i and IPIV(i)
          // in A(i:N,1:i-1)
          i = i - 1;
          ip = -IPIV(i);
          ip2 = -IPIV(i + 1);
          if (i > 1) {
            if (ip2 != (i + 1)) {
              Swap(i - 1, A.ptr(ip2, 1), lda, A.ptr(i + 1, 1), lda);
            }
            if (ip != i) {
              Swap(i - 1, A.ptr(ip, 1), lda, A.ptr(i, 1), lda);
            }
          }
        }
        i = i - 1;
      }
      // Revert VALUE
      // Assign subdiagonal entries of D from array E to
      // subdiagonal entries of A.
      i = 1;
      while (i <= n - 1) {
        if (IPIV(i) < 0) {
          A(i + 1, i) = E(i);
          i = i + 1;
        }
        i = i + 1;
      }
    }
    // End A is LOWER
  }
  return info;
}

template <typename T>
blasint Sytrs3(char uplo, blasint n, blasint nrhs, const T* a, blasint lda,
               const T* e, const blasint* ipiv, T* b, blasint ldb) {
  const T one = T(1);
  const Matrix<const T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  blasint i, j, k, kp;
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
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -9;
  }
  if (info != 0) {
    Xerbla<T>("SYTRS_3", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Begin Upper
    // Solve A*X = B, where A = U*D*U**T.
    // P**T * B
    // Interchange rows K and IPIV(K) of matrix B in the same order
    // that the formation order of IPIV(I) vector for Upper case.
    // (We can do the simple loop over IPIV with decrement -1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = n; k >= 1; --k) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
    // Compute (U \P**T * B) -> B    [ (U \P**T * B) ]
    Trsm('L', 'U', 'N', 'U', n, nrhs, one, a, lda, b, ldb);
    // Compute D \ B -> B   [ D \ (U \P**T * B) ]
    i = n;
    while (i >= 1) {
      if (IPIV(i) > 0) {
        Scal(nrhs, one / A(i, i), B.ptr(i, 1), ldb);
      } else if (i > 1) {
        akm1k = E(i);
        akm1 = A(i - 1, i - 1) / akm1k;
        ak = A(i, i) / akm1k;
        denom = akm1 * ak - one;
        for (j = 1; j <= nrhs; ++j) {
          bkm1 = B(i - 1, j) / akm1k;
          bk = B(i, j) / akm1k;
          B(i - 1, j) = (ak * bkm1 - bk) / denom;
          B(i, j) = (akm1 * bk - bkm1) / denom;
        }
        i = i - 1;
      }
      i = i - 1;
    }
    // Compute (U**T \ B) -> B   [ U**T \ (D \ (U \P**T * B) ) ]
    Trsm('L', 'U', 'T', 'U', n, nrhs, one, a, lda, b, ldb);
    // P * B  [ P * (U**T \ (D \ (U \P**T * B) )) ]
    // Interchange rows K and IPIV(K) of matrix B in reverse order
    // from the formation order of IPIV(I) vector for Upper case.
    // (We can do the simple loop over IPIV with increment 1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = 1; k <= n; k += 1) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
  } else {
    // Begin Lower
    // Solve A*X = B, where A = L*D*L**T.
    // P**T * B
    // Interchange rows K and IPIV(K) of matrix B in the same order
    // that the formation order of IPIV(I) vector for Lower case.
    // (We can do the simple loop over IPIV with increment 1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = 1; k <= n; k += 1) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
    // Compute (L \P**T * B) -> B    [ (L \P**T * B) ]
    Trsm('L', 'L', 'N', 'U', n, nrhs, one, a, lda, b, ldb);
    // Compute D \ B -> B   [ D \ (L \P**T * B) ]
    i = 1;
    while (i <= n) {
      if (IPIV(i) > 0) {
        Scal(nrhs, one / A(i, i), B.ptr(i, 1), ldb);
      } else if (i < n) {
        akm1k = E(i);
        akm1 = A(i, i) / akm1k;
        ak = A(i + 1, i + 1) / akm1k;
        denom = akm1 * ak - one;
        for (j = 1; j <= nrhs; ++j) {
          bkm1 = B(i, j) / akm1k;
          bk = B(i + 1, j) / akm1k;
          B(i, j) = (ak * bkm1 - bk) / denom;
          B(i + 1, j) = (akm1 * bk - bkm1) / denom;
        }
        i = i + 1;
      }
      i = i + 1;
    }
    // Compute (L**T \ B) -> B   [ L**T \ (D \ (L \P**T * B) ) ]
    Trsm('L', 'L', 'T', 'U', n, nrhs, one, a, lda, b, ldb);
    // P * B  [ P * (L**T \ (D \ (L \P**T * B) )) ]
    // Interchange rows K and IPIV(K) of matrix B in reverse order
    // from the formation order of IPIV(I) vector for Lower case.
    // (We can do the simple loop over IPIV with decrement -1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = n; k >= 1; --k) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
    // END Lower
  }
  return info;
}

template <typename T>
blasint Sytri3x(char uplo, blasint n, T* a, blasint lda, const T* e,
                const blasint* ipiv, T* work, blasint nb) {
  const T cone = T(1);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  const Matrix<T> WORK(work, n + nb + 1);
  blasint cut, i, icount, invd, ip, j, k, nnb, u11;
  bool upper;
  T ak, akkp1, akp1, d, t, u01_i_j, u01_ip1_j, u11_i_j, u11_ip1_j;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  // Quick return if possible
  if (info != 0) {
    Xerbla<T>("SYTRI_3X", -info);
    return info;
  }
  if (n == 0) return info;
  // Workspace got Non-diag elements of D
  for (k = 1; k <= n; ++k) {
    WORK(k, 1) = E(k);
  }
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  }
  info = 0;
  // Splitting Workspace
  // U01 is a block ( N, NB+1 )
  // The first element of U01 is in WORK( 1, 1 )
  // U11 is a block ( NB+1, NB+1 )
  // The first element of U11 is in WORK( N+1, 1 )
  u11 = n;
  // INVD is a block ( N, 2 )
  // The first element of INVD is in WORK( 1, INVD )
  invd = nb + 2;
  if (upper) {
    // Begin Upper
    // invA = P * inv(U**T) * inv(D) * inv(U) * P**T.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D) * inv(U)
    k = 1;
    while (k <= n) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = cone / A(k, k);
        WORK(k, invd + 1) = czero;
      } else {
        // 2 x 2 diagonal NNB
        t = WORK(k + 1, 1);
        ak = A(k, k) / t;
        akp1 = A(k + 1, k + 1) / t;
        akkp1 = WORK(k + 1, 1) / t;
        d = t * (ak * akp1 - cone);
        WORK(k, invd) = akp1 / d;
        WORK(k + 1, invd + 1) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k + 1, invd) = WORK(k, invd + 1);
        k = k + 1;
      }
      k = k + 1;
    }
    // inv(U**T) = (inv(U))**T
    // inv(U**T) * inv(D) * inv(U)
    cut = n;
    while (cut > 0) {
      nnb = nb;
      if (cut <= nnb) {
        nnb = cut;
      } else {
        icount = 0;
        // count negative elements,
        for (i = cut + 1 - nnb; i <= cut; ++i) {
          if (IPIV(i) < 0) icount = icount + 1;
        }
        // need a even number for a clear cut
        if (icount % 2 == 1) nnb = nnb + 1;
      }
      cut = cut - nnb;
      // U01 Block
      for (i = 1; i <= cut; ++i) {
        for (j = 1; j <= nnb; ++j) {
          WORK(i, j) = A(i, cut + j);
        }
      }
      // U11 Block
      for (i = 1; i <= nnb; ++i) {
        WORK(u11 + i, i) = cone;
        for (j = 1; j <= i - 1; ++j) {
          WORK(u11 + i, j) = czero;
        }
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = A(cut + i, cut + j);
        }
      }
      // invD * U01
      i = 1;
      while (i <= cut) {
        if (IPIV(i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(i, j) = WORK(i, invd) * WORK(i, j);
          }
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i + 1, j);
            WORK(i, j) =
                WORK(i, invd) * u01_i_j + WORK(i, invd + 1) * u01_ip1_j;
            WORK(i + 1, j) =
                WORK(i + 1, invd) * u01_i_j + WORK(i + 1, invd + 1) * u01_ip1_j;
          }
          i = i + 1;
        }
        i = i + 1;
      }
      // invD1 * U11
      i = 1;
      while (i <= nnb) {
        if (IPIV(cut + i) > 0) {
          for (j = i; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
        } else {
          for (j = i; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i + 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * WORK(u11 + i + 1, j);
            WORK(u11 + i + 1, j) = WORK(cut + i + 1, invd) * u11_i_j +
                                   WORK(cut + i + 1, invd + 1) * u11_ip1_j;
          }
          i = i + 1;
        }
        i = i + 1;
      }
      // U11**T * invD1 * U11 -> U11
      Trmm('L', 'U', 'T', 'U', nnb, nnb, cone, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      // U01**T * invD * U01 -> A( CUT+I, CUT+J )
      Gemm('T', 'N', nnb, nnb, cut, cone, A.ptr(1, cut + 1), lda, work,
           n + nb + 1, czero, WORK.ptr(u11 + 1, 1), n + nb + 1);
      // U11 =  U11**T * invD1 * U11 + U01**T * invD * U01
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
        }
      }
      // U01 =  U00**T * invD0 * U01
      Trmm('L', uplo, 'T', 'U', cut, nnb, cone, a, lda, work, n + nb + 1);
      // Update U01
      for (i = 1; i <= cut; ++i) {
        for (j = 1; j <= nnb; ++j) {
          A(i, cut + j) = WORK(i, j);
        }
      }
      // Next Block
    }
    // Apply PERMUTATIONS P and P**T:
    // P * inv(U**T) * inv(D) * inv(U) * P**T.
    // Interchange rows and columns I and IPIV(I) in reverse order
    // from the formation order of IPIV vector for Upper case.
    // ( We can use a loop over IPIV with increment 1,
    // since the ABS value of IPIV(I) represents the row (column)
    // index of the interchange with row (column) i in both 1x1
    // and 2x2 pivot cases, i.e. we don't need separate code branches
    // for 1x1 and 2x2 pivot cases )
    for (i = 1; i <= n; ++i) {
      ip = std::abs(IPIV(i));
      if (ip != i) {
        if (i < ip) Syswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Syswapr(uplo, n, a, lda, ip, i);
      }
    }
  } else {
    // Begin Lower
    // inv A = P * inv(L**T) * inv(D) * inv(L) * P**T.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D) * inv(L)
    k = n;
    while (k >= 1) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = cone / A(k, k);
        WORK(k, invd + 1) = czero;
      } else {
        // 2 x 2 diagonal NNB
        t = WORK(k - 1, 1);
        ak = A(k - 1, k - 1) / t;
        akp1 = A(k, k) / t;
        akkp1 = WORK(k - 1, 1) / t;
        d = t * (ak * akp1 - cone);
        WORK(k - 1, invd) = akp1 / d;
        WORK(k, invd) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k - 1, invd + 1) = WORK(k, invd + 1);
        k = k - 1;
      }
      k = k - 1;
    }
    // inv(L**T) = (inv(L))**T
    // inv(L**T) * inv(D) * inv(L)
    cut = 0;
    while (cut < n) {
      nnb = nb;
      if ((cut + nnb) > n) {
        nnb = n - cut;
      } else {
        icount = 0;
        // count negative elements,
        for (i = cut + 1; i <= cut + nnb; ++i) {
          if (IPIV(i) < 0) icount = icount + 1;
        }
        // need a even number for a clear cut
        if (icount % 2 == 1) nnb = nnb + 1;
      }
      // L21 Block
      for (i = 1; i <= n - cut - nnb; ++i) {
        for (j = 1; j <= nnb; ++j) {
          WORK(i, j) = A(cut + nnb + i, cut + j);
        }
      }
      // L11 Block
      for (i = 1; i <= nnb; ++i) {
        WORK(u11 + i, i) = cone;
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = czero;
        }
        for (j = 1; j <= i - 1; ++j) {
          WORK(u11 + i, j) = A(cut + i, cut + j);
        }
      }
      // invD*L21
      i = n - cut - nnb;
      while (i >= 1) {
        if (IPIV(cut + nnb + i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(i, j) = WORK(cut + nnb + i, invd) * WORK(i, j);
          }
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i - 1, j);
            WORK(i, j) = WORK(cut + nnb + i, invd) * u01_i_j +
                         WORK(cut + nnb + i, invd + 1) * u01_ip1_j;
            WORK(i - 1, j) = WORK(cut + nnb + i - 1, invd + 1) * u01_i_j +
                             WORK(cut + nnb + i - 1, invd) * u01_ip1_j;
          }
          i = i - 1;
        }
        i = i - 1;
      }
      // invD1*L11
      i = nnb;
      while (i >= 1) {
        if (IPIV(cut + i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
        } else {
          for (j = 1; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i - 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * u11_ip1_j;
            WORK(u11 + i - 1, j) = WORK(cut + i - 1, invd + 1) * u11_i_j +
                                   WORK(cut + i - 1, invd) * u11_ip1_j;
          }
          i = i - 1;
        }
        i = i - 1;
      }
      // L11**T * invD1 * L11 -> L11
      Trmm('L', uplo, 'T', 'U', nnb, nnb, cone, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = 1; j <= i; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      if ((cut + nnb) < n) {
        // L21**T * invD2*L21 -> A( CUT+I, CUT+J )
        Gemm('T', 'N', nnb, nnb, n - nnb - cut, cone,
             A.ptr(cut + nnb + 1, cut + 1), lda, work, n + nb + 1, czero,
             WORK.ptr(u11 + 1, 1), n + nb + 1);
        // L11 =  L11**T * invD1 * L11 + U01**T * invD * U01
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
          }
        }
        // L01 =  L22**T * invD2 * L21
        Trmm('L', uplo, 'T', 'U', n - nnb - cut, nnb, cone,
             A.ptr(cut + nnb + 1, cut + nnb + 1), lda, work, n + nb + 1);
        // Update L21
        for (i = 1; i <= n - cut - nnb; ++i) {
          for (j = 1; j <= nnb; ++j) {
            A(cut + nnb + i, cut + j) = WORK(i, j);
          }
        }
      } else {
        // L11 =  L11**T * invD1 * L11
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = WORK(u11 + i, j);
          }
        }
      }
      // Next Block
      cut = cut + nnb;
    }
    // Apply PERMUTATIONS P and P**T:
    // P * inv(L**T) * inv(D) * inv(L) * P**T.
    // Interchange rows and columns I and IPIV(I) in reverse order
    // from the formation order of IPIV vector for Lower case.
    // ( We can use a loop over IPIV with increment -1,
    // since the ABS value of IPIV(I) represents the row (column)
    // index of the interchange with row (column) i in both 1x1
    // and 2x2 pivot cases, i.e. we don't need separate code branches
    // for 1x1 and 2x2 pivot cases )
    for (i = n; i >= 1; --i) {
      ip = std::abs(IPIV(i));
      if (ip != i) {
        if (i < ip) Syswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Syswapr(uplo, n, a, lda, ip, i);
      }
    }
  }
  return info;
}

template <typename T>
blasint Sytri3(char uplo, blasint n, T* a, blasint lda, const T* e,
               const blasint* ipiv, T* work, blasint lwork) {
  Wsize lwkopt = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint nb;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  // Determine the block size
  nb = Max(1, Ilaenv<T>(1, "SYTRI_3", opts, n, -1, -1, -1));
  lwkopt = (static_cast<Wsize>(n) + nb + 1) * (nb + 3);
  // The real routine needs one element for N = 0.
  if constexpr (!IsComplex<T>::value) {
    if (n == 0) lwkopt = 1;
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < lwkopt && !lquery) {
    info = -8;
  }
  if (info != 0) {
    Xerbla<T>("SYTRI_3", -info);
    return info;
  } else if (lquery) {
    WORK(1) = WorkSize<T>(lwkopt);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  info = Sytri3x(uplo, n, a, lda, e, ipiv, work, nb);
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint Sycon3(char uplo, blasint n, const T* a, blasint lda, const T* e,
               const blasint* ipiv, RealT<T> anorm, RealT<T>* rcond_out,
               T* work, blasint* iwork) {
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
  const T czero = T(0);
  const Matrix<const T> A(a, lda);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<T> WORK(work);
  blasint i, kase;
  bool upper;
  R ainvnm;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (anorm < zero) {
    info = -7;
  }
  if (info != 0) {
    Xerbla<T>("SYCON_3", -info);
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
    for (i = n; i >= 1; --i) {
      if (IPIV(i) > 0 && A(i, i) == czero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (i = 1; i <= n; ++i) {
      if (IPIV(i) > 0 && A(i, i) == czero) return info;
    }
  }
  // Estimate the 1-norm of the inverse.
  kase = 0;
L30:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    // Multiply by inv(L*D*L**T) or inv(U*D*U**T).
    info = Sytrs3(uplo, n, 1, a, lda, e, ipiv, work, n);
    goto L30;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint SysvRk(char uplo, blasint n, blasint nrhs, T* a, blasint lda, T* e,
               blasint* ipiv, T* b, blasint ldb, T* work, blasint lwork) {
  Wsize lwkopt = 0;
  const Matrix<T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  bool lquery;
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
    info = -9;
  } else if (lwork < 1 && !lquery) {
    info = -11;
  }
  if (info == 0) {
    if (n == 0) {
      lwkopt = 1;
    } else {
      info = SytrfRk(uplo, n, a, lda, e, ipiv, work, -1);
      lwkopt = static_cast<Wsize>(std::real(WORK(1)));
    }
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("SYSV_RK", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Compute the factorization A = P*U*D*(U**T)*(P**T) or
  // A = P*U*D*(U**T)*(P**T).
  info = SytrfRk(uplo, n, a, lda, e, ipiv, work, lwork);
  if (info == 0) {
    // Solve the system A*X = B with BLAS3 solver, overwriting B with X.
    info = Sytrs3(uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint Hetrs3(char uplo, blasint n, blasint nrhs, const T* a, blasint lda,
               const T* e, const blasint* ipiv, T* b, blasint ldb) {
  using R = RealT<T>;
  const T one = T(1);
  const Matrix<const T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  blasint i, j, k, kp;
  bool upper;
  R s;
  T ak, akm1, akm1k, bk, bkm1, denom;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (nrhs < 0) {
    info = -3;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  } else if (ldb < Max<blasint>(1, n)) {
    info = -9;
  }
  if (info != 0) {
    Xerbla<T>("HETRS_3", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0 || nrhs == 0) return info;
  if (upper) {
    // Begin Upper
    // Solve A*X = B, where A = U*D*U**H.
    // P**T * B
    // Interchange rows K and IPIV(K) of matrix B in the same order
    // that the formation order of IPIV(I) vector for Upper case.
    // (We can do the simple loop over IPIV with decrement -1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = n; k >= 1; --k) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
    // Compute (U \P**T * B) -> B    [ (U \P**T * B) ]
    Trsm('L', 'U', 'N', 'U', n, nrhs, one, a, lda, b, ldb);
    // Compute D \ B -> B   [ D \ (U \P**T * B) ]
    i = n;
    while (i >= 1) {
      if (IPIV(i) > 0) {
        s = std::real(one) / std::real(A(i, i));
        Rscal(nrhs, s, B.ptr(i, 1), ldb);
      } else if (i > 1) {
        akm1k = E(i);
        akm1 = A(i - 1, i - 1) / akm1k;
        ak = A(i, i) / Conj(akm1k);
        denom = akm1 * ak - one;
        for (j = 1; j <= nrhs; ++j) {
          bkm1 = B(i - 1, j) / akm1k;
          bk = B(i, j) / Conj(akm1k);
          B(i - 1, j) = (ak * bkm1 - bk) / denom;
          B(i, j) = (akm1 * bk - bkm1) / denom;
        }
        i = i - 1;
      }
      i = i - 1;
    }
    // Compute (U**H \ B) -> B   [ U**H \ (D \ (U \P**T * B) ) ]
    Trsm('L', 'U', 'C', 'U', n, nrhs, one, a, lda, b, ldb);
    // P * B  [ P * (U**H \ (D \ (U \P**T * B) )) ]
    // Interchange rows K and IPIV(K) of matrix B in reverse order
    // from the formation order of IPIV(I) vector for Upper case.
    // (We can do the simple loop over IPIV with increment 1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = 1; k <= n; k += 1) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
  } else {
    // Begin Lower
    // Solve A*X = B, where A = L*D*L**H.
    // P**T * B
    // Interchange rows K and IPIV(K) of matrix B in the same order
    // that the formation order of IPIV(I) vector for Lower case.
    // (We can do the simple loop over IPIV with increment 1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = 1; k <= n; k += 1) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
    // Compute (L \P**T * B) -> B    [ (L \P**T * B) ]
    Trsm('L', 'L', 'N', 'U', n, nrhs, one, a, lda, b, ldb);
    // Compute D \ B -> B   [ D \ (L \P**T * B) ]
    i = 1;
    while (i <= n) {
      if (IPIV(i) > 0) {
        s = std::real(one) / std::real(A(i, i));
        Rscal(nrhs, s, B.ptr(i, 1), ldb);
      } else if (i < n) {
        akm1k = E(i);
        akm1 = A(i, i) / Conj(akm1k);
        ak = A(i + 1, i + 1) / akm1k;
        denom = akm1 * ak - one;
        for (j = 1; j <= nrhs; ++j) {
          bkm1 = B(i, j) / Conj(akm1k);
          bk = B(i + 1, j) / akm1k;
          B(i, j) = (ak * bkm1 - bk) / denom;
          B(i + 1, j) = (akm1 * bk - bkm1) / denom;
        }
        i = i + 1;
      }
      i = i + 1;
    }
    // Compute (L**H \ B) -> B   [ L**H \ (D \ (L \P**T * B) ) ]
    Trsm('L', 'L', 'C', 'U', n, nrhs, one, a, lda, b, ldb);
    // P * B  [ P * (L**H \ (D \ (L \P**T * B) )) ]
    // Interchange rows K and IPIV(K) of matrix B in reverse order
    // from the formation order of IPIV(I) vector for Lower case.
    // (We can do the simple loop over IPIV with decrement -1,
    // since the ABS value of IPIV(I) represents the row index
    // of the interchange with row i in both 1x1 and 2x2 pivot cases)
    for (k = n; k >= 1; --k) {
      kp = std::abs(IPIV(k));
      if (kp != k) {
        Swap(nrhs, B.ptr(k, 1), ldb, B.ptr(kp, 1), ldb);
      }
    }
    // END Lower
  }
  return info;
}

template <typename T>
blasint Hetri3x(char uplo, blasint n, T* a, blasint lda, const T* e,
                const blasint* ipiv, T* work, blasint nb) {
  using R = RealT<T>;
  const R one = R(1.0);
  const T cone = T(1);
  const T czero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  const Matrix<T> WORK(work, n + nb + 1);
  blasint cut, i, icount, invd, ip, j, k, nnb, u11;
  bool upper;
  R ak, akp1, t;
  T akkp1, d, u01_i_j, u01_ip1_j, u11_i_j, u11_ip1_j;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  // Quick return if possible
  if (info != 0) {
    Xerbla<T>("HETRI_3X", -info);
    return info;
  }
  if (n == 0) return info;
  // Workspace got Non-diag elements of D
  for (k = 1; k <= n; ++k) {
    WORK(k, 1) = E(k);
  }
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && A(info, info) == czero) return info;
    }
  }
  info = 0;
  // Splitting Workspace
  // U01 is a block ( N, NB+1 )
  // The first element of U01 is in WORK( 1, 1 )
  // U11 is a block ( NB+1, NB+1 )
  // The first element of U11 is in WORK( N+1, 1 )
  u11 = n;
  // INVD is a block ( N, 2 )
  // The first element of INVD is in WORK( 1, INVD )
  invd = nb + 2;
  if (upper) {
    // Begin Upper
    // invA = P * inv(U**H) * inv(D) * inv(U) * P**T.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D) * inv(U)
    k = 1;
    while (k <= n) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = one / std::real(A(k, k));
        WORK(k, invd + 1) = czero;
      } else {
        // 2 x 2 diagonal NNB
        t = std::abs(WORK(k + 1, 1));
        ak = std::real(A(k, k)) / t;
        akp1 = std::real(A(k + 1, k + 1)) / t;
        akkp1 = WORK(k + 1, 1) / t;
        d = t * (ak * akp1 - cone);
        WORK(k, invd) = akp1 / d;
        WORK(k + 1, invd + 1) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k + 1, invd) = Conj(WORK(k, invd + 1));
        k = k + 1;
      }
      k = k + 1;
    }
    // inv(U**H) = (inv(U))**H
    // inv(U**H) * inv(D) * inv(U)
    cut = n;
    while (cut > 0) {
      nnb = nb;
      if (cut <= nnb) {
        nnb = cut;
      } else {
        icount = 0;
        // count negative elements,
        for (i = cut + 1 - nnb; i <= cut; ++i) {
          if (IPIV(i) < 0) icount = icount + 1;
        }
        // need a even number for a clear cut
        if (icount % 2 == 1) nnb = nnb + 1;
      }
      cut = cut - nnb;
      // U01 Block
      for (i = 1; i <= cut; ++i) {
        for (j = 1; j <= nnb; ++j) {
          WORK(i, j) = A(i, cut + j);
        }
      }
      // U11 Block
      for (i = 1; i <= nnb; ++i) {
        WORK(u11 + i, i) = cone;
        for (j = 1; j <= i - 1; ++j) {
          WORK(u11 + i, j) = czero;
        }
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = A(cut + i, cut + j);
        }
      }
      // invD * U01
      i = 1;
      while (i <= cut) {
        if (IPIV(i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(i, j) = WORK(i, invd) * WORK(i, j);
          }
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i + 1, j);
            WORK(i, j) =
                WORK(i, invd) * u01_i_j + WORK(i, invd + 1) * u01_ip1_j;
            WORK(i + 1, j) =
                WORK(i + 1, invd) * u01_i_j + WORK(i + 1, invd + 1) * u01_ip1_j;
          }
          i = i + 1;
        }
        i = i + 1;
      }
      // invD1 * U11
      i = 1;
      while (i <= nnb) {
        if (IPIV(cut + i) > 0) {
          for (j = i; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
        } else {
          for (j = i; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i + 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * WORK(u11 + i + 1, j);
            WORK(u11 + i + 1, j) = WORK(cut + i + 1, invd) * u11_i_j +
                                   WORK(cut + i + 1, invd + 1) * u11_ip1_j;
          }
          i = i + 1;
        }
        i = i + 1;
      }
      // U11**H * invD1 * U11 -> U11
      Trmm('L', 'U', 'C', 'U', nnb, nnb, cone, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      // U01**H * invD * U01 -> A( CUT+I, CUT+J )
      Gemm('C', 'N', nnb, nnb, cut, cone, A.ptr(1, cut + 1), lda, work,
           n + nb + 1, czero, WORK.ptr(u11 + 1, 1), n + nb + 1);
      // U11 =  U11**H * invD1 * U11 + U01**H * invD * U01
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
        }
      }
      // U01 =  U00**H * invD0 * U01
      Trmm('L', uplo, 'C', 'U', cut, nnb, cone, a, lda, work, n + nb + 1);
      // Update U01
      for (i = 1; i <= cut; ++i) {
        for (j = 1; j <= nnb; ++j) {
          A(i, cut + j) = WORK(i, j);
        }
      }
      // Next Block
    }
    // Apply PERMUTATIONS P and P**T:
    // P * inv(U**H) * inv(D) * inv(U) * P**T.
    // Interchange rows and columns I and IPIV(I) in reverse order
    // from the formation order of IPIV vector for Upper case.
    // ( We can use a loop over IPIV with increment 1,
    // since the ABS value of IPIV(I) represents the row (column)
    // index of the interchange with row (column) i in both 1x1
    // and 2x2 pivot cases, i.e. we don't need separate code branches
    // for 1x1 and 2x2 pivot cases )
    for (i = 1; i <= n; ++i) {
      ip = std::abs(IPIV(i));
      if (ip != i) {
        if (i < ip) Heswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Heswapr(uplo, n, a, lda, ip, i);
      }
    }
  } else {
    // Begin Lower
    // inv A = P * inv(L**H) * inv(D) * inv(L) * P**T.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D) * inv(L)
    k = n;
    while (k >= 1) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = one / std::real(A(k, k));
        WORK(k, invd + 1) = czero;
      } else {
        // 2 x 2 diagonal NNB
        t = std::abs(WORK(k - 1, 1));
        ak = std::real(A(k - 1, k - 1)) / t;
        akp1 = std::real(A(k, k)) / t;
        akkp1 = WORK(k - 1, 1) / t;
        d = t * (ak * akp1 - cone);
        WORK(k - 1, invd) = akp1 / d;
        WORK(k, invd) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k - 1, invd + 1) = Conj(WORK(k, invd + 1));
        k = k - 1;
      }
      k = k - 1;
    }
    // inv(L**H) = (inv(L))**H
    // inv(L**H) * inv(D) * inv(L)
    cut = 0;
    while (cut < n) {
      nnb = nb;
      if ((cut + nnb) > n) {
        nnb = n - cut;
      } else {
        icount = 0;
        // count negative elements,
        for (i = cut + 1; i <= cut + nnb; ++i) {
          if (IPIV(i) < 0) icount = icount + 1;
        }
        // need a even number for a clear cut
        if (icount % 2 == 1) nnb = nnb + 1;
      }
      // L21 Block
      for (i = 1; i <= n - cut - nnb; ++i) {
        for (j = 1; j <= nnb; ++j) {
          WORK(i, j) = A(cut + nnb + i, cut + j);
        }
      }
      // L11 Block
      for (i = 1; i <= nnb; ++i) {
        WORK(u11 + i, i) = cone;
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = czero;
        }
        for (j = 1; j <= i - 1; ++j) {
          WORK(u11 + i, j) = A(cut + i, cut + j);
        }
      }
      // invD*L21
      i = n - cut - nnb;
      while (i >= 1) {
        if (IPIV(cut + nnb + i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(i, j) = WORK(cut + nnb + i, invd) * WORK(i, j);
          }
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i - 1, j);
            WORK(i, j) = WORK(cut + nnb + i, invd) * u01_i_j +
                         WORK(cut + nnb + i, invd + 1) * u01_ip1_j;
            WORK(i - 1, j) = WORK(cut + nnb + i - 1, invd + 1) * u01_i_j +
                             WORK(cut + nnb + i - 1, invd) * u01_ip1_j;
          }
          i = i - 1;
        }
        i = i - 1;
      }
      // invD1*L11
      i = nnb;
      while (i >= 1) {
        if (IPIV(cut + i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
        } else {
          for (j = 1; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i - 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * u11_ip1_j;
            WORK(u11 + i - 1, j) = WORK(cut + i - 1, invd + 1) * u11_i_j +
                                   WORK(cut + i - 1, invd) * u11_ip1_j;
          }
          i = i - 1;
        }
        i = i - 1;
      }
      // L11**H * invD1 * L11 -> L11
      Trmm('L', uplo, 'C', 'U', nnb, nnb, cone, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = 1; j <= i; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      if ((cut + nnb) < n) {
        // L21**H * invD2*L21 -> A( CUT+I, CUT+J )
        Gemm('C', 'N', nnb, nnb, n - nnb - cut, cone,
             A.ptr(cut + nnb + 1, cut + 1), lda, work, n + nb + 1, czero,
             WORK.ptr(u11 + 1, 1), n + nb + 1);
        // L11 =  L11**H * invD1 * L11 + U01**H * invD * U01
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
          }
        }
        // L01 =  L22**H * invD2 * L21
        Trmm('L', uplo, 'C', 'U', n - nnb - cut, nnb, cone,
             A.ptr(cut + nnb + 1, cut + nnb + 1), lda, work, n + nb + 1);
        // Update L21
        for (i = 1; i <= n - cut - nnb; ++i) {
          for (j = 1; j <= nnb; ++j) {
            A(cut + nnb + i, cut + j) = WORK(i, j);
          }
        }
      } else {
        // L11 =  L11**H * invD1 * L11
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = WORK(u11 + i, j);
          }
        }
      }
      // Next Block
      cut = cut + nnb;
    }
    // Apply PERMUTATIONS P and P**T:
    // P * inv(L**H) * inv(D) * inv(L) * P**T.
    // Interchange rows and columns I and IPIV(I) in reverse order
    // from the formation order of IPIV vector for Lower case.
    // ( We can use a loop over IPIV with increment -1,
    // since the ABS value of IPIV(I) represents the row (column)
    // index of the interchange with row (column) i in both 1x1
    // and 2x2 pivot cases, i.e. we don't need separate code branches
    // for 1x1 and 2x2 pivot cases )
    for (i = n; i >= 1; --i) {
      ip = std::abs(IPIV(i));
      if (ip != i) {
        if (i < ip) Heswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Heswapr(uplo, n, a, lda, ip, i);
      }
    }
  }
  return info;
}

template <typename T>
blasint Hetri3(char uplo, blasint n, T* a, blasint lda, const T* e,
               const blasint* ipiv, T* work, blasint lwork) {
  Wsize lwkopt = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint nb;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  // Determine the block size
  nb = Max(1, Ilaenv<T>(1, "HETRI_3", opts, n, -1, -1, -1));
  lwkopt = (static_cast<Wsize>(n) + nb + 1) * (nb + 3);
  // CHETRI_3 (but not ZHETRI_3) needs one element for N = 0.
  if constexpr (std::is_same_v<T, c32>) {
    if (n == 0) lwkopt = 1;
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < lwkopt && !lquery) {
    info = -8;
  }
  if (info != 0) {
    Xerbla<T>("HETRI_3", -info);
    return info;
  } else if (lquery) {
    WORK(1) = WorkSize<T>(lwkopt);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  info = Hetri3x(uplo, n, a, lda, e, ipiv, work, nb);
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

template <typename T>
blasint Hecon3(char uplo, blasint n, const T* a, blasint lda, const T* e,
               const blasint* ipiv, RealT<T> anorm, RealT<T>* rcond_out,
               T* work, blasint* iwork) {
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
  const Matrix<const T> A(a, lda);
  const Vector<const T> E(e);
  const Vector<const blasint> IPIV(ipiv);
  blasint isave[3];
  const Vector<T> WORK(work);
  blasint i, kase;
  bool upper;
  R ainvnm;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (anorm < zero) {
    info = -7;
  }
  if (info != 0) {
    Xerbla<T>("HECON_3", -info);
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
    for (i = n; i >= 1; --i) {
      if (IPIV(i) > 0 && A(i, i) == zero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (i = 1; i <= n; ++i) {
      if (IPIV(i) > 0 && A(i, i) == zero) return info;
    }
  }
  // Estimate the 1-norm of the inverse.
  kase = 0;
L30:
  lacn2(WORK.ptr(n + 1), work, &ainvnm, &kase, isave);
  if (kase != 0) {
    // Multiply by inv(L*D*L**H) or inv(U*D*U**H).
    info = Hetrs3(uplo, n, 1, a, lda, e, ipiv, work, n);
    goto L30;
  }
  // Compute the estimate of the reciprocal condition number.
  if (ainvnm != zero) *rcond_out = (one / ainvnm) / anorm;
  return info;
}

template <typename T>
blasint HesvRk(char uplo, blasint n, blasint nrhs, T* a, blasint lda, T* e,
               blasint* ipiv, T* b, blasint ldb, T* work, blasint lwork) {
  Wsize lwkopt = 0;
  const Matrix<T> A(a, lda);
  const Matrix<T> B(b, ldb);
  const Vector<T> E(e);
  const Vector<blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  bool lquery;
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
    info = -9;
  } else if (lwork < 1 && !lquery) {
    info = -11;
  }
  if (info == 0) {
    if (n == 0) {
      lwkopt = 1;
    } else {
      info = HetrfRk(uplo, n, a, lda, e, ipiv, work, -1);
      lwkopt = static_cast<Wsize>(std::real(WORK(1)));
    }
    WORK(1) = WorkSize<T>(lwkopt);
  }
  if (info != 0) {
    Xerbla<T>("HESV_RK", -info);
    return info;
  } else if (lquery) {
    return info;
  }
  // Compute the factorization A = P*U*D*(U**H)*(P**T) or
  // A = P*U*D*(U**H)*(P**T).
  info = HetrfRk(uplo, n, a, lda, e, ipiv, work, lwork);
  if (info == 0) {
    // Solve the system A*X = B with BLAS3 solver, overwriting B with X.
    info = Hetrs3(uplo, n, nrhs, a, lda, e, ipiv, b, ldb);
  }
  WORK(1) = WorkSize<T>(lwkopt);
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                          \
  template blasint Syconvf<T>(char, char, blasint, T*, blasint, T*, blasint*); \
  template blasint SyconvfRook<T>(char, char, blasint, T*, blasint, T*,        \
                                  const blasint*);                             \
  template blasint Sytrs3<T>(char, blasint, blasint, const T*, blasint,        \
                             const T*, const blasint*, T*, blasint);           \
  template blasint Sytri3x<T>(char, blasint, T*, blasint, const T*,            \
                              const blasint*, T*, blasint);                    \
  template blasint Sytri3<T>(char, blasint, T*, blasint, const T*,             \
                             const blasint*, T*, blasint);                     \
  template blasint Sycon3<T>(char, blasint, const T*, blasint, const T*,       \
                             const blasint*, RealT<T>, RealT<T>*, T*,          \
                             blasint*);                                        \
  template blasint SysvRk<T>(char, blasint, blasint, T*, blasint, T*,          \
                             blasint*, T*, blasint, T*, blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                            \
  template blasint Hetrs3<T>(char, blasint, blasint, const T*, blasint,  \
                             const T*, const blasint*, T*, blasint);     \
  template blasint Hetri3x<T>(char, blasint, T*, blasint, const T*,      \
                              const blasint*, T*, blasint);              \
  template blasint Hetri3<T>(char, blasint, T*, blasint, const T*,       \
                             const blasint*, T*, blasint);               \
  template blasint Hecon3<T>(char, blasint, const T*, blasint, const T*, \
                             const blasint*, RealT<T>, RealT<T>*, T*,    \
                             blasint*);                                  \
  template blasint HesvRk<T>(char, blasint, blasint, T*, blasint, T*,    \
                             blasint*, T*, blasint, T*, blasint);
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

HWYBLAS_API void ssyconvf_(const char* uplo, const char* way,
                           const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                           hwyblas_int* info, size_t /*uplo_len*/,
                           size_t /*way_len*/) {
  *info = lapack::Syconvf<float>(*uplo, *way, *n, a, *lda, e, ipiv);
}

HWYBLAS_API void dsyconvf_(const char* uplo, const char* way,
                           const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, double* e, hwyblas_int* ipiv,
                           hwyblas_int* info, size_t /*uplo_len*/,
                           size_t /*way_len*/) {
  *info = lapack::Syconvf<double>(*uplo, *way, *n, a, *lda, e, ipiv);
}

HWYBLAS_API void csyconvf_(const char* uplo, const char* way,
                           const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                           hwyblas_int* info, size_t /*uplo_len*/,
                           size_t /*way_len*/) {
  *info =
      lapack::Syconvf<c32>(*uplo, *way, *n, As<c32>(a), *lda, As<c32>(e), ipiv);
}

HWYBLAS_API void zsyconvf_(const char* uplo, const char* way,
                           const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, double* e, hwyblas_int* ipiv,
                           hwyblas_int* info, size_t /*uplo_len*/,
                           size_t /*way_len*/) {
  *info =
      lapack::Syconvf<c64>(*uplo, *way, *n, As<c64>(a), *lda, As<c64>(e), ipiv);
}

HWYBLAS_API void ssyconvf_rook_(const char* uplo, const char* way,
                                const hwyblas_int* n, float* a,
                                const hwyblas_int* lda, float* e,
                                const hwyblas_int* ipiv, hwyblas_int* info,
                                size_t /*uplo_len*/, size_t /*way_len*/) {
  *info = lapack::SyconvfRook<float>(*uplo, *way, *n, a, *lda, e, ipiv);
}

HWYBLAS_API void dsyconvf_rook_(const char* uplo, const char* way,
                                const hwyblas_int* n, double* a,
                                const hwyblas_int* lda, double* e,
                                const hwyblas_int* ipiv, hwyblas_int* info,
                                size_t /*uplo_len*/, size_t /*way_len*/) {
  *info = lapack::SyconvfRook<double>(*uplo, *way, *n, a, *lda, e, ipiv);
}

HWYBLAS_API void csyconvf_rook_(const char* uplo, const char* way,
                                const hwyblas_int* n, float* a,
                                const hwyblas_int* lda, float* e,
                                const hwyblas_int* ipiv, hwyblas_int* info,
                                size_t /*uplo_len*/, size_t /*way_len*/) {
  *info = lapack::SyconvfRook<c32>(*uplo, *way, *n, As<c32>(a), *lda,
                                   As<c32>(e), ipiv);
}

HWYBLAS_API void zsyconvf_rook_(const char* uplo, const char* way,
                                const hwyblas_int* n, double* a,
                                const hwyblas_int* lda, double* e,
                                const hwyblas_int* ipiv, hwyblas_int* info,
                                size_t /*uplo_len*/, size_t /*way_len*/) {
  *info = lapack::SyconvfRook<c64>(*uplo, *way, *n, As<c64>(a), *lda,
                                   As<c64>(e), ipiv);
}

HWYBLAS_API void ssytrs_3_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, const float* a,
                           const hwyblas_int* lda, const float* e,
                           const hwyblas_int* ipiv, float* b,
                           const hwyblas_int* ldb, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytrs3<float>(*uplo, *n, *nrhs, a, *lda, e, ipiv, b, *ldb);
}

HWYBLAS_API void dsytrs_3_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, const double* a,
                           const hwyblas_int* lda, const double* e,
                           const hwyblas_int* ipiv, double* b,
                           const hwyblas_int* ldb, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytrs3<double>(*uplo, *n, *nrhs, a, *lda, e, ipiv, b, *ldb);
}

HWYBLAS_API void csytrs_3_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, const float* a,
                           const hwyblas_int* lda, const float* e,
                           const hwyblas_int* ipiv, float* b,
                           const hwyblas_int* ldb, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytrs3<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(a)),
                              *lda, As<c32>(const_cast<float*>(e)), ipiv,
                              As<c32>(b), *ldb);
}

HWYBLAS_API void zsytrs_3_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, const double* a,
                           const hwyblas_int* lda, const double* e,
                           const hwyblas_int* ipiv, double* b,
                           const hwyblas_int* ldb, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytrs3<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(a)),
                              *lda, As<c64>(const_cast<double*>(e)), ipiv,
                              As<c64>(b), *ldb);
}

HWYBLAS_API void ssytri_3x_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, const float* e,
                            const hwyblas_int* ipiv, float* work,
                            const hwyblas_int* nb, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Sytri3x<float>(*uplo, *n, a, *lda, e, ipiv, work, *nb);
}

HWYBLAS_API void dsytri_3x_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, const double* e,
                            const hwyblas_int* ipiv, double* work,
                            const hwyblas_int* nb, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Sytri3x<double>(*uplo, *n, a, *lda, e, ipiv, work, *nb);
}

HWYBLAS_API void csytri_3x_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, const float* e,
                            const hwyblas_int* ipiv, float* work,
                            const hwyblas_int* nb, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Sytri3x<c32>(*uplo, *n, As<c32>(a), *lda,
                               As<c32>(const_cast<float*>(e)), ipiv,
                               As<c32>(work), *nb);
}

HWYBLAS_API void zsytri_3x_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, const double* e,
                            const hwyblas_int* ipiv, double* work,
                            const hwyblas_int* nb, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Sytri3x<c64>(*uplo, *n, As<c64>(a), *lda,
                               As<c64>(const_cast<double*>(e)), ipiv,
                               As<c64>(work), *nb);
}

HWYBLAS_API void ssytri_3_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const float* e,
                           const hwyblas_int* ipiv, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytri3<float>(*uplo, *n, a, *lda, e, ipiv, work, *lwork);
}

HWYBLAS_API void dsytri_3_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const double* e,
                           const hwyblas_int* ipiv, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytri3<double>(*uplo, *n, a, *lda, e, ipiv, work, *lwork);
}

HWYBLAS_API void csytri_3_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const float* e,
                           const hwyblas_int* ipiv, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytri3<c32>(*uplo, *n, As<c32>(a), *lda,
                              As<c32>(const_cast<float*>(e)), ipiv,
                              As<c32>(work), *lwork);
}

HWYBLAS_API void zsytri_3_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const double* e,
                           const hwyblas_int* ipiv, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sytri3<c64>(*uplo, *n, As<c64>(a), *lda,
                              As<c64>(const_cast<double*>(e)), ipiv,
                              As<c64>(work), *lwork);
}

HWYBLAS_API void ssycon_3_(const char* uplo, const hwyblas_int* n,
                           const float* a, const hwyblas_int* lda,
                           const float* e, const hwyblas_int* ipiv,
                           const float* anorm, float* rcond, float* work,
                           hwyblas_int* iwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sycon3<float>(*uplo, *n, a, *lda, e, ipiv, *anorm, rcond,
                                work, iwork);
}

HWYBLAS_API void dsycon_3_(const char* uplo, const hwyblas_int* n,
                           const double* a, const hwyblas_int* lda,
                           const double* e, const hwyblas_int* ipiv,
                           const double* anorm, double* rcond, double* work,
                           hwyblas_int* iwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Sycon3<double>(*uplo, *n, a, *lda, e, ipiv, *anorm, rcond,
                                 work, iwork);
}

HWYBLAS_API void csycon_3_(const char* uplo, const hwyblas_int* n,
                           const float* a, const hwyblas_int* lda,
                           const float* e, const hwyblas_int* ipiv,
                           const float* anorm, float* rcond, float* work,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sycon3<c32>(*uplo, *n, As<c32>(const_cast<float*>(a)), *lda,
                              As<c32>(const_cast<float*>(e)), ipiv, *anorm,
                              rcond, As<c32>(work), nullptr);
}

HWYBLAS_API void zsycon_3_(const char* uplo, const hwyblas_int* n,
                           const double* a, const hwyblas_int* lda,
                           const double* e, const hwyblas_int* ipiv,
                           const double* anorm, double* rcond, double* work,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sycon3<c64>(*uplo, *n, As<c64>(const_cast<double*>(a)), *lda,
                              As<c64>(const_cast<double*>(e)), ipiv, *anorm,
                              rcond, As<c64>(work), nullptr);
}

HWYBLAS_API void ssysv_rk_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, float* a,
                           const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                           float* b, const hwyblas_int* ldb, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvRk<float>(*uplo, *n, *nrhs, a, *lda, e, ipiv, b, *ldb,
                                work, *lwork);
}

HWYBLAS_API void dsysv_rk_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, double* a,
                           const hwyblas_int* lda, double* e, hwyblas_int* ipiv,
                           double* b, const hwyblas_int* ldb, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvRk<double>(*uplo, *n, *nrhs, a, *lda, e, ipiv, b, *ldb,
                                 work, *lwork);
}

HWYBLAS_API void csysv_rk_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, float* a,
                           const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                           float* b, const hwyblas_int* ldb, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvRk<c32>(*uplo, *n, *nrhs, As<c32>(a), *lda, As<c32>(e),
                              ipiv, As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zsysv_rk_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, double* a,
                           const hwyblas_int* lda, double* e, hwyblas_int* ipiv,
                           double* b, const hwyblas_int* ldb, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::SysvRk<c64>(*uplo, *n, *nrhs, As<c64>(a), *lda, As<c64>(e),
                              ipiv, As<c64>(b), *ldb, As<c64>(work), *lwork);
}

HWYBLAS_API void chetrs_3_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, const float* a,
                           const hwyblas_int* lda, const float* e,
                           const hwyblas_int* ipiv, float* b,
                           const hwyblas_int* ldb, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Hetrs3<c32>(*uplo, *n, *nrhs, As<c32>(const_cast<float*>(a)),
                              *lda, As<c32>(const_cast<float*>(e)), ipiv,
                              As<c32>(b), *ldb);
}

HWYBLAS_API void zhetrs_3_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, const double* a,
                           const hwyblas_int* lda, const double* e,
                           const hwyblas_int* ipiv, double* b,
                           const hwyblas_int* ldb, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Hetrs3<c64>(*uplo, *n, *nrhs, As<c64>(const_cast<double*>(a)),
                              *lda, As<c64>(const_cast<double*>(e)), ipiv,
                              As<c64>(b), *ldb);
}

HWYBLAS_API void chetri_3x_(const char* uplo, const hwyblas_int* n, float* a,
                            const hwyblas_int* lda, const float* e,
                            const hwyblas_int* ipiv, float* work,
                            const hwyblas_int* nb, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Hetri3x<c32>(*uplo, *n, As<c32>(a), *lda,
                               As<c32>(const_cast<float*>(e)), ipiv,
                               As<c32>(work), *nb);
}

HWYBLAS_API void zhetri_3x_(const char* uplo, const hwyblas_int* n, double* a,
                            const hwyblas_int* lda, const double* e,
                            const hwyblas_int* ipiv, double* work,
                            const hwyblas_int* nb, hwyblas_int* info,
                            size_t /*uplo_len*/) {
  *info = lapack::Hetri3x<c64>(*uplo, *n, As<c64>(a), *lda,
                               As<c64>(const_cast<double*>(e)), ipiv,
                               As<c64>(work), *nb);
}

HWYBLAS_API void chetri_3_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const float* e,
                           const hwyblas_int* ipiv, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Hetri3<c32>(*uplo, *n, As<c32>(a), *lda,
                              As<c32>(const_cast<float*>(e)), ipiv,
                              As<c32>(work), *lwork);
}

HWYBLAS_API void zhetri_3_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const double* e,
                           const hwyblas_int* ipiv, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::Hetri3<c64>(*uplo, *n, As<c64>(a), *lda,
                              As<c64>(const_cast<double*>(e)), ipiv,
                              As<c64>(work), *lwork);
}

HWYBLAS_API void checon_3_(const char* uplo, const hwyblas_int* n,
                           const float* a, const hwyblas_int* lda,
                           const float* e, const hwyblas_int* ipiv,
                           const float* anorm, float* rcond, float* work,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hecon3<c32>(*uplo, *n, As<c32>(const_cast<float*>(a)), *lda,
                              As<c32>(const_cast<float*>(e)), ipiv, *anorm,
                              rcond, As<c32>(work), nullptr);
}

HWYBLAS_API void zhecon_3_(const char* uplo, const hwyblas_int* n,
                           const double* a, const hwyblas_int* lda,
                           const double* e, const hwyblas_int* ipiv,
                           const double* anorm, double* rcond, double* work,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hecon3<c64>(*uplo, *n, As<c64>(const_cast<double*>(a)), *lda,
                              As<c64>(const_cast<double*>(e)), ipiv, *anorm,
                              rcond, As<c64>(work), nullptr);
}

HWYBLAS_API void chesv_rk_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, float* a,
                           const hwyblas_int* lda, float* e, hwyblas_int* ipiv,
                           float* b, const hwyblas_int* ldb, float* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::HesvRk<c32>(*uplo, *n, *nrhs, As<c32>(a), *lda, As<c32>(e),
                              ipiv, As<c32>(b), *ldb, As<c32>(work), *lwork);
}

HWYBLAS_API void zhesv_rk_(const char* uplo, const hwyblas_int* n,
                           const hwyblas_int* nrhs, double* a,
                           const hwyblas_int* lda, double* e, hwyblas_int* ipiv,
                           double* b, const hwyblas_int* ldb, double* work,
                           const hwyblas_int* lwork, hwyblas_int* info,
                           size_t /*uplo_len*/) {
  *info = lapack::HesvRk<c64>(*uplo, *n, *nrhs, As<c64>(a), *lda, As<c64>(e),
                              ipiv, As<c64>(b), *ldb, As<c64>(work), *lwork);
}

}  // extern "C"
