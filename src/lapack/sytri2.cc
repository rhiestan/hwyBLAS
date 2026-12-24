// The blocked inversion of symmetric and Hermitian indefinite matrices
// (xSYTRI2, xSYTRI2X, xSYSWAPR and the xHE routines).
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
void Syswapr(char uplo, blasint n, T* a, blasint lda, blasint i1, blasint i2) {
  const Matrix<T> A(a, lda);
  bool upper;
  T tmp;
  upper = Lsame(uplo, 'U');
  if (upper) {
    // UPPER
    // first swap
    // - swap column I1 and I2 from I1 to I1-1
    Swap(i1 - 1, A.ptr(1, i1), 1, A.ptr(1, i2), 1);
    // second swap :
    // - swap A(I1,I1) and A(I2,I2)
    // - swap row I1 from I1+1 to I2-1 with col I2 from I1+1 to I2-1
    tmp = A(i1, i1);
    A(i1, i1) = A(i2, i2);
    A(i2, i2) = tmp;
    Swap(i2 - i1 - 1, A.ptr(i1, i1 + 1), lda, A.ptr(i1 + 1, i2), 1);
    // third swap
    // - swap row I1 and I2 from I2+1 to N
    if (i2 < n) Swap(n - i2, A.ptr(i1, i2 + 1), lda, A.ptr(i2, i2 + 1), lda);
  } else {
    // LOWER
    // first swap
    // - swap row I1 and I2 from I1 to I1-1
    Swap(i1 - 1, A.ptr(i1, 1), lda, A.ptr(i2, 1), lda);
    // second swap :
    // - swap A(I1,I1) and A(I2,I2)
    // - swap col I1 from I1+1 to I2-1 with row I2 from I1+1 to I2-1
    tmp = A(i1, i1);
    A(i1, i1) = A(i2, i2);
    A(i2, i2) = tmp;
    Swap(i2 - i1 - 1, A.ptr(i1 + 1, i1), 1, A.ptr(i2, i1 + 1), lda);
    // third swap
    // - swap col I1 and I2 from I2+1 to N
    if (i2 < n) Swap(n - i2, A.ptr(i2 + 1, i1), 1, A.ptr(i2 + 1, i2), 1);
  }
}

template <typename T>
blasint Sytri2x(char uplo, blasint n, T* a, blasint lda, const blasint* ipiv,
                T* work, blasint nb) {
  const T one = T(1);
  const T zero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  const Matrix<T> WORK(work, n + nb + 1);
  blasint count, cut, i, invd, ip, j, k, nnb, u11;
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
    Xerbla<T>("SYTRI2X", -info);
    return info;
  }
  if (n == 0) return info;
  // Convert A
  // Workspace got Non-diag elements of D
  Syconv(uplo, 'C', n, a, lda, ipiv, work);
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && A(info, info) == zero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && A(info, info) == zero) return info;
    }
  }
  info = 0;
  // Splitting Workspace
  // U01 is a block (N,NB+1)
  // The first element of U01 is in WORK(1,1)
  // U11 is a block (NB+1,NB+1)
  // The first element of U11 is in WORK(N+1,1)
  u11 = n;
  // INVD is a block (N,2)
  // The first element of INVD is in WORK(1,INVD)
  invd = nb + 2;
  if (upper) {
    // invA = P * inv(U**T)*inv(D)*inv(U)*P**T.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D)*inv(U)
    k = 1;
    while (k <= n) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = one / A(k, k);
        WORK(k, invd + 1) = 0;
        k = k + 1;
      } else {
        // 2 x 2 diagonal NNB
        t = WORK(k + 1, 1);
        ak = A(k, k) / t;
        akp1 = A(k + 1, k + 1) / t;
        akkp1 = WORK(k + 1, 1) / t;
        d = t * (ak * akp1 - one);
        WORK(k, invd) = akp1 / d;
        WORK(k + 1, invd + 1) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k + 1, invd) = -akkp1 / d;
        k = k + 2;
      }
    }
    // inv(U**T) = (inv(U))**T
    // inv(U**T)*inv(D)*inv(U)
    cut = n;
    while (cut > 0) {
      nnb = nb;
      if (cut <= nnb) {
        nnb = cut;
      } else {
        count = 0;
        // count negative elements,
        for (i = cut + 1 - nnb; i <= cut; ++i) {
          if (IPIV(i) < 0) count = count + 1;
        }
        // need a even number for a clear cut
        if (count % 2 == 1) nnb = nnb + 1;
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
        WORK(u11 + i, i) = one;
        for (j = 1; j <= i - 1; ++j) {
          WORK(u11 + i, j) = zero;
        }
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = A(cut + i, cut + j);
        }
      }
      // invD*U01
      i = 1;
      while (i <= cut) {
        if (IPIV(i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(i, j) = WORK(i, invd) * WORK(i, j);
          }
          i = i + 1;
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i + 1, j);
            WORK(i, j) =
                WORK(i, invd) * u01_i_j + WORK(i, invd + 1) * u01_ip1_j;
            WORK(i + 1, j) =
                WORK(i + 1, invd) * u01_i_j + WORK(i + 1, invd + 1) * u01_ip1_j;
          }
          i = i + 2;
        }
      }
      // invD1*U11
      i = 1;
      while (i <= nnb) {
        if (IPIV(cut + i) > 0) {
          for (j = i; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
          i = i + 1;
        } else {
          for (j = i; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i + 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * WORK(u11 + i + 1, j);
            WORK(u11 + i + 1, j) = WORK(cut + i + 1, invd) * u11_i_j +
                                   WORK(cut + i + 1, invd + 1) * u11_ip1_j;
          }
          i = i + 2;
        }
      }
      // U11**T*invD1*U11->U11
      Trmm('L', 'U', 'T', 'U', nnb, nnb, one, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      // U01**T*invD*U01->A(CUT+I,CUT+J)
      Gemm('T', 'N', nnb, nnb, cut, one, A.ptr(1, cut + 1), lda, work,
           n + nb + 1, zero, WORK.ptr(u11 + 1, 1), n + nb + 1);
      // U11 =  U11**T*invD1*U11 + U01**T*invD*U01
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
        }
      }
      // U01 =  U00**T*invD0*U01
      Trmm('L', uplo, 'T', 'U', cut, nnb, one, a, lda, work, n + nb + 1);
      // Update U01
      for (i = 1; i <= cut; ++i) {
        for (j = 1; j <= nnb; ++j) {
          A(i, cut + j) = WORK(i, j);
        }
      }
      // Next Block
    }
    // Apply PERMUTATIONS P and P**T: P * inv(U**T)*inv(D)*inv(U) *P**T
    i = 1;
    while (i <= n) {
      if (IPIV(i) > 0) {
        ip = IPIV(i);
        if (i < ip) Syswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Syswapr(uplo, n, a, lda, ip, i);
      } else {
        ip = -IPIV(i);
        i = i + 1;
        if ((i - 1) < ip) Syswapr(uplo, n, a, lda, i - 1, ip);
        if ((i - 1) > ip) Syswapr(uplo, n, a, lda, ip, i - 1);
      }
      i = i + 1;
    }
  } else {
    // LOWER...
    // invA = P * inv(U**T)*inv(D)*inv(U)*P**T.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D)*inv(U)
    k = n;
    while (k >= 1) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = one / A(k, k);
        WORK(k, invd + 1) = 0;
        k = k - 1;
      } else {
        // 2 x 2 diagonal NNB
        t = WORK(k - 1, 1);
        ak = A(k - 1, k - 1) / t;
        akp1 = A(k, k) / t;
        akkp1 = WORK(k - 1, 1) / t;
        d = t * (ak * akp1 - one);
        WORK(k - 1, invd) = akp1 / d;
        WORK(k, invd) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k - 1, invd + 1) = -akkp1 / d;
        k = k - 2;
      }
    }
    // inv(U**T) = (inv(U))**T
    // inv(U**T)*inv(D)*inv(U)
    cut = 0;
    while (cut < n) {
      nnb = nb;
      if (cut + nnb > n || (IsComplex<T>::value && cut + nnb == n)) {
        nnb = n - cut;
      } else {
        count = 0;
        // count negative elements,
        for (i = cut + 1; i <= cut + nnb; ++i) {
          if (IPIV(i) < 0) count = count + 1;
        }
        // need a even number for a clear cut
        if (count % 2 == 1) nnb = nnb + 1;
      }
      // L21 Block
      for (i = 1; i <= n - cut - nnb; ++i) {
        for (j = 1; j <= nnb; ++j) {
          WORK(i, j) = A(cut + nnb + i, cut + j);
        }
      }
      // L11 Block
      for (i = 1; i <= nnb; ++i) {
        WORK(u11 + i, i) = one;
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = zero;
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
          i = i - 1;
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i - 1, j);
            WORK(i, j) = WORK(cut + nnb + i, invd) * u01_i_j +
                         WORK(cut + nnb + i, invd + 1) * u01_ip1_j;
            WORK(i - 1, j) = WORK(cut + nnb + i - 1, invd + 1) * u01_i_j +
                             WORK(cut + nnb + i - 1, invd) * u01_ip1_j;
          }
          i = i - 2;
        }
      }
      // invD1*L11
      i = nnb;
      while (i >= 1) {
        if (IPIV(cut + i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
          i = i - 1;
        } else {
          for (j = 1; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i - 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * u11_ip1_j;
            WORK(u11 + i - 1, j) = WORK(cut + i - 1, invd + 1) * u11_i_j +
                                   WORK(cut + i - 1, invd) * u11_ip1_j;
          }
          i = i - 2;
        }
      }
      // L11**T*invD1*L11->L11
      Trmm('L', uplo, 'T', 'U', nnb, nnb, one, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = 1; j <= i; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      if ((cut + nnb) < n) {
        // L21**T*invD2*L21->A(CUT+I,CUT+J)
        Gemm('T', 'N', nnb, nnb, n - nnb - cut, one,
             A.ptr(cut + nnb + 1, cut + 1), lda, work, n + nb + 1, zero,
             WORK.ptr(u11 + 1, 1), n + nb + 1);
        // L11 =  L11**T*invD1*L11 + U01**T*invD*U01
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
          }
        }
        // U01 =  L22**T*invD2*L21
        Trmm('L', uplo, 'T', 'U', n - nnb - cut, nnb, one,
             A.ptr(cut + nnb + 1, cut + nnb + 1), lda, work, n + nb + 1);
        // Update L21
        for (i = 1; i <= n - cut - nnb; ++i) {
          for (j = 1; j <= nnb; ++j) {
            A(cut + nnb + i, cut + j) = WORK(i, j);
          }
        }
      } else {
        // L11 =  L11**T*invD1*L11
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = WORK(u11 + i, j);
          }
        }
      }
      // Next Block
      cut = cut + nnb;
    }
    // Apply PERMUTATIONS P and P**T: P * inv(U**T)*inv(D)*inv(U) *P**T
    i = n;
    while (i >= 1) {
      if (IPIV(i) > 0) {
        ip = IPIV(i);
        if (i < ip) Syswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Syswapr(uplo, n, a, lda, ip, i);
      } else {
        ip = -IPIV(i);
        if (i < ip) Syswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Syswapr(uplo, n, a, lda, ip, i);
        i = i - 1;
      }
      i = i - 1;
    }
  }
  return info;
}

template <typename T>
blasint Sytri2(char uplo, blasint n, T* a, blasint lda, const blasint* ipiv,
               T* work, blasint lwork) {
  Wsize minsize = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint nbmax;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  // Get blocksize
  // SSYTRI2 asks for the block size of SSYTRF, the others for their own
  // (as the reference).
  nbmax = Ilaenv<T>(1, std::is_same_v<T, float> ? "SYTRF" : "SYTRI2", opts, n,
                    -1, -1, -1);
  if (!IsComplex<T>::value && n == 0) {
    minsize = 1;
  } else if (nbmax >= n) {
    minsize = n;
  } else {
    minsize = (static_cast<Wsize>(n) + nbmax + 1) * (nbmax + 3);
  }
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < minsize && !lquery) {
    info = -7;
  }
  // Quick return if possible
  if (info != 0) {
    Xerbla<T>("SYTRI2", -info);
    return info;
  } else if (lquery) {
    WORK(1) = WorkSize<T>(minsize);
    return info;
  }
  if (n == 0) return info;
  if (nbmax >= n) {
    info = Sytri(uplo, n, a, lda, ipiv, work);
  } else {
    info = Sytri2x(uplo, n, a, lda, ipiv, work, nbmax);
  }
  return info;
}

template <typename T>
void Heswapr(char uplo, blasint n, T* a, blasint lda, blasint i1, blasint i2) {
  const Matrix<T> A(a, lda);
  blasint i;
  bool upper;
  T tmp;
  upper = Lsame(uplo, 'U');
  if (upper) {
    // UPPER
    // first swap
    // - swap column I1 and I2 from I1 to I1-1
    Swap(i1 - 1, A.ptr(1, i1), 1, A.ptr(1, i2), 1);
    // second swap :
    // - swap A(I1,I1) and A(I2,I2)
    // - swap row I1 from I1+1 to I2-1 with col I2 from I1+1 to I2-1
    // - swap A(I2,I1) and A(I1,I2)
    tmp = A(i1, i1);
    A(i1, i1) = A(i2, i2);
    A(i2, i2) = tmp;
    for (i = 1; i <= i2 - i1 - 1; ++i) {
      tmp = A(i1, i1 + i);
      A(i1, i1 + i) = Conj(A(i1 + i, i2));
      A(i1 + i, i2) = Conj(tmp);
    }
    A(i1, i2) = Conj(A(i1, i2));
    // third swap
    // - swap row I1 and I2 from I2+1 to N
    for (i = i2 + 1; i <= n; ++i) {
      tmp = A(i1, i);
      A(i1, i) = A(i2, i);
      A(i2, i) = tmp;
    }
  } else {
    // LOWER
    // first swap
    // - swap row I1 and I2 from 1 to I1-1
    Swap(i1 - 1, A.ptr(i1, 1), lda, A.ptr(i2, 1), lda);
    // second swap :
    // - swap A(I1,I1) and A(I2,I2)
    // - swap col I1 from I1+1 to I2-1 with row I2 from I1+1 to I2-1
    // - swap A(I2,I1) and A(I1,I2)
    tmp = A(i1, i1);
    A(i1, i1) = A(i2, i2);
    A(i2, i2) = tmp;
    for (i = 1; i <= i2 - i1 - 1; ++i) {
      tmp = A(i1 + i, i1);
      A(i1 + i, i1) = Conj(A(i2, i1 + i));
      A(i2, i1 + i) = Conj(tmp);
    }
    A(i2, i1) = Conj(A(i2, i1));
    // third swap
    // - swap col I1 and I2 from I2+1 to N
    for (i = i2 + 1; i <= n; ++i) {
      tmp = A(i, i1);
      A(i, i1) = A(i, i2);
      A(i, i2) = tmp;
    }
  }
}

template <typename T>
blasint Hetri2x(char uplo, blasint n, T* a, blasint lda, const blasint* ipiv,
                T* work, blasint nb) {
  using R = RealT<T>;
  const R one = R(1.0);
  const T cone = T(1);
  const T zero = T(0);
  const Matrix<T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  const Matrix<T> WORK(work, n + nb + 1);
  blasint count, cut, i, invd, ip, j, k, nnb, u11;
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
    Xerbla<T>("HETRI2X", -info);
    return info;
  }
  if (n == 0) return info;
  // Convert A
  // Workspace got Non-diag elements of D
  Syconv(uplo, 'C', n, a, lda, ipiv, work);
  // Check that the diagonal matrix D is nonsingular.
  if (upper) {
    // Upper triangular storage: examine D from bottom to top
    for (info = n; info >= 1; --info) {
      if (IPIV(info) > 0 && A(info, info) == zero) return info;
    }
  } else {
    // Lower triangular storage: examine D from top to bottom.
    for (info = 1; info <= n; ++info) {
      if (IPIV(info) > 0 && A(info, info) == zero) return info;
    }
  }
  info = 0;
  // Splitting Workspace
  // U01 is a block (N,NB+1)
  // The first element of U01 is in WORK(1,1)
  // U11 is a block (NB+1,NB+1)
  // The first element of U11 is in WORK(N+1,1)
  u11 = n;
  // INVD is a block (N,2)
  // The first element of INVD is in WORK(1,INVD)
  invd = nb + 2;
  if (upper) {
    // invA = P * inv(U**H)*inv(D)*inv(U)*P**H.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D)*inv(U)
    k = 1;
    while (k <= n) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = one / std::real(A(k, k));
        WORK(k, invd + 1) = 0;
        k = k + 1;
      } else {
        // 2 x 2 diagonal NNB
        t = std::abs(WORK(k + 1, 1));
        ak = std::real(A(k, k)) / t;
        akp1 = std::real(A(k + 1, k + 1)) / t;
        akkp1 = WORK(k + 1, 1) / t;
        d = t * (ak * akp1 - one);
        WORK(k, invd) = akp1 / d;
        WORK(k + 1, invd + 1) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k + 1, invd) = Conj(WORK(k, invd + 1));
        k = k + 2;
      }
    }
    // inv(U**H) = (inv(U))**H
    // inv(U**H)*inv(D)*inv(U)
    cut = n;
    while (cut > 0) {
      nnb = nb;
      if (cut <= nnb) {
        nnb = cut;
      } else {
        count = 0;
        // count negative elements,
        for (i = cut + 1 - nnb; i <= cut; ++i) {
          if (IPIV(i) < 0) count = count + 1;
        }
        // need a even number for a clear cut
        if (count % 2 == 1) nnb = nnb + 1;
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
          WORK(u11 + i, j) = zero;
        }
        for (j = i + 1; j <= nnb; ++j) {
          WORK(u11 + i, j) = A(cut + i, cut + j);
        }
      }
      // invD*U01
      i = 1;
      while (i <= cut) {
        if (IPIV(i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(i, j) = WORK(i, invd) * WORK(i, j);
          }
          i = i + 1;
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i + 1, j);
            WORK(i, j) =
                WORK(i, invd) * u01_i_j + WORK(i, invd + 1) * u01_ip1_j;
            WORK(i + 1, j) =
                WORK(i + 1, invd) * u01_i_j + WORK(i + 1, invd + 1) * u01_ip1_j;
          }
          i = i + 2;
        }
      }
      // invD1*U11
      i = 1;
      while (i <= nnb) {
        if (IPIV(cut + i) > 0) {
          for (j = i; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
          i = i + 1;
        } else {
          for (j = i; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i + 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * WORK(u11 + i + 1, j);
            WORK(u11 + i + 1, j) = WORK(cut + i + 1, invd) * u11_i_j +
                                   WORK(cut + i + 1, invd + 1) * u11_ip1_j;
          }
          i = i + 2;
        }
      }
      // U11**H*invD1*U11->U11
      Trmm('L', 'U', 'C', 'U', nnb, nnb, cone, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      // U01**H*invD*U01->A(CUT+I,CUT+J)
      Gemm('C', 'N', nnb, nnb, cut, cone, A.ptr(1, cut + 1), lda, work,
           n + nb + 1, zero, WORK.ptr(u11 + 1, 1), n + nb + 1);
      // U11 =  U11**H*invD1*U11 + U01**H*invD*U01
      for (i = 1; i <= nnb; ++i) {
        for (j = i; j <= nnb; ++j) {
          A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
        }
      }
      // U01 =  U00**H*invD0*U01
      Trmm('L', uplo, 'C', 'U', cut, nnb, cone, a, lda, work, n + nb + 1);
      // Update U01
      for (i = 1; i <= cut; ++i) {
        for (j = 1; j <= nnb; ++j) {
          A(i, cut + j) = WORK(i, j);
        }
      }
      // Next Block
    }
    // Apply PERMUTATIONS P and P**H: P * inv(U**H)*inv(D)*inv(U) *P**H
    i = 1;
    while (i <= n) {
      if (IPIV(i) > 0) {
        ip = IPIV(i);
        if (i < ip) Heswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Heswapr(uplo, n, a, lda, ip, i);
      } else {
        ip = -IPIV(i);
        i = i + 1;
        if ((i - 1) < ip) Heswapr(uplo, n, a, lda, i - 1, ip);
        if ((i - 1) > ip) Heswapr(uplo, n, a, lda, ip, i - 1);
      }
      i = i + 1;
    }
  } else {
    // LOWER...
    // invA = P * inv(U**H)*inv(D)*inv(U)*P**H.
    info = Trtri(uplo, 'U', n, a, lda);
    // inv(D) and inv(D)*inv(U)
    k = n;
    while (k >= 1) {
      if (IPIV(k) > 0) {
        // 1 x 1 diagonal NNB
        WORK(k, invd) = one / std::real(A(k, k));
        WORK(k, invd + 1) = 0;
        k = k - 1;
      } else {
        // 2 x 2 diagonal NNB
        t = std::abs(WORK(k - 1, 1));
        ak = std::real(A(k - 1, k - 1)) / t;
        akp1 = std::real(A(k, k)) / t;
        akkp1 = WORK(k - 1, 1) / t;
        d = t * (ak * akp1 - one);
        WORK(k - 1, invd) = akp1 / d;
        WORK(k, invd) = ak / d;
        WORK(k, invd + 1) = -akkp1 / d;
        WORK(k - 1, invd + 1) = Conj(WORK(k, invd + 1));
        k = k - 2;
      }
    }
    // inv(U**H) = (inv(U))**H
    // inv(U**H)*inv(D)*inv(U)
    cut = 0;
    while (cut < n) {
      nnb = nb;
      if (cut + nnb >= n) {
        nnb = n - cut;
      } else {
        count = 0;
        // count negative elements,
        for (i = cut + 1; i <= cut + nnb; ++i) {
          if (IPIV(i) < 0) count = count + 1;
        }
        // need a even number for a clear cut
        if (count % 2 == 1) nnb = nnb + 1;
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
          WORK(u11 + i, j) = zero;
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
          i = i - 1;
        } else {
          for (j = 1; j <= nnb; ++j) {
            u01_i_j = WORK(i, j);
            u01_ip1_j = WORK(i - 1, j);
            WORK(i, j) = WORK(cut + nnb + i, invd) * u01_i_j +
                         WORK(cut + nnb + i, invd + 1) * u01_ip1_j;
            WORK(i - 1, j) = WORK(cut + nnb + i - 1, invd + 1) * u01_i_j +
                             WORK(cut + nnb + i - 1, invd) * u01_ip1_j;
          }
          i = i - 2;
        }
      }
      // invD1*L11
      i = nnb;
      while (i >= 1) {
        if (IPIV(cut + i) > 0) {
          for (j = 1; j <= nnb; ++j) {
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j);
          }
          i = i - 1;
        } else {
          for (j = 1; j <= nnb; ++j) {
            u11_i_j = WORK(u11 + i, j);
            u11_ip1_j = WORK(u11 + i - 1, j);
            WORK(u11 + i, j) = WORK(cut + i, invd) * WORK(u11 + i, j) +
                               WORK(cut + i, invd + 1) * u11_ip1_j;
            WORK(u11 + i - 1, j) = WORK(cut + i - 1, invd + 1) * u11_i_j +
                                   WORK(cut + i - 1, invd) * u11_ip1_j;
          }
          i = i - 2;
        }
      }
      // L11**H*invD1*L11->L11
      Trmm('L', uplo, 'C', 'U', nnb, nnb, cone, A.ptr(cut + 1, cut + 1), lda,
           WORK.ptr(u11 + 1, 1), n + nb + 1);
      for (i = 1; i <= nnb; ++i) {
        for (j = 1; j <= i; ++j) {
          A(cut + i, cut + j) = WORK(u11 + i, j);
        }
      }
      if ((cut + nnb) < n) {
        // L21**H*invD2*L21->A(CUT+I,CUT+J)
        Gemm('C', 'N', nnb, nnb, n - nnb - cut, cone,
             A.ptr(cut + nnb + 1, cut + 1), lda, work, n + nb + 1, zero,
             WORK.ptr(u11 + 1, 1), n + nb + 1);
        // L11 =  L11**H*invD1*L11 + U01**H*invD*U01
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = A(cut + i, cut + j) + WORK(u11 + i, j);
          }
        }
        // L01 =  L22**H*invD2*L21
        Trmm('L', uplo, 'C', 'U', n - nnb - cut, nnb, cone,
             A.ptr(cut + nnb + 1, cut + nnb + 1), lda, work, n + nb + 1);
        // Update L21
        for (i = 1; i <= n - cut - nnb; ++i) {
          for (j = 1; j <= nnb; ++j) {
            A(cut + nnb + i, cut + j) = WORK(i, j);
          }
        }
      } else {
        // L11 =  L11**H*invD1*L11
        for (i = 1; i <= nnb; ++i) {
          for (j = 1; j <= i; ++j) {
            A(cut + i, cut + j) = WORK(u11 + i, j);
          }
        }
      }
      // Next Block
      cut = cut + nnb;
    }
    // Apply PERMUTATIONS P and P**H: P * inv(U**H)*inv(D)*inv(U) *P**H
    i = n;
    while (i >= 1) {
      if (IPIV(i) > 0) {
        ip = IPIV(i);
        if (i < ip) Heswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Heswapr(uplo, n, a, lda, ip, i);
      } else {
        ip = -IPIV(i);
        if (i < ip) Heswapr(uplo, n, a, lda, i, ip);
        if (i > ip) Heswapr(uplo, n, a, lda, ip, i);
        i = i - 1;
      }
      i = i - 1;
    }
  }
  return info;
}

template <typename T>
blasint Hetri2(char uplo, blasint n, T* a, blasint lda, const blasint* ipiv,
               T* work, blasint lwork) {
  Wsize minsize = 0;
  const char opts[2] = {uplo, '\0'};
  const Matrix<T> A(a, lda);
  const Vector<const blasint> IPIV(ipiv);
  const Vector<T> WORK(work);
  blasint nbmax;
  bool lquery, upper;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  lquery = (lwork == -1);
  // Get blocksize
  nbmax = Ilaenv<T>(1, "HETRF", opts, n, -1, -1, -1);
  if (n == 0) {
    minsize = 1;
  } else if (nbmax >= n) {
    minsize = n;
  } else {
    minsize = (static_cast<Wsize>(n) + nbmax + 1) * (nbmax + 3);
  }
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  } else if (lwork < minsize && !lquery) {
    info = -7;
  }
  if (info != 0) {
    Xerbla<T>("HETRI2", -info);
    return info;
  } else if (lquery) {
    WORK(1) = WorkSize<T>(minsize);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  if (nbmax >= n) {
    info = Hetri(uplo, n, a, lda, ipiv, work);
  } else {
    info = Hetri2x(uplo, n, a, lda, ipiv, work, nbmax);
  }
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                         \
  template void Syswapr<T>(char, blasint, T*, blasint, blasint, blasint);     \
  template blasint Sytri2x<T>(char, blasint, T*, blasint, const blasint*, T*, \
                              blasint);                                       \
  template blasint Sytri2<T>(char, blasint, T*, blasint, const blasint*, T*,  \
                             blasint);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                                 \
  template void Heswapr<T>(char, blasint, T*, blasint, blasint, blasint);     \
  template blasint Hetri2x<T>(char, blasint, T*, blasint, const blasint*, T*, \
                              blasint);                                       \
  template blasint Hetri2<T>(char, blasint, T*, blasint, const blasint*, T*,  \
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

HWYBLAS_API void ssyswapr_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const hwyblas_int* i1,
                           const hwyblas_int* i2, size_t /*uplo_len*/) {
  lapack::Syswapr<float>(*uplo, *n, a, *lda, *i1, *i2);
}

HWYBLAS_API void dsyswapr_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const hwyblas_int* i1,
                           const hwyblas_int* i2, size_t /*uplo_len*/) {
  lapack::Syswapr<double>(*uplo, *n, a, *lda, *i1, *i2);
}

HWYBLAS_API void csyswapr_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const hwyblas_int* i1,
                           const hwyblas_int* i2, size_t /*uplo_len*/) {
  lapack::Syswapr<c32>(*uplo, *n, As<c32>(a), *lda, *i1, *i2);
}

HWYBLAS_API void zsyswapr_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const hwyblas_int* i1,
                           const hwyblas_int* i2, size_t /*uplo_len*/) {
  lapack::Syswapr<c64>(*uplo, *n, As<c64>(a), *lda, *i1, *i2);
}

HWYBLAS_API void ssytri2x_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const hwyblas_int* ipiv,
                           float* work, const hwyblas_int* nb,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2x<float>(*uplo, *n, a, *lda, ipiv, work, *nb);
}

HWYBLAS_API void dsytri2x_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const hwyblas_int* ipiv,
                           double* work, const hwyblas_int* nb,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2x<double>(*uplo, *n, a, *lda, ipiv, work, *nb);
}

HWYBLAS_API void csytri2x_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const hwyblas_int* ipiv,
                           float* work, const hwyblas_int* nb,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2x<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work),
                               *nb);
}

HWYBLAS_API void zsytri2x_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const hwyblas_int* ipiv,
                           double* work, const hwyblas_int* nb,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2x<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work),
                               *nb);
}

HWYBLAS_API void ssytri2_(const char* uplo, const hwyblas_int* n, float* a,
                          const hwyblas_int* lda, const hwyblas_int* ipiv,
                          float* work, const hwyblas_int* lwork,
                          hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2<float>(*uplo, *n, a, *lda, ipiv, work, *lwork);
}

HWYBLAS_API void dsytri2_(const char* uplo, const hwyblas_int* n, double* a,
                          const hwyblas_int* lda, const hwyblas_int* ipiv,
                          double* work, const hwyblas_int* lwork,
                          hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2<double>(*uplo, *n, a, *lda, ipiv, work, *lwork);
}

HWYBLAS_API void csytri2_(const char* uplo, const hwyblas_int* n, float* a,
                          const hwyblas_int* lda, const hwyblas_int* ipiv,
                          float* work, const hwyblas_int* lwork,
                          hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work),
                              *lwork);
}

HWYBLAS_API void zsytri2_(const char* uplo, const hwyblas_int* n, double* a,
                          const hwyblas_int* lda, const hwyblas_int* ipiv,
                          double* work, const hwyblas_int* lwork,
                          hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Sytri2<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work),
                              *lwork);
}

HWYBLAS_API void cheswapr_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const hwyblas_int* i1,
                           const hwyblas_int* i2, size_t /*uplo_len*/) {
  lapack::Heswapr<c32>(*uplo, *n, As<c32>(a), *lda, *i1, *i2);
}

HWYBLAS_API void zheswapr_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const hwyblas_int* i1,
                           const hwyblas_int* i2, size_t /*uplo_len*/) {
  lapack::Heswapr<c64>(*uplo, *n, As<c64>(a), *lda, *i1, *i2);
}

HWYBLAS_API void chetri2x_(const char* uplo, const hwyblas_int* n, float* a,
                           const hwyblas_int* lda, const hwyblas_int* ipiv,
                           float* work, const hwyblas_int* nb,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hetri2x<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work),
                               *nb);
}

HWYBLAS_API void zhetri2x_(const char* uplo, const hwyblas_int* n, double* a,
                           const hwyblas_int* lda, const hwyblas_int* ipiv,
                           double* work, const hwyblas_int* nb,
                           hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hetri2x<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work),
                               *nb);
}

HWYBLAS_API void chetri2_(const char* uplo, const hwyblas_int* n, float* a,
                          const hwyblas_int* lda, const hwyblas_int* ipiv,
                          float* work, const hwyblas_int* lwork,
                          hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hetri2<c32>(*uplo, *n, As<c32>(a), *lda, ipiv, As<c32>(work),
                              *lwork);
}

HWYBLAS_API void zhetri2_(const char* uplo, const hwyblas_int* n, double* a,
                          const hwyblas_int* lda, const hwyblas_int* ipiv,
                          double* work, const hwyblas_int* lwork,
                          hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Hetri2<c64>(*uplo, *n, As<c64>(a), *lda, ipiv, As<c64>(work),
                              *lwork);
}

}  // extern "C"
