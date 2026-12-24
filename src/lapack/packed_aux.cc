// Packed storage: norms (xLANSP, xLANHP, xLANTP), scaling (xLAQSP, xLAQHP),
// conversions (xTPTTR, xTRTTP), the scaled triangular solve xLATPS and the
// complex symmetric xSPMV and xSPR.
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

// y := alpha * A * x + beta * y with the symmetric matrix A in packed storage:
// the BLAS routine for real T, xSPMV of LAPACK for complex T.
template <typename T>
void Spmv(char uplo, blasint n, T alpha, const T* ap, const T* x, blasint incx,
          T beta, T* y, blasint incy) {
  if constexpr (!IsComplex<T>::value) {
    Hpmv(uplo, n, alpha, ap, x, incx, beta, y, incy);
  } else {
    const T zero = T(0), one = T(1);
    const bool upper = Lsame(uplo, 'U');
    blasint info = 0;
    if (!upper && !Lsame(uplo, 'L')) {
      info = 1;
    } else if (n < 0) {
      info = 2;
    } else if (incx == 0) {
      info = 6;
    } else if (incy == 0) {
      info = 9;
    }
    if (info != 0) {
      Xerbla<T>("SPMV ", info);
      return;
    }
    if (n == 0 || (alpha == zero && beta == one)) return;
    // Element i (1-based) of the vector at x resp. y.
    const ptrdiff_t kx = incx > 0 ? 0 : -static_cast<ptrdiff_t>(n - 1) * incx;
    const ptrdiff_t ky = incy > 0 ? 0 : -static_cast<ptrdiff_t>(n - 1) * incy;
    const auto X = [&](blasint i) {
      return x[kx + static_cast<ptrdiff_t>(i - 1) * incx];
    };
    const auto Y = [&](blasint i) -> T& {
      return y[ky + static_cast<ptrdiff_t>(i - 1) * incy];
    };
    // First form y := beta * y.
    if (beta != one) {
      for (blasint i = 1; i <= n; ++i) {
        Y(i) = beta == zero ? zero : beta * Y(i);
      }
    }
    if (alpha == zero) return;
    const Vector<const T> AP(ap);
    blasint kk = 1;
    for (blasint j = 1; j <= n; ++j) {
      const T temp1 = alpha * X(j);
      T temp2 = zero;
      if (upper) {
        blasint k = kk;
        for (blasint i = 1; i <= j - 1; ++i) {
          Y(i) = Y(i) + temp1 * AP(k);
          temp2 = temp2 + AP(k) * X(i);
          ++k;
        }
        Y(j) = Y(j) + temp1 * AP(kk + j - 1) + alpha * temp2;
        kk += j;
      } else {
        Y(j) = Y(j) + temp1 * AP(kk);
        blasint k = kk + 1;
        for (blasint i = j + 1; i <= n; ++i) {
          Y(i) = Y(i) + temp1 * AP(k);
          temp2 = temp2 + AP(k) * X(i);
          ++k;
        }
        Y(j) = Y(j) + alpha * temp2;
        kk += n - j + 1;
      }
    }
  }
}

// A := alpha * x * x**T + A with the symmetric matrix A in packed storage:
// the BLAS routine for real T, xSPR of LAPACK for complex T.
template <typename T>
void Spr(char uplo, blasint n, T alpha, const T* x, blasint incx, T* ap) {
  if constexpr (!IsComplex<T>::value) {
    Hpr(uplo, n, alpha, x, incx, ap);
  } else {
    const T zero = T(0);
    const bool upper = Lsame(uplo, 'U');
    blasint info = 0;
    if (!upper && !Lsame(uplo, 'L')) {
      info = 1;
    } else if (n < 0) {
      info = 2;
    } else if (incx == 0) {
      info = 5;
    }
    if (info != 0) {
      Xerbla<T>("SPR  ", info);
      return;
    }
    if (n == 0 || alpha == zero) return;
    const ptrdiff_t kx = incx > 0 ? 0 : -static_cast<ptrdiff_t>(n - 1) * incx;
    const auto X = [&](blasint i) {
      return x[kx + static_cast<ptrdiff_t>(i - 1) * incx];
    };
    const Vector<T> AP(ap);
    blasint kk = 1;
    for (blasint j = 1; j <= n; ++j) {
      const blasint len = upper ? j : n - j + 1;
      const blasint first = upper ? 1 : j;
      if (X(j) != zero) {
        const T temp = alpha * X(j);
        for (blasint i = 0; i < len; ++i) {
          AP(kk + i) = AP(kk + i) + X(first + i) * temp;
        }
      }
      kk += len;
    }
  }
}

template <typename T>
blasint LatpsReal(char uplo, char trans, char diag, char normin, blasint n,
                  const T* ap, T* x, RealT<T>* scale_out, RealT<T>* cnorm) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R half = R(0.5e+0);
  const R one = R(1.0);
  const Vector<const R> AP(ap);
  const Vector<R> CNORM(cnorm);
  const Vector<R> X(x);
  blasint i, imax, ip, j, jfirst, jinc, jlast, jlen;
  bool notran, nounit, upper;
  R bignum, grow, rec, smlnum, sumj, tjj, tjjs, tmax, tscal, uscal, xbnd, xj,
      xmax;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  notran = Lsame(trans, 'N');
  nounit = Lsame(diag, 'N');
  // Test the input parameters.
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -2;
  } else if (!nounit && !Lsame(diag, 'U')) {
    info = -3;
  } else if (!Lsame(normin, 'Y') && !Lsame(normin, 'N')) {
    info = -4;
  } else if (n < 0) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("LATPS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Determine machine dependent parameters to control overflow.
  smlnum = Lamch<R>('S') / Lamch<R>('P');
  bignum = one / smlnum;
  *scale_out = one;
  if (Lsame(normin, 'N')) {
    // Compute the 1-norm of each column, not including the diagonal.
    if (upper) {
      // A is upper triangular.
      ip = 1;
      for (j = 1; j <= n; ++j) {
        CNORM(j) = Asum(j - 1, AP.ptr(ip), 1);
        ip = ip + j;
      }
    } else {
      // A is lower triangular.
      ip = 1;
      for (j = 1; j <= n - 1; ++j) {
        CNORM(j) = Asum(n - j, AP.ptr(ip + 1), 1);
        ip = ip + n - j + 1;
      }
      CNORM(n) = zero;
    }
  }
  // Scale the column norms by TSCAL if the maximum element in CNORM is
  // greater than BIGNUM.
  imax = Iamax(n, cnorm, 1);
  tmax = CNORM(imax);
  if (tmax <= bignum) {
    tscal = one;
  } else {
    tscal = one / (smlnum * tmax);
    Rscal(n, tscal, cnorm, 1);
  }
  // Compute a bound on the computed solution vector to see if the
  // Level 2 BLAS routine DTPSV can be used.
  j = Iamax(n, x, 1);
  xmax = std::abs(X(j));
  xbnd = xmax;
  if (notran) {
    // Compute the growth in A * x = b.
    if (upper) {
      jfirst = n;
      jlast = 1;
      jinc = -1;
    } else {
      jfirst = 1;
      jlast = n;
      jinc = 1;
    }
    if (tscal != one) {
      grow = zero;
      goto L50;
    }
    if (nounit) {
      // A is non-unit triangular.
      // Compute GROW = 1/G(j) and XBND = 1/M(j).
      // Initially, G(0) = max{x(i), i=1,...,n}.
      grow = one / Max(xbnd, smlnum);
      xbnd = grow;
      ip = jfirst * (jfirst + 1) / 2;
      jlen = n;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L50;
        // M(j) = G(j-1) / abs(A(j,j))
        tjj = std::abs(AP(ip));
        xbnd = Min(xbnd, Min(one, tjj) * grow);
        if (tjj + CNORM(j) >= smlnum) {
          // G(j) = G(j-1)*( 1 + CNORM(j) / abs(A(j,j)) )
          grow = grow * (tjj / (tjj + CNORM(j)));
        } else {
          // G(j) could overflow, set GROW to 0.
          grow = zero;
        }
        ip = ip + jinc * jlen;
        jlen = jlen - 1;
      }
      grow = xbnd;
    } else {
      // A is unit triangular.
      // Compute GROW = 1/G(j), where G(0) = max{x(i), i=1,...,n}.
      grow = Min(one, one / Max(xbnd, smlnum));
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L50;
        // G(j) = G(j-1)*( 1 + CNORM(j) )
        grow = grow * (one / (one + CNORM(j)));
      }
    }
  L50:;
  } else {
    // Compute the growth in A**T * x = b.
    if (upper) {
      jfirst = 1;
      jlast = n;
      jinc = 1;
    } else {
      jfirst = n;
      jlast = 1;
      jinc = -1;
    }
    if (tscal != one) {
      grow = zero;
      goto L80;
    }
    if (nounit) {
      // A is non-unit triangular.
      // Compute GROW = 1/G(j) and XBND = 1/M(j).
      // Initially, M(0) = max{x(i), i=1,...,n}.
      grow = one / Max(xbnd, smlnum);
      xbnd = grow;
      ip = jfirst * (jfirst + 1) / 2;
      jlen = 1;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L80;
        // G(j) = max( G(j-1), M(j-1)*( 1 + CNORM(j) ) )
        xj = one + CNORM(j);
        grow = Min(grow, xbnd / xj);
        // M(j) = M(j-1)*( 1 + CNORM(j) ) / abs(A(j,j))
        tjj = std::abs(AP(ip));
        if (xj > tjj) xbnd = xbnd * (tjj / xj);
        jlen = jlen + 1;
        ip = ip + jinc * jlen;
      }
      grow = Min(grow, xbnd);
    } else {
      // A is unit triangular.
      // Compute GROW = 1/G(j), where G(0) = max{x(i), i=1,...,n}.
      grow = Min(one, one / Max(xbnd, smlnum));
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L80;
        // G(j) = ( 1 + CNORM(j) )*G(j-1)
        xj = one + CNORM(j);
        grow = grow / xj;
      }
    }
  L80:;
  }
  if ((grow * tscal) > smlnum) {
    // Use the Level 2 BLAS solve if the reciprocal of the bound on
    // elements of X is not too small.
    Tpsv(uplo, trans, diag, n, ap, x, 1);
  } else {
    // Use a Level 1 BLAS solve, scaling intermediate results.
    if (xmax > bignum) {
      // Scale X so that its components are less than or equal to
      // BIGNUM in absolute value.
      *scale_out = bignum / xmax;
      Rscal(n, *scale_out, x, 1);
      xmax = bignum;
    }
    if (notran) {
      // Solve A * x = b
      ip = jfirst * (jfirst + 1) / 2;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Compute x(j) = b(j) / A(j,j), scaling x if necessary.
        xj = std::abs(X(j));
        if (nounit) {
          tjjs = AP(ip) * tscal;
        } else {
          tjjs = tscal;
          if (tscal == one) goto L100;
        }
        tjj = std::abs(tjjs);
        if (tjj > smlnum) {
          // abs(A(j,j)) > SMLNUM:
          if (tjj < one) {
            if (xj > tjj * bignum) {
              // Scale x by 1/b(j).
              rec = one / xj;
              Rscal(n, rec, x, 1);
              *scale_out = *scale_out * rec;
              xmax = xmax * rec;
            }
          }
          X(j) = X(j) / tjjs;
          xj = std::abs(X(j));
        } else if (tjj > zero) {
          // 0 < abs(A(j,j)) <= SMLNUM:
          if (xj > tjj * bignum) {
            // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM
            // to avoid overflow when dividing by A(j,j).
            rec = (tjj * bignum) / xj;
            if (CNORM(j) > one) {
              // Scale by 1/CNORM(j) to avoid overflow when
              // multiplying x(j) times column j.
              rec = rec / CNORM(j);
            }
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
            xmax = xmax * rec;
          }
          X(j) = X(j) / tjjs;
          xj = std::abs(X(j));
        } else {
          // A(j,j) = 0:  Set x(1:n) = 0, x(j) = 1, and
          // *scale_out = 0, and compute a solution to A*x = 0.
          for (i = 1; i <= n; ++i) {
            X(i) = zero;
          }
          X(j) = one;
          xj = one;
          *scale_out = zero;
          xmax = zero;
        }
      L100:
        // Scale x if necessary to avoid overflow when adding a
        // multiple of column j of A.
        if (xj > one) {
          rec = one / xj;
          if (CNORM(j) > (bignum - xmax) * rec) {
            // Scale x by 1/(2*abs(x(j))).
            rec = rec * half;
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
          }
        } else if (xj * CNORM(j) > (bignum - xmax)) {
          // Scale x by 1/2.
          Rscal(n, half, x, 1);
          *scale_out = *scale_out * half;
        }
        if (upper) {
          if (j > 1) {
            // Compute the update
            // x(1:j-1) := x(1:j-1) - x(j) * A(1:j-1,j)
            Axpy(j - 1, -X(j) * tscal, AP.ptr(ip - j + 1), 1, x, 1);
            i = Iamax(j - 1, x, 1);
            xmax = std::abs(X(i));
          }
          ip = ip - j;
        } else {
          if (j < n) {
            // Compute the update
            // x(j+1:n) := x(j+1:n) - x(j) * A(j+1:n,j)
            Axpy(n - j, -X(j) * tscal, AP.ptr(ip + 1), 1, X.ptr(j + 1), 1);
            i = j + Iamax(n - j, X.ptr(j + 1), 1);
            xmax = std::abs(X(i));
          }
          ip = ip + n - j + 1;
        }
      }
    } else {
      // Solve A**T * x = b
      ip = jfirst * (jfirst + 1) / 2;
      jlen = 1;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Compute x(j) = b(j) - sum A(k,j)*x(k).
        // k<>j
        xj = std::abs(X(j));
        uscal = tscal;
        rec = one / Max(xmax, one);
        if (CNORM(j) > (bignum - xj) * rec) {
          // If x(j) could overflow, *scale_out x by 1/(2*XMAX).
          rec = rec * half;
          if (nounit) {
            tjjs = AP(ip) * tscal;
          } else {
            tjjs = tscal;
          }
          tjj = std::abs(tjjs);
          if (tjj > one) {
            // Divide by A(j,j) when scaling x if A(j,j) > 1.
            rec = Min(one, rec * tjj);
            uscal = uscal / tjjs;
          }
          if (rec < one) {
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
            xmax = xmax * rec;
          }
        }
        sumj = zero;
        if (uscal == one) {
          // If the scaling needed for A in the dot product is 1,
          // call DDOT to perform the dot product.
          if (upper) {
            sumj = Dotu(j - 1, AP.ptr(ip - j + 1), 1, x, 1);
          } else if (j < n) {
            sumj = Dotu(n - j, AP.ptr(ip + 1), 1, X.ptr(j + 1), 1);
          }
        } else {
          // Otherwise, use in-line code for the dot product.
          if (upper) {
            for (i = 1; i <= j - 1; ++i) {
              sumj = sumj + (AP(ip - j + i) * uscal) * X(i);
            }
          } else if (j < n) {
            for (i = 1; i <= n - j; ++i) {
              sumj = sumj + (AP(ip + i) * uscal) * X(j + i);
            }
          }
        }
        if (uscal == tscal) {
          // Compute x(j) := ( x(j) - sumj ) / A(j,j) if 1/A(j,j)
          // was not used to *scale_out the dotproduct.
          X(j) = X(j) - sumj;
          xj = std::abs(X(j));
          if (nounit) {
            // Compute x(j) = x(j) / A(j,j), scaling if necessary.
            tjjs = AP(ip) * tscal;
          } else {
            tjjs = tscal;
            if (tscal == one) goto L150;
          }
          tjj = std::abs(tjjs);
          if (tjj > smlnum) {
            // abs(A(j,j)) > SMLNUM:
            if (tjj < one) {
              if (xj > tjj * bignum) {
                // Scale X by 1/abs(x(j)).
                rec = one / xj;
                Rscal(n, rec, x, 1);
                *scale_out = *scale_out * rec;
                xmax = xmax * rec;
              }
            }
            X(j) = X(j) / tjjs;
          } else if (tjj > zero) {
            // 0 < abs(A(j,j)) <= SMLNUM:
            if (xj > tjj * bignum) {
              // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM.
              rec = (tjj * bignum) / xj;
              Rscal(n, rec, x, 1);
              *scale_out = *scale_out * rec;
              xmax = xmax * rec;
            }
            X(j) = X(j) / tjjs;
          } else {
            // A(j,j) = 0:  Set x(1:n) = 0, x(j) = 1, and
            // *scale_out = 0, and compute a solution to A**T*x = 0.
            for (i = 1; i <= n; ++i) {
              X(i) = zero;
            }
            X(j) = one;
            *scale_out = zero;
            xmax = zero;
          }
        L150:;
        } else {
          // Compute x(j) := x(j) / A(j,j)  - sumj if the dot
          // product has already been divided by 1/A(j,j).
          // False positive: the path that would leave it unset cannot occur.
          X(j) =
              // NOLINTNEXTLINE(clang-analyzer-*)
              X(j) / tjjs - sumj;
        }
        xmax = Max(xmax, std::abs(X(j)));
        jlen = jlen + 1;
        ip = ip + jinc * jlen;
      }
    }
    *scale_out = *scale_out / tscal;
  }
  // Scale the column norms by 1/TSCAL for return.
  if (tscal != one) {
    Rscal(n, one / tscal, cnorm, 1);
  }
  return info;
}

template <typename T>
blasint LatpsComplex(char uplo, char trans, char diag, char normin, blasint n,
                     const T* ap, T* x, RealT<T>* scale_out, RealT<T>* cnorm) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const R half = R(0.5e+0);
  const R one = R(1.0);
  const R two = R(2.0);
  const Vector<const T> AP(ap);
  const Vector<R> CNORM(cnorm);
  const Vector<T> X(x);
  blasint i, imax, ip, j, jfirst, jinc, jlast, jlen;
  bool notran, nounit, upper;
  R bignum, grow, rec, smlnum, tjj, tmax, tscal, xbnd, xj, xmax;
  T csumj, tjjs, uscal;
  blasint info = 0;
  upper = Lsame(uplo, 'U');
  notran = Lsame(trans, 'N');
  nounit = Lsame(diag, 'N');
  // Test the input parameters.
  if (!upper && !Lsame(uplo, 'L')) {
    info = -1;
  } else if (!notran && !Lsame(trans, 'T') && !Lsame(trans, 'C')) {
    info = -2;
  } else if (!nounit && !Lsame(diag, 'U')) {
    info = -3;
  } else if (!Lsame(normin, 'Y') && !Lsame(normin, 'N')) {
    info = -4;
  } else if (n < 0) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("LATPS", -info);
    return info;
  }
  // Quick return if possible
  if (n == 0) return info;
  // Determine machine dependent parameters to control overflow.
  smlnum = Lamch<R>('S');
  bignum = one / smlnum;
  smlnum = smlnum / Lamch<R>('P');
  bignum = one / smlnum;
  *scale_out = one;
  if (Lsame(normin, 'N')) {
    // Compute the 1-norm of each column, not including the diagonal.
    if (upper) {
      // A is upper triangular.
      ip = 1;
      for (j = 1; j <= n; ++j) {
        CNORM(j) = Asum(j - 1, AP.ptr(ip), 1);
        ip = ip + j;
      }
    } else {
      // A is lower triangular.
      ip = 1;
      for (j = 1; j <= n - 1; ++j) {
        CNORM(j) = Asum(n - j, AP.ptr(ip + 1), 1);
        ip = ip + n - j + 1;
      }
      CNORM(n) = zero;
    }
  }
  // Scale the column norms by TSCAL if the maximum element in CNORM is
  // greater than BIGNUM/2.
  imax = Iamax(n, cnorm, 1);
  tmax = CNORM(imax);
  if (tmax <= bignum * half) {
    tscal = one;
  } else {
    tscal = half / (smlnum * tmax);
    Rscal<R>(n, tscal, cnorm, 1);
  }
  // Compute a bound on the computed solution vector to see if the
  // Level 2 BLAS routine ZTPSV can be used.
  xmax = zero;
  for (j = 1; j <= n; ++j) {
    xmax = Max(xmax, Cabs2(X(j)));
  }
  xbnd = xmax;
  if (notran) {
    // Compute the growth in A * x = b.
    if (upper) {
      jfirst = n;
      jlast = 1;
      jinc = -1;
    } else {
      jfirst = 1;
      jlast = n;
      jinc = 1;
    }
    if (tscal != one) {
      grow = zero;
      goto L60;
    }
    if (nounit) {
      // A is non-unit triangular.
      // Compute GROW = 1/G(j) and XBND = 1/M(j).
      // Initially, G(0) = max{x(i), i=1,...,n}.
      grow = half / Max(xbnd, smlnum);
      xbnd = grow;
      ip = jfirst * (jfirst + 1) / 2;
      jlen = n;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L60;
        tjjs = AP(ip);
        tjj = Cabs1(tjjs);
        if (tjj >= smlnum) {
          // M(j) = G(j-1) / abs(A(j,j))
          xbnd = Min(xbnd, Min(one, tjj) * grow);
        } else {
          // M(j) could overflow, set XBND to 0.
          xbnd = zero;
        }
        if (tjj + CNORM(j) >= smlnum) {
          // G(j) = G(j-1)*( 1 + CNORM(j) / abs(A(j,j)) )
          grow = grow * (tjj / (tjj + CNORM(j)));
        } else {
          // G(j) could overflow, set GROW to 0.
          grow = zero;
        }
        ip = ip + jinc * jlen;
        jlen = jlen - 1;
      }
      grow = xbnd;
    } else {
      // A is unit triangular.
      // Compute GROW = 1/G(j), where G(0) = max{x(i), i=1,...,n}.
      grow = Min(one, half / Max(xbnd, smlnum));
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L60;
        // G(j) = G(j-1)*( 1 + CNORM(j) )
        grow = grow * (one / (one + CNORM(j)));
      }
    }
  L60:;
  } else {
    // Compute the growth in A**T * x = b  or  A**H * x = b.
    if (upper) {
      jfirst = 1;
      jlast = n;
      jinc = 1;
    } else {
      jfirst = n;
      jlast = 1;
      jinc = -1;
    }
    if (tscal != one) {
      grow = zero;
      goto L90;
    }
    if (nounit) {
      // A is non-unit triangular.
      // Compute GROW = 1/G(j) and XBND = 1/M(j).
      // Initially, M(0) = max{x(i), i=1,...,n}.
      grow = half / Max(xbnd, smlnum);
      xbnd = grow;
      ip = jfirst * (jfirst + 1) / 2;
      jlen = 1;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L90;
        // G(j) = max( G(j-1), M(j-1)*( 1 + CNORM(j) ) )
        xj = one + CNORM(j);
        grow = Min(grow, xbnd / xj);
        tjjs = AP(ip);
        tjj = Cabs1(tjjs);
        if (tjj >= smlnum) {
          // M(j) = M(j-1)*( 1 + CNORM(j) ) / abs(A(j,j))
          if (xj > tjj) xbnd = xbnd * (tjj / xj);
        } else {
          // M(j) could overflow, set XBND to 0.
          xbnd = zero;
        }
        jlen = jlen + 1;
        ip = ip + jinc * jlen;
      }
      grow = Min(grow, xbnd);
    } else {
      // A is unit triangular.
      // Compute GROW = 1/G(j), where G(0) = max{x(i), i=1,...,n}.
      grow = Min(one, half / Max(xbnd, smlnum));
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Exit the loop if the growth factor is too small.
        if (grow <= smlnum) goto L90;
        // G(j) = ( 1 + CNORM(j) )*G(j-1)
        xj = one + CNORM(j);
        grow = grow / xj;
      }
    }
  L90:;
  }
  if ((grow * tscal) > smlnum) {
    // Use the Level 2 BLAS solve if the reciprocal of the bound on
    // elements of X is not too small.
    Tpsv(uplo, trans, diag, n, ap, x, 1);
  } else {
    // Use a Level 1 BLAS solve, scaling intermediate results.
    if (xmax > bignum * half) {
      // Scale X so that its components are less than or equal to
      // BIGNUM in absolute value.
      *scale_out = (bignum * half) / xmax;
      Rscal(n, *scale_out, x, 1);
      xmax = bignum;
    } else {
      xmax = xmax * two;
    }
    if (notran) {
      // Solve A * x = b
      ip = jfirst * (jfirst + 1) / 2;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Compute x(j) = b(j) / A(j,j), scaling x if necessary.
        xj = Cabs1(X(j));
        if (nounit) {
          tjjs = AP(ip) * tscal;
        } else {
          tjjs = tscal;
          if (tscal == one) goto L110;
        }
        tjj = Cabs1(tjjs);
        if (tjj > smlnum) {
          // abs(A(j,j)) > SMLNUM:
          if (tjj < one) {
            if (xj > tjj * bignum) {
              // Scale x by 1/b(j).
              rec = one / xj;
              Rscal(n, rec, x, 1);
              *scale_out = *scale_out * rec;
              xmax = xmax * rec;
            }
          }
          X(j) = Ladiv(X(j), tjjs);
          xj = Cabs1(X(j));
        } else if (tjj > zero) {
          // 0 < abs(A(j,j)) <= SMLNUM:
          if (xj > tjj * bignum) {
            // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM
            // to avoid overflow when dividing by A(j,j).
            rec = (tjj * bignum) / xj;
            if (CNORM(j) > one) {
              // Scale by 1/CNORM(j) to avoid overflow when
              // multiplying x(j) times column j.
              rec = rec / CNORM(j);
            }
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
            xmax = xmax * rec;
          }
          X(j) = Ladiv(X(j), tjjs);
          xj = Cabs1(X(j));
        } else {
          // A(j,j) = 0:  Set x(1:n) = 0, x(j) = 1, and
          // *scale_out = 0, and compute a solution to A*x = 0.
          for (i = 1; i <= n; ++i) {
            X(i) = zero;
          }
          X(j) = one;
          xj = one;
          *scale_out = zero;
          xmax = zero;
        }
      L110:
        // Scale x if necessary to avoid overflow when adding a
        // multiple of column j of A.
        if (xj > one) {
          rec = one / xj;
          if (CNORM(j) > (bignum - xmax) * rec) {
            // Scale x by 1/(2*abs(x(j))).
            rec = rec * half;
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
          }
        } else if (xj * CNORM(j) > (bignum - xmax)) {
          // Scale x by 1/2.
          Rscal(n, half, x, 1);
          *scale_out = *scale_out * half;
        }
        if (upper) {
          if (j > 1) {
            // Compute the update
            // x(1:j-1) := x(1:j-1) - x(j) * A(1:j-1,j)
            Axpy(j - 1, -X(j) * tscal, AP.ptr(ip - j + 1), 1, x, 1);
            i = Iamax(j - 1, x, 1);
            xmax = Cabs1(X(i));
          }
          ip = ip - j;
        } else {
          if (j < n) {
            // Compute the update
            // x(j+1:n) := x(j+1:n) - x(j) * A(j+1:n,j)
            Axpy(n - j, -X(j) * tscal, AP.ptr(ip + 1), 1, X.ptr(j + 1), 1);
            i = j + Iamax(n - j, X.ptr(j + 1), 1);
            xmax = Cabs1(X(i));
          }
          ip = ip + n - j + 1;
        }
      }
    } else if (Lsame(trans, 'T')) {
      // Solve A**T * x = b
      ip = jfirst * (jfirst + 1) / 2;
      jlen = 1;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Compute x(j) = b(j) - sum A(k,j)*x(k).
        // k<>j
        xj = Cabs1(X(j));
        uscal = tscal;
        rec = one / Max(xmax, one);
        if (CNORM(j) > (bignum - xj) * rec) {
          // If x(j) could overflow, *scale_out x by 1/(2*XMAX).
          rec = rec * half;
          if (nounit) {
            tjjs = AP(ip) * tscal;
          } else {
            tjjs = tscal;
          }
          tjj = Cabs1(tjjs);
          if (tjj > one) {
            // Divide by A(j,j) when scaling x if A(j,j) > 1.
            rec = Min(one, rec * tjj);
            uscal = Ladiv(uscal, tjjs);
          }
          if (rec < one) {
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
            xmax = xmax * rec;
          }
        }
        csumj = zero;
        if (uscal == T(one)) {
          // If the scaling needed for A in the dot product is 1,
          // call ZDOTU to perform the dot product.
          if (upper) {
            csumj = Dotu(j - 1, AP.ptr(ip - j + 1), 1, x, 1);
          } else if (j < n) {
            csumj = Dotu(n - j, AP.ptr(ip + 1), 1, X.ptr(j + 1), 1);
          }
        } else {
          // Otherwise, use in-line code for the dot product.
          if (upper) {
            for (i = 1; i <= j - 1; ++i) {
              csumj = csumj + (AP(ip - j + i) * uscal) * X(i);
            }
          } else if (j < n) {
            for (i = 1; i <= n - j; ++i) {
              csumj = csumj + (AP(ip + i) * uscal) * X(j + i);
            }
          }
        }
        if (uscal == T(tscal)) {
          // Compute x(j) := ( x(j) - CSUMJ ) / A(j,j) if 1/A(j,j)
          // was not used to *scale_out the dotproduct.
          X(j) = X(j) - csumj;
          xj = Cabs1(X(j));
          if (nounit) {
            // Compute x(j) = x(j) / A(j,j), scaling if necessary.
            tjjs = AP(ip) * tscal;
          } else {
            tjjs = tscal;
            if (tscal == one) goto L160;
          }
          tjj = Cabs1(tjjs);
          if (tjj > smlnum) {
            // abs(A(j,j)) > SMLNUM:
            if (tjj < one) {
              if (xj > tjj * bignum) {
                // Scale X by 1/abs(x(j)).
                rec = one / xj;
                Rscal(n, rec, x, 1);
                *scale_out = *scale_out * rec;
                xmax = xmax * rec;
              }
            }
            X(j) = Ladiv(X(j), tjjs);
          } else if (tjj > zero) {
            // 0 < abs(A(j,j)) <= SMLNUM:
            if (xj > tjj * bignum) {
              // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM.
              rec = (tjj * bignum) / xj;
              Rscal(n, rec, x, 1);
              *scale_out = *scale_out * rec;
              xmax = xmax * rec;
            }
            X(j) = Ladiv(X(j), tjjs);
          } else {
            // A(j,j) = 0:  Set x(1:n) = 0, x(j) = 1, and
            // *scale_out = 0 and compute a solution to A**T *x = 0.
            for (i = 1; i <= n; ++i) {
              X(i) = zero;
            }
            X(j) = one;
            *scale_out = zero;
            xmax = zero;
          }
        L160:;
        } else {
          // Compute x(j) := x(j) / A(j,j) - CSUMJ if the dot
          // product has already been divided by 1/A(j,j).
          X(j) = Ladiv(X(j), tjjs) - csumj;
        }
        xmax = Max(xmax, Cabs1(X(j)));
        jlen = jlen + 1;
        ip = ip + jinc * jlen;
      }
    } else {
      // Solve A**H * x = b
      ip = jfirst * (jfirst + 1) / 2;
      jlen = 1;
      for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
        // Compute x(j) = b(j) - sum A(k,j)*x(k).
        // k<>j
        xj = Cabs1(X(j));
        uscal = tscal;
        rec = one / Max(xmax, one);
        if (CNORM(j) > (bignum - xj) * rec) {
          // If x(j) could overflow, *scale_out x by 1/(2*XMAX).
          rec = rec * half;
          if (nounit) {
            tjjs = Conj(AP(ip)) * tscal;
          } else {
            tjjs = tscal;
          }
          tjj = Cabs1(tjjs);
          if (tjj > one) {
            // Divide by A(j,j) when scaling x if A(j,j) > 1.
            rec = Min(one, rec * tjj);
            uscal = Ladiv(uscal, tjjs);
          }
          if (rec < one) {
            Rscal(n, rec, x, 1);
            *scale_out = *scale_out * rec;
            xmax = xmax * rec;
          }
        }
        csumj = zero;
        if (uscal == T(one)) {
          // If the scaling needed for A in the dot product is 1,
          // call ZDOTC to perform the dot product.
          if (upper) {
            csumj = Dotc(j - 1, AP.ptr(ip - j + 1), 1, x, 1);
          } else if (j < n) {
            csumj = Dotc(n - j, AP.ptr(ip + 1), 1, X.ptr(j + 1), 1);
          }
        } else {
          // Otherwise, use in-line code for the dot product.
          if (upper) {
            for (i = 1; i <= j - 1; ++i) {
              csumj = csumj + (Conj(AP(ip - j + i)) * uscal) * X(i);
            }
          } else if (j < n) {
            for (i = 1; i <= n - j; ++i) {
              csumj = csumj + (Conj(AP(ip + i)) * uscal) * X(j + i);
            }
          }
        }
        if (uscal == T(tscal)) {
          // Compute x(j) := ( x(j) - CSUMJ ) / A(j,j) if 1/A(j,j)
          // was not used to *scale_out the dotproduct.
          X(j) = X(j) - csumj;
          xj = Cabs1(X(j));
          if (nounit) {
            // Compute x(j) = x(j) / A(j,j), scaling if necessary.
            tjjs = Conj(AP(ip)) * tscal;
          } else {
            tjjs = tscal;
            if (tscal == one) goto L210;
          }
          tjj = Cabs1(tjjs);
          if (tjj > smlnum) {
            // abs(A(j,j)) > SMLNUM:
            if (tjj < one) {
              if (xj > tjj * bignum) {
                // Scale X by 1/abs(x(j)).
                rec = one / xj;
                Rscal(n, rec, x, 1);
                *scale_out = *scale_out * rec;
                xmax = xmax * rec;
              }
            }
            X(j) = Ladiv(X(j), tjjs);
          } else if (tjj > zero) {
            // 0 < abs(A(j,j)) <= SMLNUM:
            if (xj > tjj * bignum) {
              // Scale x by (1/abs(x(j)))*abs(A(j,j))*BIGNUM.
              rec = (tjj * bignum) / xj;
              Rscal(n, rec, x, 1);
              *scale_out = *scale_out * rec;
              xmax = xmax * rec;
            }
            X(j) = Ladiv(X(j), tjjs);
          } else {
            // A(j,j) = 0:  Set x(1:n) = 0, x(j) = 1, and
            // *scale_out = 0 and compute a solution to A**H *x = 0.
            for (i = 1; i <= n; ++i) {
              X(i) = zero;
            }
            X(j) = one;
            *scale_out = zero;
            xmax = zero;
          }
        L210:;
        } else {
          // Compute x(j) := x(j) / A(j,j) - CSUMJ if the dot
          // product has already been divided by 1/A(j,j).
          X(j) = Ladiv(X(j), tjjs) - csumj;
        }
        xmax = Max(xmax, Cabs1(X(j)));
        jlen = jlen + 1;
        ip = ip + jinc * jlen;
      }
    }
    *scale_out = *scale_out / tscal;
  }
  // Scale the column norms by 1/TSCAL for return.
  if (tscal != one) {
    Rscal<R>(n, one / tscal, cnorm, 1);
  }
  return info;
}

template <typename T>
blasint Latps(char uplo, char trans, char diag, char normin, blasint n,
              const T* ap, T* x, RealT<T>* scale, RealT<T>* cnorm) {
  if constexpr (IsComplex<T>::value) {
    return LatpsComplex(uplo, trans, diag, normin, n, ap, x, scale, cnorm);
  } else {
    return LatpsReal(uplo, trans, diag, normin, n, ap, x, scale, cnorm);
  }
}

template <typename T>
RealT<T> Lansp(char norm, char uplo, blasint n, const T* ap, RealT<T>* work) {
  using R = RealT<T>;
  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const T> AP(ap);
  const Vector<R> WORK(work);
  blasint i, j, k;
  R absa, scale, sum, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    value = zero;
    if (Lsame(uplo, 'U')) {
      k = 1;
      for (j = 1; j <= n; ++j) {
        for (i = k; i <= k + j - 1; ++i) {
          sum = std::abs(AP(i));
          if (value < sum || std::isnan(sum)) value = sum;
        }
        k = k + j;
      }
    } else {
      k = 1;
      for (j = 1; j <= n; ++j) {
        for (i = k; i <= k + n - j; ++i) {
          sum = std::abs(AP(i));
          if (value < sum || std::isnan(sum)) value = sum;
        }
        k = k + n - j + 1;
      }
    }
  } else if ((Lsame(norm, 'I')) || (Lsame(norm, 'O')) || (norm == '1')) {
    // Find normI(A) ( = norm1(A), since A is symmetric).
    value = zero;
    k = 1;
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        sum = zero;
        for (i = 1; i <= j - 1; ++i) {
          absa = std::abs(AP(k));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
          k = k + 1;
        }
        WORK(j) = sum + std::abs(AP(k));
        k = k + 1;
      }
      for (i = 1; i <= n; ++i) {
        sum = WORK(i);
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (i = 1; i <= n; ++i) {
        WORK(i) = zero;
      }
      for (j = 1; j <= n; ++j) {
        sum = WORK(j) + std::abs(AP(k));
        k = k + 1;
        for (i = j + 1; i <= n; ++i) {
          absa = std::abs(AP(k));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
          k = k + 1;
        }
        if (value < sum || std::isnan(sum)) value = sum;
      }
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    k = 2;
    if (Lsame(uplo, 'U')) {
      for (j = 2; j <= n; ++j) {
        Lassq(j - 1, AP.ptr(k), 1, &scale, &sum);
        k = k + j;
      }
    } else {
      for (j = 1; j <= n - 1; ++j) {
        Lassq(n - j, AP.ptr(k), 1, &scale, &sum);
        k = k + n - j + 1;
      }
    }
    sum = 2 * sum;
    k = 1;
    for (i = 1; i <= n; ++i) {
      if (std::real(AP(k)) != zero) {
        absa = std::abs(std::real(AP(k)));
        if (scale < absa) {
          sum = one + sum * ((scale / absa) * (scale / absa));
          scale = absa;
        } else {
          sum = sum + ((absa / scale) * (absa / scale));
        }
      }
      if (std::imag(AP(k)) != zero) {
        absa = std::abs(std::imag(AP(k)));
        if (scale < absa) {
          sum = one + sum * ((scale / absa) * (scale / absa));
          scale = absa;
        } else {
          sum = sum + ((absa / scale) * (absa / scale));
        }
      }
      if (Lsame(uplo, 'U')) {
        k = k + i + 1;
      } else {
        k = k + n - i + 1;
      }
    }
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
RealT<T> Lanhp(char norm, char uplo, blasint n, const T* ap, RealT<T>* work) {
  using R = RealT<T>;
  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const T> AP(ap);
  const Vector<R> WORK(work);
  blasint i, j, k;
  R absa, scale, sum, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    value = zero;
    if (Lsame(uplo, 'U')) {
      k = 0;
      for (j = 1; j <= n; ++j) {
        for (i = k + 1; i <= k + j - 1; ++i) {
          sum = std::abs(AP(i));
          if (value < sum || std::isnan(sum)) value = sum;
        }
        k = k + j;
        sum = std::abs(std::real(AP(k)));
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      k = 1;
      for (j = 1; j <= n; ++j) {
        sum = std::abs(std::real(AP(k)));
        if (value < sum || std::isnan(sum)) value = sum;
        for (i = k + 1; i <= k + n - j; ++i) {
          sum = std::abs(AP(i));
          if (value < sum || std::isnan(sum)) value = sum;
        }
        k = k + n - j + 1;
      }
    }
  } else if ((Lsame(norm, 'I')) || (Lsame(norm, 'O')) || (norm == '1')) {
    // Find normI(A) ( = norm1(A), since A is hermitian).
    value = zero;
    k = 1;
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        sum = zero;
        for (i = 1; i <= j - 1; ++i) {
          absa = std::abs(AP(k));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
          k = k + 1;
        }
        WORK(j) = sum + std::abs(std::real(AP(k)));
        k = k + 1;
      }
      for (i = 1; i <= n; ++i) {
        sum = WORK(i);
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (i = 1; i <= n; ++i) {
        WORK(i) = zero;
      }
      for (j = 1; j <= n; ++j) {
        sum = WORK(j) + std::abs(std::real(AP(k)));
        k = k + 1;
        for (i = j + 1; i <= n; ++i) {
          absa = std::abs(AP(k));
          sum = sum + absa;
          WORK(i) = WORK(i) + absa;
          k = k + 1;
        }
        if (value < sum || std::isnan(sum)) value = sum;
      }
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    scale = zero;
    sum = one;
    k = 2;
    if (Lsame(uplo, 'U')) {
      for (j = 2; j <= n; ++j) {
        Lassq(j - 1, AP.ptr(k), 1, &scale, &sum);
        k = k + j;
      }
    } else {
      for (j = 1; j <= n - 1; ++j) {
        Lassq(n - j, AP.ptr(k), 1, &scale, &sum);
        k = k + n - j + 1;
      }
    }
    sum = 2 * sum;
    k = 1;
    for (i = 1; i <= n; ++i) {
      if (std::real(AP(k)) != zero) {
        absa = std::abs(std::real(AP(k)));
        if (scale < absa) {
          sum = one + sum * ((scale / absa) * (scale / absa));
          scale = absa;
        } else {
          sum = sum + ((absa / scale) * (absa / scale));
        }
      }
      if (Lsame(uplo, 'U')) {
        k = k + i + 1;
      } else {
        k = k + n - i + 1;
      }
    }
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
RealT<T> Lantp(char norm, char uplo, char diag, blasint n, const T* ap,
               RealT<T>* work) {
  using R = RealT<T>;
  const R one = R(1.0);
  const R zero = R(0.0);
  const Vector<const T> AP(ap);
  const Vector<R> WORK(work);
  blasint i, j, k;
  bool udiag;
  R scale, sum, value = R(0);
  if (n == 0) {
    value = zero;
  } else if (Lsame(norm, 'M')) {
    // Find max(abs(A(i,j))).
    k = 1;
    if (Lsame(diag, 'U')) {
      value = one;
      if (Lsame(uplo, 'U')) {
        for (j = 1; j <= n; ++j) {
          for (i = k; i <= k + j - 2; ++i) {
            sum = std::abs(AP(i));
            if (value < sum || std::isnan(sum)) value = sum;
          }
          k = k + j;
        }
      } else {
        for (j = 1; j <= n; ++j) {
          for (i = k + 1; i <= k + n - j; ++i) {
            sum = std::abs(AP(i));
            if (value < sum || std::isnan(sum)) value = sum;
          }
          k = k + n - j + 1;
        }
      }
    } else {
      value = zero;
      if (Lsame(uplo, 'U')) {
        for (j = 1; j <= n; ++j) {
          for (i = k; i <= k + j - 1; ++i) {
            sum = std::abs(AP(i));
            if (value < sum || std::isnan(sum)) value = sum;
          }
          k = k + j;
        }
      } else {
        for (j = 1; j <= n; ++j) {
          for (i = k; i <= k + n - j; ++i) {
            sum = std::abs(AP(i));
            if (value < sum || std::isnan(sum)) value = sum;
          }
          k = k + n - j + 1;
        }
      }
    }
  } else if ((Lsame(norm, 'O')) || (norm == '1')) {
    // Find norm1(A).
    value = zero;
    k = 1;
    udiag = Lsame(diag, 'U');
    if (Lsame(uplo, 'U')) {
      for (j = 1; j <= n; ++j) {
        if (udiag) {
          sum = one;
          for (i = k; i <= k + j - 2; ++i) {
            sum = sum + std::abs(AP(i));
          }
        } else {
          sum = zero;
          for (i = k; i <= k + j - 1; ++i) {
            sum = sum + std::abs(AP(i));
          }
        }
        k = k + j;
        if (value < sum || std::isnan(sum)) value = sum;
      }
    } else {
      for (j = 1; j <= n; ++j) {
        if (udiag) {
          sum = one;
          for (i = k + 1; i <= k + n - j; ++i) {
            sum = sum + std::abs(AP(i));
          }
        } else {
          sum = zero;
          for (i = k; i <= k + n - j; ++i) {
            sum = sum + std::abs(AP(i));
          }
        }
        k = k + n - j + 1;
        if (value < sum || std::isnan(sum)) value = sum;
      }
    }
  } else if (Lsame(norm, 'I')) {
    // Find normI(A).
    k = 1;
    if (Lsame(uplo, 'U')) {
      if (Lsame(diag, 'U')) {
        for (i = 1; i <= n; ++i) {
          WORK(i) = one;
        }
        for (j = 1; j <= n; ++j) {
          for (i = 1; i <= j - 1; ++i) {
            WORK(i) = WORK(i) + std::abs(AP(k));
            k = k + 1;
          }
          k = k + 1;
        }
      } else {
        for (i = 1; i <= n; ++i) {
          WORK(i) = zero;
        }
        for (j = 1; j <= n; ++j) {
          for (i = 1; i <= j; ++i) {
            WORK(i) = WORK(i) + std::abs(AP(k));
            k = k + 1;
          }
        }
      }
    } else {
      if (Lsame(diag, 'U')) {
        for (i = 1; i <= n; ++i) {
          WORK(i) = one;
        }
        for (j = 1; j <= n; ++j) {
          k = k + 1;
          for (i = j + 1; i <= n; ++i) {
            WORK(i) = WORK(i) + std::abs(AP(k));
            k = k + 1;
          }
        }
      } else {
        for (i = 1; i <= n; ++i) {
          WORK(i) = zero;
        }
        for (j = 1; j <= n; ++j) {
          for (i = j; i <= n; ++i) {
            WORK(i) = WORK(i) + std::abs(AP(k));
            k = k + 1;
          }
        }
      }
    }
    value = zero;
    for (i = 1; i <= n; ++i) {
      sum = WORK(i);
      if (value < sum || std::isnan(sum)) value = sum;
    }
  } else if ((Lsame(norm, 'F')) || (Lsame(norm, 'E'))) {
    // Find normF(A).
    if (Lsame(uplo, 'U')) {
      if (Lsame(diag, 'U')) {
        scale = one;
        sum = n;
        k = 2;
        for (j = 2; j <= n; ++j) {
          Lassq(j - 1, AP.ptr(k), 1, &scale, &sum);
          k = k + j;
        }
      } else {
        scale = zero;
        sum = one;
        k = 1;
        for (j = 1; j <= n; ++j) {
          Lassq(j, AP.ptr(k), 1, &scale, &sum);
          k = k + j;
        }
      }
    } else {
      if (Lsame(diag, 'U')) {
        scale = one;
        sum = n;
        k = 2;
        for (j = 1; j <= n - 1; ++j) {
          Lassq(n - j, AP.ptr(k), 1, &scale, &sum);
          k = k + n - j + 1;
        }
      } else {
        scale = zero;
        sum = one;
        k = 1;
        for (j = 1; j <= n; ++j) {
          Lassq(n - j + 1, AP.ptr(k), 1, &scale, &sum);
          k = k + n - j + 1;
        }
      }
    }
    value = scale * std::sqrt(sum);
  }
  return value;
}

template <typename T>
void Laqsp(char uplo, blasint n, T* ap, const RealT<T>* s, RealT<T> scond,
           RealT<T> amax, char* equed) {
  using R = RealT<T>;
  const R one = R(1.0);
  const R thresh = R(0.1e+0);
  const Vector<T> AP(ap);
  const Vector<const R> S(s);
  blasint i, j, jc;
  R cj, large, small;
  if (n <= 0) {
    *equed = 'N';
    return;
  }
  // Initialize LARGE and SMALL.
  small = Lamch<R>('S') / Lamch<R>('P');
  large = one / small;
  if (scond >= thresh && amax >= small && amax <= large) {
    // No equilibration
    *equed = 'N';
  } else {
    // Replace A by diag(S) * A * diag(S).
    if (Lsame(uplo, 'U')) {
      // Upper triangle of A is stored.
      jc = 1;
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        for (i = 1; i <= j; ++i) {
          AP(jc + i - 1) = cj * S(i) * AP(jc + i - 1);
        }
        jc = jc + j;
      }
    } else {
      // Lower triangle of A is stored.
      jc = 1;
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        for (i = j; i <= n; ++i) {
          AP(jc + i - j) = cj * S(i) * AP(jc + i - j);
        }
        jc = jc + n - j + 1;
      }
    }
    *equed = 'Y';
  }
}

template <typename T>
void Laqhp(char uplo, blasint n, T* ap, const RealT<T>* s, RealT<T> scond,
           RealT<T> amax, char* equed) {
  using R = RealT<T>;
  const R one = R(1.0);
  const R thresh = R(0.1e+0);
  const Vector<T> AP(ap);
  const Vector<const R> S(s);
  blasint i, j, jc;
  R cj, large, small;
  if (n <= 0) {
    *equed = 'N';
    return;
  }
  // Initialize LARGE and SMALL.
  small = Lamch<R>('S') / Lamch<R>('P');
  large = one / small;
  if (scond >= thresh && amax >= small && amax <= large) {
    // No equilibration
    *equed = 'N';
  } else {
    // Replace A by diag(S) * A * diag(S).
    if (Lsame(uplo, 'U')) {
      // Upper triangle of A is stored.
      jc = 1;
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        for (i = 1; i <= j - 1; ++i) {
          AP(jc + i - 1) = cj * S(i) * AP(jc + i - 1);
        }
        AP(jc + j - 1) = cj * cj * std::real(AP(jc + j - 1));
        jc = jc + j;
      }
    } else {
      // Lower triangle of A is stored.
      jc = 1;
      for (j = 1; j <= n; ++j) {
        cj = S(j);
        AP(jc) = cj * cj * std::real(AP(jc));
        for (i = j + 1; i <= n; ++i) {
          AP(jc + i - j) = cj * S(i) * AP(jc + i - j);
        }
        jc = jc + n - j + 1;
      }
    }
    *equed = 'Y';
  }
}

template <typename T>
blasint Tpttr(char uplo, blasint n, const T* ap, T* a, blasint lda) {
  const Matrix<T> A(a, lda);
  const Vector<const T> AP(ap);
  blasint i, j, k;
  bool lower;
  blasint info = 0;
  lower = Lsame(uplo, 'L');
  if (!lower && !Lsame(uplo, 'U')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -5;
  }
  if (info != 0) {
    Xerbla<T>("TPTTR", -info);
    return info;
  }
  if (lower) {
    k = 0;
    for (j = 1; j <= n; ++j) {
      for (i = j; i <= n; ++i) {
        k = k + 1;
        A(i, j) = AP(k);
      }
    }
  } else {
    k = 0;
    for (j = 1; j <= n; ++j) {
      for (i = 1; i <= j; ++i) {
        k = k + 1;
        A(i, j) = AP(k);
      }
    }
  }
  return info;
}

template <typename T>
blasint Trttp(char uplo, blasint n, const T* a, blasint lda, T* ap) {
  const Matrix<const T> A(a, lda);
  const Vector<T> AP(ap);
  blasint i, j, k;
  bool lower;
  blasint info = 0;
  lower = Lsame(uplo, 'L');
  if (!lower && !Lsame(uplo, 'U')) {
    info = -1;
  } else if (n < 0) {
    info = -2;
  } else if (lda < Max<blasint>(1, n)) {
    info = -4;
  }
  if (info != 0) {
    Xerbla<T>("TRTTP", -info);
    return info;
  }
  if (lower) {
    k = 0;
    for (j = 1; j <= n; ++j) {
      for (i = j; i <= n; ++i) {
        k = k + 1;
        AP(k) = A(i, j);
      }
    }
  } else {
    k = 0;
    for (j = 1; j <= n; ++j) {
      for (i = 1; i <= j; ++i) {
        k = k + 1;
        AP(k) = A(i, j);
      }
    }
  }
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                         \
  template RealT<T> Lansp<T>(char, char, blasint, const T*, RealT<T>*);       \
  template RealT<T> Lantp<T>(char, char, char, blasint, const T*, RealT<T>*); \
  template void Laqsp<T>(char, blasint, T*, const RealT<T>*, RealT<T>,        \
                         RealT<T>, char*);                                    \
  template blasint Tpttr<T>(char, blasint, const T*, T*, blasint);            \
  template blasint Trttp<T>(char, blasint, const T*, blasint, T*);            \
  template void Spmv<T>(char, blasint, T, const T*, const T*, blasint, T, T*, \
                        blasint);                                             \
  template void Spr<T>(char, blasint, T, const T*, blasint, T*);              \
  template blasint Latps<T>(char, char, char, char, blasint, const T*, T*,    \
                            RealT<T>*, RealT<T>*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

#define HWYBLAS_LAPACK_INSTANTIATE_COMPLEX(T)                           \
  template RealT<T> Lanhp<T>(char, char, blasint, const T*, RealT<T>*); \
  template void Laqhp<T>(char, blasint, T*, const RealT<T>*, RealT<T>,  \
                         RealT<T>, char*);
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

HWYBLAS_API float slansp_(const char* norm, const char* uplo,
                          const hwyblas_int* n, const float* ap, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lansp<float>(*norm, *uplo, *n, ap, work);
}

HWYBLAS_API double dlansp_(const char* norm, const char* uplo,
                           const hwyblas_int* n, const double* ap, double* work,
                           size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lansp<double>(*norm, *uplo, *n, ap, work);
}

HWYBLAS_API float clansp_(const char* norm, const char* uplo,
                          const hwyblas_int* n, const float* ap, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lansp<c32>(*norm, *uplo, *n, As<c32>(const_cast<float*>(ap)),
                            work);
}

HWYBLAS_API double zlansp_(const char* norm, const char* uplo,
                           const hwyblas_int* n, const double* ap, double* work,
                           size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lansp<c64>(*norm, *uplo, *n, As<c64>(const_cast<double*>(ap)),
                            work);
}

HWYBLAS_API float clanhp_(const char* norm, const char* uplo,
                          const hwyblas_int* n, const float* ap, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lanhp<c32>(*norm, *uplo, *n, As<c32>(const_cast<float*>(ap)),
                            work);
}

HWYBLAS_API double zlanhp_(const char* norm, const char* uplo,
                           const hwyblas_int* n, const double* ap, double* work,
                           size_t /*norm_len*/, size_t /*uplo_len*/) {
  return lapack::Lanhp<c64>(*norm, *uplo, *n, As<c64>(const_cast<double*>(ap)),
                            work);
}

HWYBLAS_API float slantp_(const char* norm, const char* uplo, const char* diag,
                          const hwyblas_int* n, const float* ap, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/,
                          size_t /*diag_len*/) {
  return lapack::Lantp<float>(*norm, *uplo, *diag, *n, ap, work);
}

HWYBLAS_API double dlantp_(const char* norm, const char* uplo, const char* diag,
                           const hwyblas_int* n, const double* ap, double* work,
                           size_t /*norm_len*/, size_t /*uplo_len*/,
                           size_t /*diag_len*/) {
  return lapack::Lantp<double>(*norm, *uplo, *diag, *n, ap, work);
}

HWYBLAS_API float clantp_(const char* norm, const char* uplo, const char* diag,
                          const hwyblas_int* n, const float* ap, float* work,
                          size_t /*norm_len*/, size_t /*uplo_len*/,
                          size_t /*diag_len*/) {
  return lapack::Lantp<c32>(*norm, *uplo, *diag, *n,
                            As<c32>(const_cast<float*>(ap)), work);
}

HWYBLAS_API double zlantp_(const char* norm, const char* uplo, const char* diag,
                           const hwyblas_int* n, const double* ap, double* work,
                           size_t /*norm_len*/, size_t /*uplo_len*/,
                           size_t /*diag_len*/) {
  return lapack::Lantp<c64>(*norm, *uplo, *diag, *n,
                            As<c64>(const_cast<double*>(ap)), work);
}

HWYBLAS_API void slaqsp_(const char* uplo, const hwyblas_int* n, float* ap,
                         const float* s, const float* scond, const float* amax,
                         char* equed, size_t /*uplo_len*/,
                         size_t /*equed_len*/) {
  lapack::Laqsp<float>(*uplo, *n, ap, s, *scond, *amax, equed);
}

HWYBLAS_API void dlaqsp_(const char* uplo, const hwyblas_int* n, double* ap,
                         const double* s, const double* scond,
                         const double* amax, char* equed, size_t /*uplo_len*/,
                         size_t /*equed_len*/) {
  lapack::Laqsp<double>(*uplo, *n, ap, s, *scond, *amax, equed);
}

HWYBLAS_API void claqsp_(const char* uplo, const hwyblas_int* n, float* ap,
                         const float* s, const float* scond, const float* amax,
                         char* equed, size_t /*uplo_len*/,
                         size_t /*equed_len*/) {
  lapack::Laqsp<c32>(*uplo, *n, As<c32>(ap), s, *scond, *amax, equed);
}

HWYBLAS_API void zlaqsp_(const char* uplo, const hwyblas_int* n, double* ap,
                         const double* s, const double* scond,
                         const double* amax, char* equed, size_t /*uplo_len*/,
                         size_t /*equed_len*/) {
  lapack::Laqsp<c64>(*uplo, *n, As<c64>(ap), s, *scond, *amax, equed);
}

HWYBLAS_API void claqhp_(const char* uplo, const hwyblas_int* n, float* ap,
                         const float* s, const float* scond, const float* amax,
                         char* equed, size_t /*uplo_len*/,
                         size_t /*equed_len*/) {
  lapack::Laqhp<c32>(*uplo, *n, As<c32>(ap), s, *scond, *amax, equed);
}

HWYBLAS_API void zlaqhp_(const char* uplo, const hwyblas_int* n, double* ap,
                         const double* s, const double* scond,
                         const double* amax, char* equed, size_t /*uplo_len*/,
                         size_t /*equed_len*/) {
  lapack::Laqhp<c64>(*uplo, *n, As<c64>(ap), s, *scond, *amax, equed);
}

HWYBLAS_API void stpttr_(const char* uplo, const hwyblas_int* n,
                         const float* ap, float* a, const hwyblas_int* lda,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Tpttr<float>(*uplo, *n, ap, a, *lda);
}

HWYBLAS_API void dtpttr_(const char* uplo, const hwyblas_int* n,
                         const double* ap, double* a, const hwyblas_int* lda,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Tpttr<double>(*uplo, *n, ap, a, *lda);
}

HWYBLAS_API void ctpttr_(const char* uplo, const hwyblas_int* n,
                         const float* ap, float* a, const hwyblas_int* lda,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Tpttr<c32>(*uplo, *n, As<c32>(const_cast<float*>(ap)),
                             As<c32>(a), *lda);
}

HWYBLAS_API void ztpttr_(const char* uplo, const hwyblas_int* n,
                         const double* ap, double* a, const hwyblas_int* lda,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Tpttr<c64>(*uplo, *n, As<c64>(const_cast<double*>(ap)),
                             As<c64>(a), *lda);
}

HWYBLAS_API void strttp_(const char* uplo, const hwyblas_int* n, const float* a,
                         const hwyblas_int* lda, float* ap, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Trttp<float>(*uplo, *n, a, *lda, ap);
}

HWYBLAS_API void dtrttp_(const char* uplo, const hwyblas_int* n,
                         const double* a, const hwyblas_int* lda, double* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Trttp<double>(*uplo, *n, a, *lda, ap);
}

HWYBLAS_API void ctrttp_(const char* uplo, const hwyblas_int* n, const float* a,
                         const hwyblas_int* lda, float* ap, hwyblas_int* info,
                         size_t /*uplo_len*/) {
  *info = lapack::Trttp<c32>(*uplo, *n, As<c32>(const_cast<float*>(a)), *lda,
                             As<c32>(ap));
}

HWYBLAS_API void ztrttp_(const char* uplo, const hwyblas_int* n,
                         const double* a, const hwyblas_int* lda, double* ap,
                         hwyblas_int* info, size_t /*uplo_len*/) {
  *info = lapack::Trttp<c64>(*uplo, *n, As<c64>(const_cast<double*>(a)), *lda,
                             As<c64>(ap));
}

HWYBLAS_API void cspmv_(const char* uplo, const hwyblas_int* n,
                        const float* alpha, const float* ap, const float* x,
                        const hwyblas_int* incx, const float* beta, float* y,
                        const hwyblas_int* incy, size_t /*uplo_len*/) {
  const auto in = [](const float* v) { return As<c32>(const_cast<float*>(v)); };
  lapack::Spmv<c32>(*uplo, *n, *in(alpha), in(ap), in(x), *incx, *in(beta),
                    As<c32>(y), *incy);
}

HWYBLAS_API void cspr_(const char* uplo, const hwyblas_int* n,
                       const float* alpha, const float* x,
                       const hwyblas_int* incx, float* ap,
                       size_t /*uplo_len*/) {
  const auto in = [](const float* v) { return As<c32>(const_cast<float*>(v)); };
  lapack::Spr<c32>(*uplo, *n, *in(alpha), in(x), *incx, As<c32>(ap));
}

HWYBLAS_API void zspmv_(const char* uplo, const hwyblas_int* n,
                        const double* alpha, const double* ap, const double* x,
                        const hwyblas_int* incx, const double* beta, double* y,
                        const hwyblas_int* incy, size_t /*uplo_len*/) {
  const auto in = [](const double* v) {
    return As<c64>(const_cast<double*>(v));
  };
  lapack::Spmv<c64>(*uplo, *n, *in(alpha), in(ap), in(x), *incx, *in(beta),
                    As<c64>(y), *incy);
}

HWYBLAS_API void zspr_(const char* uplo, const hwyblas_int* n,
                       const double* alpha, const double* x,
                       const hwyblas_int* incx, double* ap,
                       size_t /*uplo_len*/) {
  const auto in = [](const double* v) {
    return As<c64>(const_cast<double*>(v));
  };
  lapack::Spr<c64>(*uplo, *n, *in(alpha), in(x), *incx, As<c64>(ap));
}

HWYBLAS_API void slatps_(const char* uplo, const char* trans, const char* diag,
                         const char* normin, const hwyblas_int* n,
                         const float* ap, float* x, float* scale, float* cnorm,
                         hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/,
                         size_t /*normin_len*/) {
  *info = lapack::Latps<float>(*uplo, *trans, *diag, *normin, *n, ap, x, scale,
                               cnorm);
}

HWYBLAS_API void dlatps_(const char* uplo, const char* trans, const char* diag,
                         const char* normin, const hwyblas_int* n,
                         const double* ap, double* x, double* scale,
                         double* cnorm, hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/,
                         size_t /*normin_len*/) {
  *info = lapack::Latps<double>(*uplo, *trans, *diag, *normin, *n, ap, x, scale,
                                cnorm);
}

HWYBLAS_API void clatps_(const char* uplo, const char* trans, const char* diag,
                         const char* normin, const hwyblas_int* n,
                         const float* ap, float* x, float* scale, float* cnorm,
                         hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/,
                         size_t /*normin_len*/) {
  *info = lapack::Latps<c32>(*uplo, *trans, *diag, *normin, *n,
                             As<c32>(const_cast<float*>(ap)), As<c32>(x), scale,
                             cnorm);
}

HWYBLAS_API void zlatps_(const char* uplo, const char* trans, const char* diag,
                         const char* normin, const hwyblas_int* n,
                         const double* ap, double* x, double* scale,
                         double* cnorm, hwyblas_int* info, size_t /*uplo_len*/,
                         size_t /*trans_len*/, size_t /*diag_len*/,
                         size_t /*normin_len*/) {
  *info = lapack::Latps<c64>(*uplo, *trans, *diag, *normin, *n,
                             As<c64>(const_cast<double*>(ap)), As<c64>(x),
                             scale, cnorm);
}

}  // extern "C"
