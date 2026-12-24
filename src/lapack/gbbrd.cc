// Reduction of a general band matrix to real upper bidiagonal form (xGBBRD)
// and the vectors of plane rotations it uses (xLARGV, xLARTV).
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

// xLARGV: generates n plane rotations with real cosines so that
// ( c(i) s(i) ; -conj(s(i)) c(i) ) ( x(i) ; y(i) ) = ( r(i) ; 0 ).
// x is overwritten by r and y by the sines.
template <typename T>
void Largv(blasint n, T* x, blasint incx, T* y, blasint incy, RealT<T>* c,
           blasint incc) {
  using R = RealT<T>;
  const R zero = R(0), one = R(1);
  blasint ix = 0, iy = 0, ic = 0;
  if constexpr (!IsComplex<T>::value) {
    for (blasint i = 1; i <= n; ++i) {
      const R f = x[ix];
      const R g = y[iy];
      if (g == zero) {
        c[ic] = one;
      } else if (f == zero) {
        c[ic] = zero;
        y[iy] = one;
        x[ix] = g;
      } else if (std::abs(f) > std::abs(g)) {
        const R t = g / f;
        const R tt = std::sqrt(one + t * t);
        c[ic] = one / tt;
        y[iy] = t * c[ic];
        x[ix] = f * tt;
      } else {
        const R t = f / g;
        const R tt = std::sqrt(one + t * t);
        y[iy] = one / tt;
        c[ic] = t * y[iy];
        x[ix] = g * tt;
      }
      ic += incc;
      iy += incy;
      ix += incx;
    }
  } else {
    const auto abs1 = [](T v) {
      return Max(std::abs(v.real()), std::abs(v.imag()));
    };
    const auto abssq = [](T v) {
      return v.real() * v.real() + v.imag() * v.imag();
    };
    const R safmin = Lamch<R>('S');
    const R eps = Lamch<R>('E');
    const R base = Lamch<R>('B');
    const R safmn2 = std::pow(
        base,
        static_cast<blasint>(std::log(safmin / eps) / std::log(base) / R(2)));
    const R safmx2 = one / safmn2;
    for (blasint i = 1; i <= n; ++i) {
      const T f = x[ix];
      const T g = y[iy];
      R scale = Max(abs1(f), abs1(g));
      T fs = f;
      T gs = g;
      blasint count = 0;
      R cs = one;
      T sn = T(0), r = f;
      bool done = false;
      if (scale >= safmx2) {
        do {
          ++count;
          fs = fs * safmn2;
          gs = gs * safmn2;
          scale = scale * safmn2;
        } while (scale >= safmx2 && count < 20);
      } else if (scale <= safmn2) {
        if (g == T(0)) {
          done = true;
        } else {
          do {
            --count;
            fs = fs * safmx2;
            gs = gs * safmx2;
            scale = scale * safmx2;
          } while (scale <= safmn2);
        }
      }
      if (!done) {
        const R f2 = abssq(fs);
        const R g2 = abssq(gs);
        if (f2 <= Max(g2, one) * safmin) {
          // This is a rare case: F is very small.
          if (f == T(0)) {
            cs = zero;
            r = T(Lapy2(g.real(), g.imag()));
            const R dd = Lapy2(gs.real(), gs.imag());
            sn = T(gs.real() / dd, -gs.imag() / dd);
          } else {
            const R f2s = Lapy2(fs.real(), fs.imag());
            const R g2s = std::sqrt(g2);
            cs = f2s / g2s;
            T ff;
            if (abs1(f) > one) {
              const R dd = Lapy2(f.real(), f.imag());
              ff = T(f.real() / dd, f.imag() / dd);
            } else {
              const R dr = safmx2 * f.real();
              const R di = safmx2 * f.imag();
              const R dd = Lapy2(dr, di);
              ff = T(dr / dd, di / dd);
            }
            sn = ff * T(gs.real() / g2s, -gs.imag() / g2s);
            r = cs * f + sn * g;
          }
        } else {
          // This is the most common case.
          const R f2s = std::sqrt(one + g2 / f2);
          r = T(f2s * fs.real(), f2s * fs.imag());
          cs = one / f2s;
          const R dd = f2 + g2;
          sn = T(r.real() / dd, r.imag() / dd);
          sn = sn * std::conj(gs);
          for (blasint j = 1; j <= count; ++j) r = r * safmx2;
          for (blasint j = 1; j <= -count; ++j) r = r * safmn2;
        }
      }
      c[ic] = cs;
      y[iy] = sn;
      x[ix] = r;
      ic += incc;
      iy += incy;
      ix += incx;
    }
  }
}

// xLARTV: applies n plane rotations with real cosines to the pairs
// (x(i), y(i)).
template <typename T>
void Lartv(blasint n, T* x, blasint incx, T* y, blasint incy, const RealT<T>* c,
           const T* s, blasint incc) {
  blasint ix = 0, iy = 0, ic = 0;
  for (blasint i = 1; i <= n; ++i) {
    const T xi = x[ix];
    const T yi = y[iy];
    x[ix] = c[ic] * xi + s[ic] * yi;
    y[iy] = c[ic] * yi - Conj(s[ic]) * xi;
    ix += incx;
    iy += incy;
    ic += incc;
  }
}

template <typename T>
blasint Gbbrd(char vect, blasint m, blasint n, blasint ncc, blasint kl,
              blasint ku, T* ab, blasint ldab, RealT<T>* d, RealT<T>* e, T* q,
              blasint ldq, T* pt, blasint ldpt, T* c, blasint ldc, T* work,
              RealT<T>* rwork) {
  using R = RealT<T>;
  const R zero = R(0.0);
  const T czero = T(0);
  const T cone = T(1);
  const Matrix<T> AB(ab, ldab);
  const Matrix<T> C(c, ldc);
  const Vector<R> D(d);
  const Vector<R> E(e);
  const Matrix<T> PT(pt, ldpt);
  const Matrix<T> Q(q, ldq);
  R* rw = rwork;
  if constexpr (!IsComplex<T>::value) rw = work + Max(m, n);
  const Vector<R> RWORK(rw);
  const Vector<T> WORK(work);
  blasint i, inca, j, j1, j2, kb, kb1, kk, klm, klu1, kun, l, minmn, ml, ml0,
      mu, mu0, nr, nrt;
  bool wantb, wantc, wantpt, wantq;
  R abst, rc;
  T ra, rb, rs, t;
  wantb = Lsame(vect, 'B');
  wantq = Lsame(vect, 'Q') || wantb;
  wantpt = Lsame(vect, 'P') || wantb;
  wantc = ncc > 0;
  klu1 = kl + ku + 1;
  blasint info = 0;
  if (!wantq && !wantpt && !Lsame(vect, 'N')) {
    info = -1;
  } else if (m < 0) {
    info = -2;
  } else if (n < 0) {
    info = -3;
  } else if (ncc < 0) {
    info = -4;
  } else if (kl < 0) {
    info = -5;
  } else if (ku < 0) {
    info = -6;
  } else if (ldab < klu1) {
    info = -8;
  } else if (ldq < 1 || (wantq && ldq < Max<blasint>(1, m))) {
    info = -12;
  } else if (ldpt < 1 || (wantpt && ldpt < Max<blasint>(1, n))) {
    info = -14;
  } else if (ldc < 1 || (wantc && ldc < Max<blasint>(1, m))) {
    info = -16;
  }
  if (info != 0) {
    Xerbla<T>("GBBRD", -info);
    return info;
  }
  // Initialize Q and P**H to the unit matrix, if needed
  if (wantq) Laset('F', m, m, czero, cone, q, ldq);
  if (wantpt) Laset('F', n, n, czero, cone, pt, ldpt);
  // Quick return if possible.
  if (m == 0 || n == 0) return info;
  minmn = Min<blasint>(m, n);
  if (kl + ku > 1) {
    // Reduce to upper bidiagonal form if KU > 0; if KU = 0, reduce
    // first to lower bidiagonal form and then transform to upper
    // bidiagonal
    if (ku > 0) {
      ml0 = 1;
      mu0 = 2;
    } else {
      ml0 = 2;
      mu0 = 1;
    }
    // Wherever possible, plane rotations are generated and applied in
    // vector operations of length NR over the index set J1:J2:KLU1.
    // The complex sines of the plane rotations are stored in WORK,
    // and the real cosines in RWORK.
    klm = Min<blasint>(m - 1, kl);
    kun = Min<blasint>(n - 1, ku);
    kb = klm + kun;
    kb1 = kb + 1;
    inca = kb1 * ldab;
    nr = 0;
    j1 = klm + 2;
    j2 = 1 - kun;
    for (i = 1; i <= minmn; ++i) {
      // Reduce i-th column and i-th row of matrix to bidiagonal form
      ml = klm + 1;
      mu = kun + 1;
      for (kk = 1; kk <= kb; ++kk) {
        j1 = j1 + kb;
        j2 = j2 + kb;
        // generate plane rotations to annihilate nonzero elements
        // which have been created below the band
        if (nr > 0)
          Largv(nr, AB.ptr(klu1, j1 - klm - 1), inca, WORK.ptr(j1), kb1,
                RWORK.ptr(j1), kb1);
        // apply plane rotations from the left
        for (l = 1; l <= kb; ++l) {
          if (j2 - klm + l - 1 > n) {
            nrt = nr - 1;
          } else {
            nrt = nr;
          }
          if (nrt > 0)
            Lartv(nrt, AB.ptr(klu1 - l, j1 - klm + l - 1), inca,
                  AB.ptr(klu1 - l + 1, j1 - klm + l - 1), inca, RWORK.ptr(j1),
                  WORK.ptr(j1), kb1);
        }
        if (ml > ml0) {
          if (ml <= m - i + 1) {
            // generate plane rotation to annihilate a(i+ml-1,i)
            // within the band, and apply rotation from the left
            Lartg(AB(ku + ml - 1, i), AB(ku + ml, i), RWORK.ptr(i + ml - 1),
                  WORK.ptr(i + ml - 1), &ra);
            AB(ku + ml - 1, i) = ra;
            if (i < n)
              Rot(Min<blasint>(ku + ml - 2, n - i), AB.ptr(ku + ml - 2, i + 1),
                  ldab - 1, AB.ptr(ku + ml - 1, i + 1), ldab - 1,
                  RWORK(i + ml - 1), WORK(i + ml - 1));
          }
          nr = nr + 1;
          j1 = j1 - kb1;
        }
        if (wantq) {
          // accumulate product of plane rotations in Q
          for (j = j1; j <= j2; j += kb1) {
            Rot(m, Q.ptr(1, j - 1), 1, Q.ptr(1, j), 1, RWORK(j), Conj(WORK(j)));
          }
        }
        if (wantc) {
          // apply plane rotations to C
          for (j = j1; j <= j2; j += kb1) {
            Rot(ncc, C.ptr(j - 1, 1), ldc, C.ptr(j, 1), ldc, RWORK(j), WORK(j));
          }
        }
        if (j2 + kun > n) {
          // adjust J2 to keep within the bounds of the matrix
          nr = nr - 1;
          j2 = j2 - kb1;
        }
        for (j = j1; j <= j2; j += kb1) {
          // create nonzero element a(j-1,j+ku) above the band
          // and store it in WORK(n+1:2*n)
          WORK(j + kun) = WORK(j) * AB(1, j + kun);
          AB(1, j + kun) = RWORK(j) * AB(1, j + kun);
        }
        // generate plane rotations to annihilate nonzero elements
        // which have been generated above the band
        if (nr > 0)
          Largv(nr, AB.ptr(1, j1 + kun - 1), inca, WORK.ptr(j1 + kun), kb1,
                RWORK.ptr(j1 + kun), kb1);
        // apply plane rotations from the right
        for (l = 1; l <= kb; ++l) {
          if (j2 + l - 1 > m) {
            nrt = nr - 1;
          } else {
            nrt = nr;
          }
          if (nrt > 0)
            Lartv(nrt, AB.ptr(l + 1, j1 + kun - 1), inca, AB.ptr(l, j1 + kun),
                  inca, RWORK.ptr(j1 + kun), WORK.ptr(j1 + kun), kb1);
        }
        if (ml == ml0 && mu > mu0) {
          if (mu <= n - i + 1) {
            // generate plane rotation to annihilate a(i,i+mu-1)
            // within the band, and apply rotation from the right
            Lartg(AB(ku - mu + 3, i + mu - 2), AB(ku - mu + 2, i + mu - 1),
                  RWORK.ptr(i + mu - 1), WORK.ptr(i + mu - 1), &ra);
            AB(ku - mu + 3, i + mu - 2) = ra;
            Rot(Min<blasint>(kl + mu - 2, m - i),
                AB.ptr(ku - mu + 4, i + mu - 2), 1,
                AB.ptr(ku - mu + 3, i + mu - 1), 1, RWORK(i + mu - 1),
                WORK(i + mu - 1));
          }
          nr = nr + 1;
          j1 = j1 - kb1;
        }
        if (wantpt) {
          // accumulate product of plane rotations in P**H
          for (j = j1; j <= j2; j += kb1) {
            Rot(n, PT.ptr(j + kun - 1, 1), ldpt, PT.ptr(j + kun, 1), ldpt,
                RWORK(j + kun), Conj(WORK(j + kun)));
          }
        }
        if (j2 + kb > m) {
          // adjust J2 to keep within the bounds of the matrix
          nr = nr - 1;
          j2 = j2 - kb1;
        }
        for (j = j1; j <= j2; j += kb1) {
          // create nonzero element a(j+kl+ku,j+ku-1) below the
          // band and store it in WORK(1:n)
          WORK(j + kb) = WORK(j + kun) * AB(klu1, j + kun);
          AB(klu1, j + kun) = RWORK(j + kun) * AB(klu1, j + kun);
        }
        if (ml > ml0) {
          ml = ml - 1;
        } else {
          mu = mu - 1;
        }
      }
    }
  }
  if constexpr (IsComplex<T>::value) {
    if (ku == 0 && kl > 0) {
      // A has been reduced to complex lower bidiagonal form
      // Transform lower bidiagonal form to upper bidiagonal by applying
      // plane rotations from the left, overwriting superdiagonal
      // elements on subdiagonal elements
      for (i = 1; i <= Min<blasint>(m - 1, n); ++i) {
        Lartg(AB(1, i), AB(2, i), &rc, &rs, &ra);
        AB(1, i) = ra;
        if (i < n) {
          AB(2, i) = rs * AB(1, i + 1);
          AB(1, i + 1) = rc * AB(1, i + 1);
        }
        if (wantq) Rot(m, Q.ptr(1, i), 1, Q.ptr(1, i + 1), 1, rc, Conj(rs));
        if (wantc) Rot(ncc, C.ptr(i, 1), ldc, C.ptr(i + 1, 1), ldc, rc, rs);
      }
    } else {
      // A has been reduced to complex upper bidiagonal form or is
      // diagonal
      if (ku > 0 && m < n) {
        // Annihilate a(m,m+1) by applying plane rotations from the
        // right
        rb = AB(ku, m + 1);
        for (i = m; i >= 1; --i) {
          Lartg(AB(ku + 1, i), rb, &rc, &rs, &ra);
          AB(ku + 1, i) = ra;
          if (i > 1) {
            rb = -Conj(rs) * AB(ku, i);
            AB(ku, i) = rc * AB(ku, i);
          }
          if (wantpt)
            Rot(n, PT.ptr(i, 1), ldpt, PT.ptr(m + 1, 1), ldpt, rc, Conj(rs));
        }
      }
    }
    // Make diagonal and superdiagonal elements real, storing them in D
    // and E
    t = AB(ku + 1, 1);
    for (i = 1; i <= minmn; ++i) {
      abst = std::abs(t);
      D(i) = abst;
      if (abst != zero) {
        t = t / abst;
      } else {
        t = cone;
      }
      if (wantq) Scal(m, t, Q.ptr(1, i), 1);
      if (wantc) Scal(ncc, Conj(t), C.ptr(i, 1), ldc);
      if (i < minmn) {
        if (ku == 0 && kl == 0) {
          E(i) = zero;
          t = AB(1, i + 1);
        } else {
          if (ku == 0) {
            t = AB(2, i) * Conj(t);
          } else {
            t = AB(ku, i + 1) * Conj(t);
          }
          abst = std::abs(t);
          E(i) = abst;
          if (abst != zero) {
            t = t / abst;
          } else {
            t = cone;
          }
          if (wantpt) Scal(n, t, PT.ptr(i + 1, 1), ldpt);
          t = AB(ku + 1, i + 1) * Conj(t);
        }
      }
    }
  } else {
    if (ku == 0 && kl > 0) {
      // A has been reduced to lower bidiagonal form
      // Transform lower bidiagonal form to upper bidiagonal by applying
      // plane rotations from the left, storing diagonal elements in D
      // and off-diagonal elements in E
      for (i = 1; i <= Min<blasint>(m - 1, n); ++i) {
        Lartg(AB(1, i), AB(2, i), &rc, &rs, &ra);
        D(i) = ra;
        if (i < n) {
          E(i) = rs * AB(1, i + 1);
          AB(1, i + 1) = rc * AB(1, i + 1);
        }
        if (wantq) Rot(m, Q.ptr(1, i), 1, Q.ptr(1, i + 1), 1, rc, rs);
        if (wantc) Rot(ncc, C.ptr(i, 1), ldc, C.ptr(i + 1, 1), ldc, rc, rs);
      }
      if (m <= n) D(m) = AB(1, m);
    } else if (ku > 0) {
      // A has been reduced to upper bidiagonal form
      if (m < n) {
        // Annihilate a(m,m+1) by applying plane rotations from the
        // right, storing diagonal elements in D and off-diagonal
        // elements in E
        rb = AB(ku, m + 1);
        for (i = m; i >= 1; --i) {
          Lartg(AB(ku + 1, i), rb, &rc, &rs, &ra);
          D(i) = ra;
          if (i > 1) {
            rb = -rs * AB(ku, i);
            E(i - 1) = rc * AB(ku, i);
          }
          if (wantpt)
            Rot(n, PT.ptr(i, 1), ldpt, PT.ptr(m + 1, 1), ldpt, rc, rs);
        }
      } else {
        // Copy off-diagonal elements to E and diagonal elements to D
        for (i = 1; i <= minmn - 1; ++i) {
          E(i) = AB(ku, i + 1);
        }
        for (i = 1; i <= minmn; ++i) {
          D(i) = AB(ku + 1, i);
        }
      }
    } else {
      // A is diagonal. Set elements of E to zero and copy diagonal
      // elements to D.
      for (i = 1; i <= minmn - 1; ++i) {
        E(i) = zero;
      }
      for (i = 1; i <= minmn; ++i) {
        D(i) = AB(1, i);
      }
    }
  }
  return info;
}

#define HWYBLAS_LAPACK_INSTANTIATE(T)                                          \
  template void Largv<T>(blasint, T*, blasint, T*, blasint, RealT<T>*,         \
                         blasint);                                             \
  template void Lartv<T>(blasint, T*, blasint, T*, blasint, const RealT<T>*,   \
                         const T*, blasint);                                   \
  template blasint Gbbrd<T>(char, blasint, blasint, blasint, blasint, blasint, \
                            T*, blasint, RealT<T>*, RealT<T>*, T*, blasint,    \
                            T*, blasint, T*, blasint, T*, RealT<T>*);
HWYBLAS_LAPACK_FOR_EACH_TYPE(HWYBLAS_LAPACK_INSTANTIATE)
#undef HWYBLAS_LAPACK_INSTANTIATE

}  // namespace lapack
}  // namespace hwyblas

using hwyblas::c32;
using hwyblas::c64;
using hwyblas::lapack::As;
namespace lapack = hwyblas::lapack;

extern "C" {

HWYBLAS_API void slargv_(const hwyblas_int* n, float* x,
                         const hwyblas_int* incx, float* y,
                         const hwyblas_int* incy, float* c,
                         const hwyblas_int* incc) {
  lapack::Largv<float>(*n, x, *incx, y, *incy, c, *incc);
}

HWYBLAS_API void slartv_(const hwyblas_int* n, float* x,
                         const hwyblas_int* incx, float* y,
                         const hwyblas_int* incy, const float* c,
                         const float* s, const hwyblas_int* incc) {
  lapack::Lartv<float>(*n, x, *incx, y, *incy, c, s, *incc);
}

HWYBLAS_API void sgbbrd_(const char* vect, const hwyblas_int* m,
                         const hwyblas_int* n, const hwyblas_int* ncc,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         float* ab, const hwyblas_int* ldab, float* d, float* e,
                         float* q, const hwyblas_int* ldq, float* pt,
                         const hwyblas_int* ldpt, float* c,
                         const hwyblas_int* ldc, float* work, hwyblas_int* info,
                         size_t /*vect_len*/) {
  *info = lapack::Gbbrd<float>(*vect, *m, *n, *ncc, *kl, *ku, ab, *ldab, d, e,
                               q, *ldq, pt, *ldpt, c, *ldc, work, nullptr);
}

HWYBLAS_API void dlargv_(const hwyblas_int* n, double* x,
                         const hwyblas_int* incx, double* y,
                         const hwyblas_int* incy, double* c,
                         const hwyblas_int* incc) {
  lapack::Largv<double>(*n, x, *incx, y, *incy, c, *incc);
}

HWYBLAS_API void dlartv_(const hwyblas_int* n, double* x,
                         const hwyblas_int* incx, double* y,
                         const hwyblas_int* incy, const double* c,
                         const double* s, const hwyblas_int* incc) {
  lapack::Lartv<double>(*n, x, *incx, y, *incy, c, s, *incc);
}

HWYBLAS_API void dgbbrd_(const char* vect, const hwyblas_int* m,
                         const hwyblas_int* n, const hwyblas_int* ncc,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         double* ab, const hwyblas_int* ldab, double* d,
                         double* e, double* q, const hwyblas_int* ldq,
                         double* pt, const hwyblas_int* ldpt, double* c,
                         const hwyblas_int* ldc, double* work,
                         hwyblas_int* info, size_t /*vect_len*/) {
  *info = lapack::Gbbrd<double>(*vect, *m, *n, *ncc, *kl, *ku, ab, *ldab, d, e,
                                q, *ldq, pt, *ldpt, c, *ldc, work, nullptr);
}

HWYBLAS_API void clargv_(const hwyblas_int* n, float* x,
                         const hwyblas_int* incx, float* y,
                         const hwyblas_int* incy, float* c,
                         const hwyblas_int* incc) {
  lapack::Largv<c32>(*n, As<c32>(x), *incx, As<c32>(y), *incy, c, *incc);
}

HWYBLAS_API void clartv_(const hwyblas_int* n, float* x,
                         const hwyblas_int* incx, float* y,
                         const hwyblas_int* incy, const float* c,
                         const float* s, const hwyblas_int* incc) {
  lapack::Lartv<c32>(*n, As<c32>(x), *incx, As<c32>(y), *incy, c,
                     As<c32>(const_cast<float*>(s)), *incc);
}

HWYBLAS_API void cgbbrd_(const char* vect, const hwyblas_int* m,
                         const hwyblas_int* n, const hwyblas_int* ncc,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         float* ab, const hwyblas_int* ldab, float* d, float* e,
                         float* q, const hwyblas_int* ldq, float* pt,
                         const hwyblas_int* ldpt, float* c,
                         const hwyblas_int* ldc, float* work, float* rwork,
                         hwyblas_int* info, size_t /*vect_len*/) {
  *info = lapack::Gbbrd<c32>(*vect, *m, *n, *ncc, *kl, *ku, As<c32>(ab), *ldab,
                             d, e, As<c32>(q), *ldq, As<c32>(pt), *ldpt,
                             As<c32>(c), *ldc, As<c32>(work), rwork);
}

HWYBLAS_API void zlargv_(const hwyblas_int* n, double* x,
                         const hwyblas_int* incx, double* y,
                         const hwyblas_int* incy, double* c,
                         const hwyblas_int* incc) {
  lapack::Largv<c64>(*n, As<c64>(x), *incx, As<c64>(y), *incy, c, *incc);
}

HWYBLAS_API void zlartv_(const hwyblas_int* n, double* x,
                         const hwyblas_int* incx, double* y,
                         const hwyblas_int* incy, const double* c,
                         const double* s, const hwyblas_int* incc) {
  lapack::Lartv<c64>(*n, As<c64>(x), *incx, As<c64>(y), *incy, c,
                     As<c64>(const_cast<double*>(s)), *incc);
}

HWYBLAS_API void zgbbrd_(const char* vect, const hwyblas_int* m,
                         const hwyblas_int* n, const hwyblas_int* ncc,
                         const hwyblas_int* kl, const hwyblas_int* ku,
                         double* ab, const hwyblas_int* ldab, double* d,
                         double* e, double* q, const hwyblas_int* ldq,
                         double* pt, const hwyblas_int* ldpt, double* c,
                         const hwyblas_int* ldc, double* work, double* rwork,
                         hwyblas_int* info, size_t /*vect_len*/) {
  *info = lapack::Gbbrd<c64>(*vect, *m, *n, *ncc, *kl, *ku, As<c64>(ab), *ldab,
                             d, e, As<c64>(q), *ldq, As<c64>(pt), *ldpt,
                             As<c64>(c), *ldc, As<c64>(work), rwork);
}

}  // extern "C"
