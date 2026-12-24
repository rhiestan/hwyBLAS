// compare_reference: the band, tridiagonal and packed routines. Included by
// compare_reference.cc. Real results are compared bitwise; of the complex
// ones the solutions and condition numbers with a tolerance (the error
// bounds are rounding errors themselves and are only counted).
//
// Expected mismatches, all complex: xTBCON, xPBCON (lower triangle), where
// the reference's cLATBS/zLATBS leaves out an element (doc/deviations.md;
// they vanish with a reference that has JLEN.GT.0 there), and xGBSVX (the
// pivot growth), cSPTRI on matrices singular to working precision.
//
// Copyright (c) 2026, Roman Hiestand. BSD 3-Clause License.

// Calls a Fortran routine; its type follows from the arguments (pointers,
// and the lengths of the character arguments at the end).
template <typename T, typename... A>
void Fortran(const BlasLibrary& lib, const char* name, A... a) {
  using F = void (*)(A...);
  lib.Get<F>((std::string(Prefix<T>()) + name).c_str())(a...);
}

// The same for the norms, which return a value.
template <typename T, typename... A>
Real<T> FortranNorm(const BlasLibrary& lib, const char* name, A... a) {
  using F = Real<T> (*)(A...);
  return lib.Get<F>((std::string(Prefix<T>()) + name).c_str())(a...);
}

// WORK and, after it, IWORK (real) or RWORK (complex).
template <typename T, typename Call>
void WithAux(I n, const Call& call) {
  std::vector<T> work(4 * std::max<I>(n, 1));
  if constexpr (kComplex<T>) {
    std::vector<Real<T>> aux(2 * std::max<I>(n, 1));
    call(work.data(), aux.data());
  } else {
    std::vector<I> aux(std::max<I>(n, 1));
    call(work.data(), aux.data());
  }
}

template <typename T>
std::vector<T> Packed(const std::vector<T>& a, I n, char uplo) {
  std::vector<T> ap;
  for (I j = 0; j < n; ++j) {
    for (I i = uplo == 'U' ? 0 : j; i < (uplo == 'U' ? j + 1 : n); ++i) {
      ap.push_back(a[i + static_cast<size_t>(j) * n]);
    }
  }
  ap.resize(std::max<size_t>(ap.size(), 1));
  return ap;
}

// The stored triangle of a symmetric band matrix with KD off-diagonals.
template <typename T>
std::vector<T> SymBand(const std::vector<T>& a, I n, I kd, char uplo) {
  const I ld = kd + 1;
  std::vector<T> ab(static_cast<size_t>(ld) * std::max<I>(n, 1), T(0));
  for (I j = 0; j < n; ++j) {
    for (I i = std::max<I>(0, j - kd); i < std::min<I>(n, j + kd + 1); ++i) {
      if (uplo == 'U' ? i > j : i < j) continue;
      ab[(uplo == 'U' ? kd + i - j : i - j) + static_cast<size_t>(j) * ld] =
          a[i + static_cast<size_t>(j) * n];
    }
  }
  return ab;
}

// D * A * D with widely varying D (equilibration has work to do).
template <typename T>
void BadScaling(std::vector<T>& a, I n) {
  for (I j = 0; j < n; ++j) {
    for (I i = 0; i < n; ++i) {
      a[i + static_cast<size_t>(j) * n] *=
          static_cast<Real<T>>(std::ldexp(1.0, -3 * ((i % 5) + (j % 5))));
    }
  }
}

template <typename T>
struct Solved {
  Result r;
  std::vector<Real<T>> ferr, berr;
  Real<T> rcond = -1;
  I info = 0;
  explicit Solved(I nrhs) : ferr(nrhs, -1), berr(nrhs, -1) {}
  Result Done(const std::vector<T>& x) {
    AddInt(r, "info", info);
    Add(r, "rcond", Kind::kValues, &rcond, 1);
    // X is not set when the matrix is singular.
    if (info == 0) {
      Add(r, "x", Kind::kValues, x);
      Add(r, "ferr", Kind::kOther, ferr);
      Add(r, "berr", Kind::kOther, berr);
    }
    return r;
  }
};

template <typename T>
void RunGeneralStorage(const BlasLibrary& hwy, const BlasLibrary& ref, I n,
                       int kind, const std::vector<T>& b, I nrhs) {
  using R = Real<T>;
  const size_t len = 1;
  const I ld = std::max<I>(n, 1);
  char what[96];
  const I bands[][2] = {{0, 0}, {1, 1}, {n / 4 + 1, n / 3}, {n / 2, 2}};
  for (const auto& band : bands) {
    const I kl = band[0], ku = band[1];
    const I ldab = kl + ku + 1, ldafb = 2 * kl + ku + 1;
    std::vector<T> full = TestMatrix<T>(kind, n, n);
    if (kind == 2) BadScaling(full, n);
    const std::vector<T> ab = BandOf(full, n, n, kl, ku, ku, ldab);
    for (const char norm : {'M', '1', 'I', 'F'}) {
      snprintf(what, sizeof(what), "n=%d kl=%d ku=%d norm=%c", int(n), int(kl),
               int(ku), norm);
      Case<T>(hwy, ref, "langb", what, n, [&](const BlasLibrary& lib, I) {
        std::vector<R> work(ld);
        const R v = FortranNorm<T>(lib, "langb_", &norm, &n, &kl, &ku,
                                   ab.data(), &ldab, work.data(), len);
        Result r;
        Add(r, "norm", Kind::kValues, &v, 1);
        return r;
      });
    }
    snprintf(what, sizeof(what), "n=%d kl=%d ku=%d kind=%d", int(n), int(kl),
             int(ku), kind);
    Case<T>(hwy, ref, "gbequ", what, n, [&](const BlasLibrary& lib, I) {
      std::vector<R> r_(ld, -1), c_(ld, -1);
      R rowcnd = -1, colcnd = -1, amax = -1;
      I info = 0;
      Fortran<T>(lib, "gbequ_", &n, &n, &kl, &ku, ab.data(), &ldab, r_.data(),
                 c_.data(), &rowcnd, &colcnd, &amax, &info);
      std::vector<T> scaled = ab;
      char equed = '?';
      if (info == 0) {
        Fortran<T>(lib, "laqgb_", &n, &n, &kl, &ku, scaled.data(), &ldab,
                   r_.data(), c_.data(), &rowcnd, &colcnd, &amax, &equed, len);
      }
      Result r;
      AddInt(r, "info", info);
      AddInt(r, "equed", equed);
      if (info == 0) {
        Add(r, "r", Kind::kValues, r_);
        Add(r, "c", Kind::kValues, c_);
        Add(r, "ab", Kind::kOther, scaled);
      }
      return r;
    });
    for (const char fact : {'N', 'E'}) {
      for (const char trans : {'N', 'T', 'C'}) {
        snprintf(what, sizeof(what),
                 "n=%d kl=%d ku=%d kind=%d fact=%c trans=%c", int(n), int(kl),
                 int(ku), kind, fact, trans);
        Case<T>(hwy, ref, "gbsvx", what, n, [&](const BlasLibrary& lib, I) {
          Solved<T> s(nrhs);
          std::vector<T> a = ab, rhs = b, x(Size(n, nrhs));
          std::vector<T> afb(static_cast<size_t>(ldafb) * ld);
          std::vector<I> ipiv(ld);
          std::vector<R> r_(ld, 1), c_(ld, 1);
          char equed = 'N';
          R rpivot = -1;
          WithAux<T>(3 * ld, [&](T* work, auto* aux) {
            Fortran<T>(lib, "gbsvx_", &fact, &trans, &n, &kl, &ku, &nrhs,
                       a.data(), &ldab, afb.data(), &ldafb, ipiv.data(), &equed,
                       r_.data(), c_.data(), rhs.data(), &ld, x.data(), &ld,
                       &s.rcond, s.ferr.data(), s.berr.data(), work, aux,
                       &s.info, len, len, len);
            if constexpr (kComplex<T>) {
              rpivot = aux[0];
            } else {
              rpivot = work[0];
            }
          });
          if (getenv("DUMP_RPIVOT") && kind == 2 && n == 200) {
            fprintf(stderr, "rpivot %g rwork %d\n", double(rpivot), int(kl));
          }
          AddInt(s.r, "equed", equed);
          Add(s.r, "rpivot", Kind::kValues, &rpivot, 1);
          Add(s.r, "b", Kind::kOther, rhs);
          Add(s.r, "afb", Kind::kOther, afb);
          Add(s.r, "ipiv", Kind::kInteger, ipiv);
          return s.Done(x);
        });
      }
    }
    // The band bidiagonal reduction, with all options.
    for (const char vect : {'N', 'Q', 'P', 'B'}) {
      for (const I m : {n, n + 3, std::max<I>(n - 3, 0)}) {
        snprintf(what, sizeof(what), "m=%d n=%d kl=%d ku=%d vect=%c", int(m),
                 int(n), int(kl), int(ku), vect);
        const std::vector<T> g =
            BandOf(TestMatrix<T>(kind, m, n), m, n, kl, ku, ku, ldab);
        const std::vector<T> cc = TestMatrix<T>(0, std::max<I>(m, 1), 2);
        Case<T>(hwy, ref, "gbbrd", what, n, [&](const BlasLibrary& lib, I) {
          const I mn = std::max<I>({m, n, 1}), ncc = 2;
          const I ldq = std::max<I>(m, 1), ldc = ldq;
          std::vector<T> a = g, q(Size(m, m)), pt(Size(n, n));
          std::vector<T> c = cc;
          std::vector<R> d(mn, 0), e(mn, 0);
          I info = 0;
          std::vector<T> work(2 * mn);
          if constexpr (kComplex<T>) {
            std::vector<R> rwork(mn);
            Fortran<T>(lib, "gbbrd_", &vect, &m, &n, &ncc, &kl, &ku, a.data(),
                       &ldab, d.data(), e.data(), q.data(), &ldq, pt.data(),
                       &ld, c.data(), &ldc, work.data(), rwork.data(), &info,
                       len);
          } else {
            Fortran<T>(lib, "gbbrd_", &vect, &m, &n, &ncc, &kl, &ku, a.data(),
                       &ldab, d.data(), e.data(), q.data(), &ldq, pt.data(),
                       &ld, c.data(), &ldc, work.data(), &info, len);
          }
          Result r;
          AddInt(r, "info", info);
          // D and E themselves are sensitive to rounding (complex); the
          // singular values of the bidiagonal matrix are not.
          Add(r, "d", kComplex<T> ? Kind::kOther : Kind::kValues, d);
          Add(r, "e", kComplex<T> ? Kind::kOther : Kind::kValues, e);
          const I k = std::min(m, n);
          std::vector<R> sv = d, se = e, sw(4 * mn);
          I info2 = 0;
          Fortran<R>(lib, "lasq1_", &k, sv.data(), se.data(), sw.data(),
                     &info2);
          Add(r, "singular values", Kind::kValues, sv);
          Add(r, "q", Kind::kOther, q);
          Add(r, "pt", Kind::kOther, pt);
          Add(r, "c", Kind::kOther, c);
          return r;
        });
      }
    }
  }

  // Tridiagonal matrices.
  const std::vector<T> dl = TestMatrix<T>(kind, ld, 1);
  std::vector<T> d = TestMatrix<T>(kind, ld, 1);
  const std::vector<T> du = TestMatrix<T>(kind, ld, 1);
  for (const char norm : {'M', '1', 'I', 'F'}) {
    snprintf(what, sizeof(what), "n=%d kind=%d norm=%c", int(n), kind, norm);
    Case<T>(hwy, ref, "langt", what, n, [&](const BlasLibrary& lib, I) {
      const R v = FortranNorm<T>(lib, "langt_", &norm, &n, dl.data(), d.data(),
                                 du.data(), len);
      Result r;
      Add(r, "norm", Kind::kValues, &v, 1);
      return r;
    });
  }
  for (const char trans : {'N', 'T', 'C'}) {
    for (const R alpha : {R(1), R(-1), R(0)}) {
      for (const R beta : {R(1), R(-1), R(0)}) {
        snprintf(what, sizeof(what), "n=%d trans=%c alpha=%g beta=%g", int(n),
                 trans, double(alpha), double(beta));
        const std::vector<T> y0 = TestMatrix<T>(0, ld, nrhs);
        Case<T>(hwy, ref, "lagtm", what, n, [&](const BlasLibrary& lib, I) {
          std::vector<T> y = y0;
          Fortran<T>(lib, "lagtm_", &trans, &n, &nrhs, &alpha, dl.data(),
                     d.data(), du.data(), b.data(), &ld, &beta, y.data(), &ld,
                     len);
          Result r;
          Add(r, "b", Kind::kRounded, y);
          return r;
        });
      }
    }
    for (const char fact : {'N', 'F'}) {
      snprintf(what, sizeof(what), "n=%d kind=%d fact=%c trans=%c", int(n),
               kind, fact, trans);
      Case<T>(hwy, ref, "gtsvx", what, n, [&](const BlasLibrary& lib, I) {
        Solved<T> s(nrhs);
        std::vector<T> dlf = dl, df = d, duf = du, du2(ld), x(Size(n, nrhs));
        std::vector<I> ipiv(ld);
        if (fact == 'F') {
          I info = 0;
          Fortran<T>(lib, "gttrf_", &n, dlf.data(), df.data(), duf.data(),
                     du2.data(), ipiv.data(), &info);
        }
        WithAux<T>(3 * ld, [&](T* work, auto* aux) {
          Fortran<T>(lib, "gtsvx_", &fact, &trans, &n, &nrhs, dl.data(),
                     d.data(), du.data(), dlf.data(), df.data(), duf.data(),
                     du2.data(), ipiv.data(), b.data(), &ld, x.data(), &ld,
                     &s.rcond, s.ferr.data(), s.berr.data(), work, aux, &s.info,
                     len, len);
        });
        Add(s.r, "df", Kind::kOther, df);
        Add(s.r, "du2", Kind::kOther, du2);
        Add(s.r, "ipiv", Kind::kInteger, ipiv);
        return s.Done(x);
      });
    }
  }

  // Positive definite tridiagonal matrices.
  std::vector<R> pd(ld);
  for (I i = 0; i < ld; ++i) pd[i] = std::abs(d[i]) + R(2);
  for (const char norm : {'M', '1', 'I', 'F'}) {
    snprintf(what, sizeof(what), "n=%d kind=%d norm=%c", int(n), kind, norm);
    Case<T>(hwy, ref, kComplex<T> ? "lanht" : "lanst", what, n,
            [&](const BlasLibrary& lib, I) {
              const R v = FortranNorm<T>(lib, kComplex<T> ? "lanht_" : "lanst_",
                                         &norm, &n, pd.data(), du.data(), len);
              Result r;
              Add(r, "norm", Kind::kValues, &v, 1);
              return r;
            });
  }
  for (const char uplo : {'U', 'L'}) {
    if (!kComplex<T> && uplo == 'L') continue;
    for (const char fact : {'N', 'F'}) {
      snprintf(what, sizeof(what), "n=%d kind=%d fact=%c uplo=%c", int(n), kind,
               fact, uplo);
      // xPTSVX, and xPTRFS with either triangle for complex matrices.
      Case<T>(hwy, ref, "ptsvx", what, n, [&](const BlasLibrary& lib, I) {
        Solved<T> s(nrhs);
        std::vector<R> df = pd;
        std::vector<T> ef = du, x(Size(n, nrhs));
        if (fact == 'F') {
          I info = 0;
          Fortran<T>(lib, "pttrf_", &n, df.data(), ef.data(), &info);
        }
        std::vector<T> work(2 * ld);
        std::vector<R> rwork(ld);
        if constexpr (kComplex<T>) {
          Fortran<T>(lib, "ptsvx_", &fact, &n, &nrhs, pd.data(), du.data(),
                     df.data(), ef.data(), b.data(), &ld, x.data(), &ld,
                     &s.rcond, s.ferr.data(), s.berr.data(), work.data(),
                     rwork.data(), &s.info, len);
          if (s.info == 0) {
            Fortran<T>(lib, "ptrfs_", &uplo, &n, &nrhs, pd.data(), du.data(),
                       df.data(), ef.data(), b.data(), &ld, x.data(), &ld,
                       s.ferr.data(), s.berr.data(), work.data(), rwork.data(),
                       &s.info, len);
          }
        } else {
          Fortran<T>(lib, "ptsvx_", &fact, &n, &nrhs, pd.data(), du.data(),
                     df.data(), ef.data(), b.data(), &ld, x.data(), &ld,
                     &s.rcond, s.ferr.data(), s.berr.data(), work.data(),
                     &s.info, len);
        }
        Add(s.r, "df", Kind::kOther, df);
        Add(s.r, "ef", Kind::kOther, ef);
        return s.Done(x);
      });
    }
  }
}

// Positive definite band and packed, triangular band matrices.
template <typename T>
void RunDefiniteStorage(const BlasLibrary& hwy, const BlasLibrary& ref, I n,
                        int kind, const std::vector<T>& b, I nrhs) {
  using R = Real<T>;
  const size_t len = 1;
  const I ld = std::max<I>(n, 1);
  char what[96];
  std::vector<T> h = Hermitian<T>(n);
  for (I i = 0; i < n; ++i) h[i + static_cast<size_t>(i) * n] = T(R(n + 2));
  if (kind == 2) BadScaling(h, n);
  for (const char uplo : {'U', 'L'}) {
    for (const I kd : {I(0), I(1), n / 3 + 1}) {
      const I ldab = kd + 1;
      const std::vector<T> ab = SymBand(h, n, kd, uplo);
      for (const char norm : {'M', '1', 'F'}) {
        snprintf(what, sizeof(what), "n=%d kd=%d uplo=%c norm=%c", int(n),
                 int(kd), uplo, norm);
        Case<T>(hwy, ref, "lansb", what, n, [&](const BlasLibrary& lib, I) {
          std::vector<R> work(ld);
          const R v = FortranNorm<T>(lib, "lansb_", &norm, &uplo, &n, &kd,
                                     ab.data(), &ldab, work.data(), len, len);
          Result r;
          Add(r, "norm", Kind::kValues, &v, 1);
          if constexpr (kComplex<T>) {
            const R w = FortranNorm<T>(lib, "lanhb_", &norm, &uplo, &n, &kd,
                                       ab.data(), &ldab, work.data(), len, len);
            Add(r, "hnorm", Kind::kValues, &w, 1);
          }
          return r;
        });
      }
      for (const char fact : {'N', 'E'}) {
        snprintf(what, sizeof(what), "n=%d kd=%d uplo=%c kind=%d fact=%c",
                 int(n), int(kd), uplo, kind, fact);
        Case<T>(hwy, ref, "pbsvx", what, n, [&](const BlasLibrary& lib, I) {
          Solved<T> s(nrhs);
          std::vector<T> a = ab, afb = ab, rhs = b, x(Size(n, nrhs));
          std::vector<R> sc(ld, 1);
          char equed = 'N';
          WithAux<T>(3 * ld, [&](T* work, auto* aux) {
            Fortran<T>(lib, "pbsvx_", &fact, &uplo, &n, &kd, &nrhs, a.data(),
                       &ldab, afb.data(), &ldab, &equed, sc.data(), rhs.data(),
                       &ld, x.data(), &ld, &s.rcond, s.ferr.data(),
                       s.berr.data(), work, aux, &s.info, len, len, len);
          });
          AddInt(s.r, "equed", equed);
          Add(s.r, "s", Kind::kValues, sc);
          Add(s.r, "b", Kind::kOther, rhs);
          Add(s.r, "afb", Kind::kOther, afb);
          return s.Done(x);
        });
      }
      for (const char diag : {'N', 'U'}) {
        for (const char norm : {'M', '1', 'I', 'F'}) {
          snprintf(what, sizeof(what), "n=%d kd=%d uplo=%c diag=%c norm=%c",
                   int(n), int(kd), uplo, diag, norm);
          Case<T>(hwy, ref, "lantb", what, n, [&](const BlasLibrary& lib, I) {
            std::vector<R> work(ld);
            const R v =
                FortranNorm<T>(lib, "lantb_", &norm, &uplo, &diag, &n, &kd,
                               ab.data(), &ldab, work.data(), len, len, len);
            Result r;
            Add(r, "norm", Kind::kValues, &v, 1);
            return r;
          });
        }
        for (const char norm : {'1', 'I'}) {
          snprintf(what, sizeof(what), "n=%d kd=%d uplo=%c diag=%c norm=%c",
                   int(n), int(kd), uplo, diag, norm);
          Case<T>(hwy, ref, "tbcon", what, n, [&](const BlasLibrary& lib, I) {
            R rcond = -1;
            I info = 0;
            WithAux<T>(3 * ld, [&](T* work, auto* aux) {
              Fortran<T>(lib, "tbcon_", &norm, &uplo, &diag, &n, &kd, ab.data(),
                         &ldab, &rcond, work, aux, &info, len, len, len);
            });
            if (getenv("DUMP_RCOND") && n == 200) {
              fprintf(stderr, "tbcon %s kd=%d %c%c%c rcond %g\n", Prefix<T>(),
                      int(kd), uplo, diag, norm, double(rcond));
            }
            Result r;
            AddInt(r, "info", info);
            Add(r, "rcond", Kind::kValues, &rcond, 1);
            return r;
          });
        }
        for (const char trans : {'N', 'T', 'C'}) {
          snprintf(what, sizeof(what), "n=%d kd=%d uplo=%c diag=%c trans=%c",
                   int(n), int(kd), uplo, diag, trans);
          Case<T>(hwy, ref, "tbrfs", what, n, [&](const BlasLibrary& lib, I) {
            Solved<T> s(nrhs);
            std::vector<T> x = b;
            Fortran<T>(lib, "tbtrs_", &uplo, &trans, &diag, &n, &kd, &nrhs,
                       ab.data(), &ldab, x.data(), &ld, &s.info, len, len, len);
            if (s.info == 0) {
              WithAux<T>(3 * ld, [&](T* work, auto* aux) {
                Fortran<T>(lib, "tbrfs_", &uplo, &trans, &diag, &n, &kd, &nrhs,
                           ab.data(), &ldab, b.data(), &ld, x.data(), &ld,
                           s.ferr.data(), s.berr.data(), work, aux, &s.info,
                           len, len, len);
              });
            }
            return s.Done(x);
          });
        }
      }
    }

    // Packed.
    const std::vector<T> ap = Packed(h, n, uplo);
    for (const char norm : {'M', '1', 'F'}) {
      snprintf(what, sizeof(what), "n=%d uplo=%c norm=%c", int(n), uplo, norm);
      Case<T>(hwy, ref, "lansp", what, n, [&](const BlasLibrary& lib, I) {
        std::vector<R> work(ld);
        const R v = FortranNorm<T>(lib, "lansp_", &norm, &uplo, &n, ap.data(),
                                   work.data(), len, len);
        Result r;
        Add(r, "norm", Kind::kValues, &v, 1);
        if constexpr (kComplex<T>) {
          const R w = FortranNorm<T>(lib, "lanhp_", &norm, &uplo, &n, ap.data(),
                                     work.data(), len, len);
          Add(r, "hnorm", Kind::kValues, &w, 1);
        }
        return r;
      });
    }
    for (const char fact : {'N', 'E'}) {
      snprintf(what, sizeof(what), "n=%d uplo=%c kind=%d fact=%c", int(n), uplo,
               kind, fact);
      Case<T>(hwy, ref, "ppsvx", what, n, [&](const BlasLibrary& lib, I) {
        Solved<T> s(nrhs);
        std::vector<T> a = ap, afp = ap, rhs = b, x(Size(n, nrhs));
        std::vector<R> sc(ld, 1);
        char equed = 'N';
        WithAux<T>(3 * ld, [&](T* work, auto* aux) {
          Fortran<T>(lib, "ppsvx_", &fact, &uplo, &n, &nrhs, a.data(),
                     afp.data(), &equed, sc.data(), rhs.data(), &ld, x.data(),
                     &ld, &s.rcond, s.ferr.data(), s.berr.data(), work, aux,
                     &s.info, len, len, len);
        });
        AddInt(s.r, "equed", equed);
        Add(s.r, "s", Kind::kValues, sc);
        Add(s.r, "afp", Kind::kOther, afp);
        return s.Done(x);
      });
    }
    snprintf(what, sizeof(what), "n=%d uplo=%c kind=%d", int(n), uplo, kind);
    Case<T>(hwy, ref, "pptri", what, n, [&](const BlasLibrary& lib, I) {
      std::vector<T> a = ap, x = b;
      I info = 0, info2 = 0;
      Fortran<T>(lib, "ppsv_", &uplo, &n, &nrhs, a.data(), x.data(), &ld, &info,
                 len);
      if (info == 0) {
        Fortran<T>(lib, "pptri_", &uplo, &n, a.data(), &info2, len);
      }
      Result r;
      AddInt(r, "info", info);
      AddInt(r, "info2", info2);
      Add(r, "x", Kind::kValues, x);
      Add(r, "inv", Kind::kOther, a);
      return r;
    });
  }
}

// Symmetric (and complex Hermitian) indefinite and triangular packed.
template <typename T>
void RunPackedStorage(const BlasLibrary& hwy, const BlasLibrary& ref, I n,
                      int kind, const std::vector<T>& b, I nrhs) {
  using R = Real<T>;
  const size_t len = 1;
  const I ld = std::max<I>(n, 1);
  char what[96];
  for (const bool hermitian : {false, true}) {
    if (hermitian && !kComplex<T>) continue;
    const std::string p = hermitian ? "hp" : "sp";
    std::vector<T> full = TestMatrix<T>(kind, n, n);
    for (I j = 0; j < n; ++j) {
      for (I i = 0; i <= j; ++i) {
        T& upper = full[i + static_cast<size_t>(j) * n];
        if (hermitian && i == j) upper = T(std::real(upper));
        full[j + static_cast<size_t>(i) * n] = hermitian ? Conj(upper) : upper;
      }
    }
    if (kind == 2) BadScaling(full, n);
    for (const char uplo : {'U', 'L'}) {
      const std::vector<T> ap = Packed(full, n, uplo);
      for (const char fact : {'N', 'F'}) {
        snprintf(what, sizeof(what), "n=%d uplo=%c kind=%d fact=%c", int(n),
                 uplo, kind, fact);
        Case<T>(hwy, ref, p + "svx", what, n, [&](const BlasLibrary& lib, I) {
          Solved<T> s(nrhs);
          std::vector<T> afp = ap, x(Size(n, nrhs));
          std::vector<I> ipiv(ld);
          if (fact == 'F') {
            I info = 0;
            Fortran<T>(lib, (p + "trf_").c_str(), &uplo, &n, afp.data(),
                       ipiv.data(), &info, len);
          }
          WithAux<T>(3 * ld, [&](T* work, auto* aux) {
            Fortran<T>(lib, (p + "svx_").c_str(), &fact, &uplo, &n, &nrhs,
                       ap.data(), afp.data(), ipiv.data(), b.data(), &ld,
                       x.data(), &ld, &s.rcond, s.ferr.data(), s.berr.data(),
                       work, aux, &s.info, len, len);
          });
          Add(s.r, "afp", Kind::kOther, afp);
          Add(s.r, "ipiv", Kind::kInteger, ipiv);
          return s.Done(x);
        });
      }
      snprintf(what, sizeof(what), "n=%d uplo=%c kind=%d", int(n), uplo, kind);
      Case<T>(hwy, ref, p + "tri", what, n, [&](const BlasLibrary& lib, I) {
        std::vector<T> a = ap, x = b, work(ld);
        std::vector<I> ipiv(ld);
        I info = 0, info2 = 0;
        Fortran<T>(lib, (p + "sv_").c_str(), &uplo, &n, &nrhs, a.data(),
                   ipiv.data(), x.data(), &ld, &info, len);
        if (info == 0) {
          Fortran<T>(lib, (p + "tri_").c_str(), &uplo, &n, a.data(),
                     ipiv.data(), work.data(), &info2, len);
        }
        Result r;
        AddInt(r, "info", info);
        AddInt(r, "info2", info2);
        Add(r, "ipiv", Kind::kInteger, ipiv);
        if (info == 0) Add(r, "x", Kind::kValues, x);
        Add(r, "inv", Kind::kOther, a);
        return r;
      });
    }
  }

  if constexpr (kComplex<T>) {
    for (const char uplo : {'U', 'L'}) {
      for (const I inc : {I(1), I(-2)}) {
        const std::vector<T> ap = Packed(TestMatrix<T>(kind, n, n), n, uplo);
        const std::vector<T> x = TestMatrix<T>(0, 2 * ld, 1);
        const std::vector<T> y0 = TestMatrix<T>(0, 2 * ld, 1);
        for (const T alpha : {T(1), T(R(0.5), R(-2)), T(0)}) {
          snprintf(what, sizeof(what), "n=%d uplo=%c inc=%d alpha=%g", int(n),
                   uplo, int(inc), double(std::real(alpha)));
          Case<T>(hwy, ref, "spr", what, n, [&](const BlasLibrary& lib, I) {
            std::vector<T> a = ap, y = y0;
            const T beta = alpha;
            Fortran<T>(lib, "spmv_", &uplo, &n, &alpha, ap.data(), x.data(),
                       &inc, &beta, y.data(), &inc, len);
            Fortran<T>(lib, "spr_", &uplo, &n, &alpha, x.data(), &inc, a.data(),
                       len);
            Result r;
            Add(r, "y", Kind::kValues, y);
            Add(r, "ap", Kind::kValues, a);
            return r;
          });
        }
      }
    }
  }

  // Triangular packed matrices: well conditioned, and with a tiny or graded
  // diagonal, so that xLATPS has to scale.
  for (const char uplo : {'U', 'L'}) {
    for (int form = 0; form < 3; ++form) {
      std::vector<T> full = TestMatrix<T>(kind, n, n);
      for (I i = 0; i < n; ++i) {
        T& v = full[i + static_cast<size_t>(i) * n];
        if (form == 0) v = v + T(R(n));
        if (form == 1) {
          v *= std::numeric_limits<R>::min() /
               std::numeric_limits<R>::epsilon() * R(1 << 20);
        }
        if (form == 2) v *= static_cast<R>(std::ldexp(1.0, -(i % 30)));
      }
      const std::vector<T> ap = Packed(full, n, uplo);
      for (const char diag : {'N', 'U'}) {
        for (const char norm : {'M', '1', 'I', 'F'}) {
          snprintf(what, sizeof(what), "n=%d uplo=%c diag=%c norm=%c form=%d",
                   int(n), uplo, diag, norm, form);
          Case<T>(hwy, ref, "lantp", what, n, [&](const BlasLibrary& lib, I) {
            std::vector<R> work(ld);
            const R v = FortranNorm<T>(lib, "lantp_", &norm, &uplo, &diag, &n,
                                       ap.data(), work.data(), len, len, len);
            Result r;
            Add(r, "norm", Kind::kValues, &v, 1);
            return r;
          });
        }
        for (const char norm : {'1', 'I'}) {
          snprintf(what, sizeof(what), "n=%d uplo=%c diag=%c norm=%c form=%d",
                   int(n), uplo, diag, norm, form);
          Case<T>(hwy, ref, "tpcon", what, n, [&](const BlasLibrary& lib, I) {
            R rcond = -1;
            I info = 0;
            WithAux<T>(3 * ld, [&](T* work, auto* aux) {
              Fortran<T>(lib, "tpcon_", &norm, &uplo, &diag, &n, ap.data(),
                         &rcond, work, aux, &info, len, len, len);
            });
            Result r;
            AddInt(r, "info", info);
            Add(r, "rcond", Kind::kValues, &rcond, 1);
            return r;
          });
        }
        snprintf(what, sizeof(what), "n=%d uplo=%c diag=%c form=%d", int(n),
                 uplo, diag, form);
        Case<T>(hwy, ref, "tptri", what, n, [&](const BlasLibrary& lib, I) {
          std::vector<T> a = ap;
          I info = 0;
          Fortran<T>(lib, "tptri_", &uplo, &diag, &n, a.data(), &info, len,
                     len);
          Result r;
          AddInt(r, "info", info);
          Add(r, "inv", Kind::kOther, a);
          return r;
        });
        for (const char trans : {'N', 'T', 'C'}) {
          snprintf(what, sizeof(what), "n=%d uplo=%c diag=%c trans=%c form=%d",
                   int(n), uplo, diag, trans, form);
          Case<T>(hwy, ref, "latps", what, n, [&](const BlasLibrary& lib, I) {
            std::vector<T> x(b.begin(), b.begin() + ld);
            std::vector<R> cnorm(ld, -1);
            R scale = -1, scale2 = -1;
            I info = 0;
            char normin = 'N';
            Fortran<T>(lib, "latps_", &uplo, &trans, &diag, &normin, &n,
                       ap.data(), x.data(), &scale, cnorm.data(), &info, len,
                       len, len, len);
            normin = 'Y';
            std::vector<T> y(b.begin() + ld, b.begin() + 2 * ld);
            Fortran<T>(lib, "latps_", &uplo, &trans, &diag, &normin, &n,
                       ap.data(), y.data(), &scale2, cnorm.data(), &info, len,
                       len, len, len);
            Result r;
            AddInt(r, "info", info);
            Add(r, "scale", Kind::kValues, &scale, 1);
            Add(r, "scale2", Kind::kValues, &scale2, 1);
            Add(r, "x", Kind::kValues, x);
            Add(r, "y", Kind::kValues, y);
            Add(r, "cnorm", Kind::kValues, cnorm);
            return r;
          });
          // xTPRFS of the solution of xTPTRS.
          if (form != 0) continue;
          Case<T>(hwy, ref, "tprfs", what, n, [&](const BlasLibrary& lib, I) {
            Solved<T> s(nrhs);
            std::vector<T> x = b;
            Fortran<T>(lib, "tptrs_", &uplo, &trans, &diag, &n, &nrhs,
                       ap.data(), x.data(), &ld, &s.info, len, len, len);
            if (s.info == 0) {
              WithAux<T>(3 * ld, [&](T* work, auto* aux) {
                Fortran<T>(lib, "tprfs_", &uplo, &trans, &diag, &n, &nrhs,
                           ap.data(), b.data(), &ld, x.data(), &ld,
                           s.ferr.data(), s.berr.data(), work, aux, &s.info,
                           len, len, len);
              });
            }
            return s.Done(x);
          });
        }
      }
    }
  }
}

template <typename T>
void RunStorage(const BlasLibrary& hwy, const BlasLibrary& ref, I n) {
  // The other drivers get the same matrices with and without these cases.
  const std::mt19937_64 saved = rng;
  const I nrhs = 3;
  const std::vector<T> b = TestMatrix<T>(0, std::max<I>(n, 1), nrhs);
  for (const int kind : {0, 2, 4}) {
    RunGeneralStorage<T>(hwy, ref, n, kind, b, nrhs);
    RunDefiniteStorage<T>(hwy, ref, n, kind, b, nrhs);
    RunPackedStorage<T>(hwy, ref, n, kind, b, nrhs);
  }
  rng = saved;
}
