// compare_reference: the symmetric and Hermitian indefinite variants (rook
// pivoting, Aasen, the blocked inversions). Included by compare_reference.cc.
// Real results are compared bitwise; of the complex ones the solutions and
// condition numbers with a tolerance.
//
// xSYCONVF: only WAY = 'C', and of IPIV the absolute values, as hwyBLAS sets
// the sign the reference gets wrong (doc/deviations.md).
//
// Copyright (c) 2026, Roman Hiestand. BSD 3-Clause License.

// The factorization with E and the pivots, and what follows from it.
template <typename T>
struct Factored {
  std::vector<T> a, e;
  std::vector<I> ipiv;
  I info = -99;
  Factored(const std::vector<T>& in, I n)
      : a(in), e(std::max<I>(n, 1), T(0)), ipiv(std::max<I>(n, 1), 0) {}
  void Out(Result& r) const {
    AddInt(r, "info", info);
    Add(r, "ipiv", Kind::kInteger, ipiv);
    Add(r, "a", Kind::kOther, a);
    Add(r, "e", Kind::kOther, e);
  }
};

template <typename T>
void RunIndefiniteCases(const BlasLibrary& hwy, const BlasLibrary& ref, I n,
                        bool herm, int kind, const std::vector<T>& a,
                        const std::vector<T>& b, I nrhs) {
  using R = Real<T>;
  const size_t len = 1;
  const I ld = std::max<I>(n, 1);
  const std::string p = herm ? "he" : "sy";
  char what[96];
  R anorm = 0;
  for (I j = 0; j < n; ++j) {
    R s = 0;
    for (I i = 0; i < n; ++i) s += std::abs(a[i + static_cast<size_t>(j) * ld]);
    anorm = std::max(anorm, s);
  }

  for (const char uplo : {'U', 'L'}) {
    // The factorizations, with the optimal and with a low LWORK (smaller
    // blocks, or the unblocked code).
    for (const char* v : {"rook", "rk", "aa"}) {
      const bool rk = strcmp(v, "rk") == 0;
      for (const bool low : {false, true}) {
        const std::string routine = p + "trf_" + v;
        snprintf(what, sizeof(what), "n=%d uplo=%c kind=%d smalllwork=%d",
                 int(n), uplo, kind, int(low));
        Case<T>(hwy, ref, routine, what, n, [&](const BlasLibrary& lib, I lw) {
          Factored<T> f(a, n);
          const I lwork =
              lw > 0 && low ? std::min<I>(lw, std::max<I>(1, 4 * n)) : lw;
          std::vector<T> work(std::max<I>(lwork, 1));
          if (rk) {
            Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                       f.e.data(), f.ipiv.data(), work.data(), &lwork, &f.info,
                       len);
          } else {
            Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                       f.ipiv.data(), work.data(), &lwork, &f.info, len);
          }
          Result r;
          r.lwork = double(std::real(work[0]));
          if (lw > 0) f.Out(r);
          return r;
        });
      }
    }
    snprintf(what, sizeof(what), "n=%d uplo=%c kind=%d", int(n), uplo, kind);
    for (const char* v : {"tf2_rook", "tf2_rk"}) {
      const bool rk = strcmp(v, "tf2_rk") == 0;
      // The reference's ?sytf2_rk writes outside E for n = 0.
      if (rk && n == 0) continue;
      Case<T>(hwy, ref, p + v, what, n, [&](const BlasLibrary& lib, I) {
        Factored<T> f(a, n);
        if (rk) {
          Fortran<T>(lib, (p + v + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                     f.e.data(), f.ipiv.data(), &f.info, len);
        } else {
          Fortran<T>(lib, (p + v + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                     f.ipiv.data(), &f.info, len);
        }
        Result r;
        f.Out(r);
        return r;
      });
    }

    // The drivers.
    for (const char* v : {"sv_rook", "sv_rk", "sv_aa"}) {
      const bool rk = strcmp(v, "sv_rk") == 0;
      Case<T>(hwy, ref, p + v, what, n, [&](const BlasLibrary& lib, I lw) {
        Factored<T> f(a, n);
        std::vector<T> x = b, work(std::max<I>(lw, 1));
        if (rk) {
          Fortran<T>(lib, (p + v + "_").c_str(), &uplo, &n, &nrhs, f.a.data(),
                     &ld, f.e.data(), f.ipiv.data(), x.data(), &ld, work.data(),
                     &lw, &f.info, len);
        } else {
          Fortran<T>(lib, (p + v + "_").c_str(), &uplo, &n, &nrhs, f.a.data(),
                     &ld, f.ipiv.data(), x.data(), &ld, work.data(), &lw,
                     &f.info, len);
        }
        Result r;
        r.lwork = double(std::real(work[0]));
        if (lw > 0) {
          f.Out(r);
          if (f.info == 0) Add(r, "x", Kind::kValues, x);
        }
        return r;
      });
    }

    // The solvers, estimators and inversions on the reference's factors
    // (both libraries get the same input).
    const auto factor = [&](const std::string& routine, bool with_e) {
      Factored<T> f(a, n);
      const I lwork = 64 * ld;
      std::vector<T> work(lwork);
      if (with_e) {
        Fortran<T>(ref, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                   f.e.data(), f.ipiv.data(), work.data(), &lwork, &f.info,
                   len);
      } else {
        Fortran<T>(ref, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                   f.ipiv.data(), work.data(), &lwork, &f.info, len);
      }
      return f;
    };
    const Factored<T> rook = factor(p + "trf_rook", false);
    const Factored<T> rk = factor(p + "trf_rk", true);
    const Factored<T> aa = factor(p + "trf_aa", false);
    const Factored<T> bk = factor(p + "trf", false);

    Case<T>(hwy, ref, p + "trs_rook", what, n, [&](const BlasLibrary& lib, I) {
      std::vector<T> x = b;
      I info = -99;
      Fortran<T>(lib, (p + "trs_rook_").c_str(), &uplo, &n, &nrhs,
                 rook.a.data(), &ld, rook.ipiv.data(), x.data(), &ld, &info,
                 len);
      Result r;
      AddInt(r, "info", info);
      if (rook.info == 0) Add(r, "x", Kind::kValues, x);
      return r;
    });
    Case<T>(hwy, ref, p + "trs_3", what, n, [&](const BlasLibrary& lib, I) {
      std::vector<T> x = b;
      I info = -99;
      Fortran<T>(lib, (p + "trs_3_").c_str(), &uplo, &n, &nrhs, rk.a.data(),
                 &ld, rk.e.data(), rk.ipiv.data(), x.data(), &ld, &info, len);
      Result r;
      AddInt(r, "info", info);
      if (rk.info == 0) Add(r, "x", Kind::kValues, x);
      return r;
    });
    Case<T>(hwy, ref, p + "trs_aa", what, n, [&](const BlasLibrary& lib, I lw) {
      std::vector<T> x = b, work(std::max<I>(lw, 1));
      I info = -99;
      Fortran<T>(lib, (p + "trs_aa_").c_str(), &uplo, &n, &nrhs, aa.a.data(),
                 &ld, aa.ipiv.data(), x.data(), &ld, work.data(), &lw, &info,
                 len);
      Result r;
      r.lwork = double(std::real(work[0]));
      if (lw > 0) {
        AddInt(r, "info", info);
        if (info == 0) Add(r, "x", Kind::kValues, x);
      }
      return r;
    });
    for (const bool three : {false, true}) {
      const std::string routine = p + (three ? "con_3" : "con_rook");
      Case<T>(hwy, ref, routine, what, n, [&](const BlasLibrary& lib, I) {
        const Factored<T>& f = three ? rk : rook;
        R rcond = -1;
        I info = -99;
        std::vector<T> work(2 * ld);
        std::vector<I> iwork(ld);
        if constexpr (kComplex<T>) {
          if (three) {
            Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                       f.e.data(), f.ipiv.data(), &anorm, &rcond, work.data(),
                       &info, len);
          } else {
            Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                       f.ipiv.data(), &anorm, &rcond, work.data(), &info, len);
          }
        } else {
          if (three) {
            Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                       f.e.data(), f.ipiv.data(), &anorm, &rcond, work.data(),
                       iwork.data(), &info, len);
          } else {
            Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, f.a.data(), &ld,
                       f.ipiv.data(), &anorm, &rcond, work.data(), iwork.data(),
                       &info, len);
          }
        }
        Result r;
        AddInt(r, "info", info);
        Add(r, "rcond", Kind::kValues, &rcond, 1);
        return r;
      });
    }
    Case<T>(hwy, ref, p + "tri_rook", what, n, [&](const BlasLibrary& lib, I) {
      std::vector<T> inv = rook.a, work(ld);
      I info = -99;
      Fortran<T>(lib, (p + "tri_rook_").c_str(), &uplo, &n, inv.data(), &ld,
                 rook.ipiv.data(), work.data(), &info, len);
      Result r;
      AddInt(r, "info", info);
      Add(r, "inv", Kind::kOther, inv);
      return r;
    });
    for (const bool three : {false, true}) {
      const std::string routine = p + (three ? "tri_3" : "tri2");
      Case<T>(hwy, ref, routine, what, n, [&](const BlasLibrary& lib, I lw) {
        std::vector<T> inv = three ? rk.a : bk.a, work(std::max<I>(lw, 1));
        I info = -99;
        if (three) {
          Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, inv.data(), &ld,
                     rk.e.data(), rk.ipiv.data(), work.data(), &lw, &info, len);
        } else {
          Fortran<T>(lib, (routine + "_").c_str(), &uplo, &n, inv.data(), &ld,
                     bk.ipiv.data(), work.data(), &lw, &info, len);
        }
        Result r;
        r.lwork = double(std::real(work[0]));
        if (lw > 0) {
          AddInt(r, "info", info);
          Add(r, "inv", Kind::kOther, inv);
        }
        return r;
      });
    }
    for (const I nb : {I(1), I(3), I(32)}) {
      char with_nb[96];
      snprintf(with_nb, sizeof(with_nb), "%s nb=%d", what, int(nb));
      Case<T>(
          hwy, ref, p + "tri2x", with_nb, n, [&](const BlasLibrary& lib, I) {
            std::vector<T> inv = bk.a;
            std::vector<T> work(static_cast<size_t>(ld + nb + 1) * (nb + 3));
            I info = -99;
            Fortran<T>(lib, (p + "tri2x_").c_str(), &uplo, &n, inv.data(), &ld,
                       bk.ipiv.data(), work.data(), &nb, &info, len);
            Result r;
            AddInt(r, "info", info);
            Add(r, "inv", Kind::kOther, inv);
            return r;
          });
    }
    if (n >= 2) {
      Case<T>(hwy, ref, p + "swapr", what, n, [&](const BlasLibrary& lib, I) {
        std::vector<T> s = a;
        for (const I i1 : {I(1), n / 2}) {
          const I i2 = std::max<I>(i1 + 1, n - i1 / 2);
          if (i1 < 1 || i2 > n) continue;
          Fortran<T>(lib, (p + "swapr_").c_str(), &uplo, &n, s.data(), &ld, &i1,
                     &i2, len);
        }
        Result r;
        Add(r, "a", Kind::kValues, s);
        return r;
      });
    }
    // The conversions (there are no Hermitian forms).
    if (!herm) {
      Case<T>(hwy, ref, "syconvf", what, n, [&](const BlasLibrary& lib, I) {
        Factored<T> f = bk;
        const char way = 'C';
        Fortran<T>(lib, "syconvf_", &uplo, &way, &n, f.a.data(), &ld,
                   f.e.data(), f.ipiv.data(), &f.info, len, len);
        for (I& v : f.ipiv) v = std::abs(v);
        Result r;
        f.Out(r);
        return r;
      });
      Case<T>(hwy, ref, "syconvf_rook", what, n,
              [&](const BlasLibrary& lib, I) {
                Factored<T> f = rook;
                Result r;
                for (const char way : {'C', 'R'}) {
                  Fortran<T>(lib, "syconvf_rook_", &uplo, &way, &n, f.a.data(),
                             &ld, f.e.data(), f.ipiv.data(), &f.info, len, len);
                  f.Out(r);
                }
                return r;
              });
    }
  }
}

template <typename T>
void RunIndefinite(const BlasLibrary& hwy, const BlasLibrary& ref, I n) {
  // The other drivers get the same matrices with and without these cases.
  const std::mt19937_64 saved = rng;
  const I nrhs = 3, ld = std::max<I>(n, 1);
  const std::vector<T> b = TestMatrix<T>(0, ld, nrhs);
  // Kind 1: random with a zero diagonal (2 x 2 pivots).
  for (const int kind : {0, 1, 2, 4}) {
    const std::vector<T> full = TestMatrix<T>(kind == 1 ? 0 : kind, n, n);
    for (const bool herm : {false, true}) {
      if (herm && !kComplex<T>) continue;
      std::vector<T> a = full;
      for (I j = 0; j < n; ++j) {
        for (I i = 0; i <= j; ++i) {
          T& v = a[i + static_cast<size_t>(j) * ld];
          if (i == j) {
            if (herm) v = T(std::real(v));
            if (kind == 1) v = T(0);
          } else {
            T w = v;
            if constexpr (kComplex<T>) {
              if (herm) w = std::conj(v);
            }
            a[j + static_cast<size_t>(i) * ld] = w;
          }
        }
      }
      RunIndefiniteCases<T>(hwy, ref, n, herm, kind, a, b, nrhs);
    }
  }
  rng = saved;
}
