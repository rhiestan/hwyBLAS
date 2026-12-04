// BLAS routines with leading dimensions and increments so large that element
// offsets do not fit in 32 bits.
#include <complex>
#include <type_traits>

#include "gtest/gtest.h"
#include "hwyblas/hwyblas.h"
#include "large_stride_util.h"
#include "test_util.h"

namespace hwyblas_test {
namespace {

constexpr int n = kStrideN, kl = 3, ku = 2, kb = 3;

template <typename T>
class LargeStrideTest : public ::testing::Test {};

using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(LargeStrideTest, ScalarTypes);

TYPED_TEST(LargeStrideTest, Level1) {
  using T = TypeParam;
  ForEachTarget([] {
    const T alpha = MakeScalar<T>(0.5, 0.25);
    for (bool back : {false, true}) {
      CompareStrides<T>(
          "axpy", {Vec(n), Vec(n)},
          [&](T** p, const int* l) {
            HWYBLAS_CALL(T, axpy, &n, P(&alpha), P(p[0]), &l[0], P(p[1]),
                         &l[1]);
          },
          back);
      CompareStrides<T>(
          "copy", {Vec(n), Vec(n)},
          [&](T** p, const int* l) {
            HWYBLAS_CALL(T, copy, &n, P(p[0]), &l[0], P(p[1]), &l[1]);
          },
          back);
      CompareStrides<T>(
          "swap", {Vec(n), Vec(n)},
          [&](T** p, const int* l) {
            HWYBLAS_CALL(T, swap, &n, P(p[0]), &l[0], P(p[1]), &l[1]);
          },
          back);
    }
    CompareStrides<T>("scal", {Vec(n)}, [&](T** p, const int* l) {
      HWYBLAS_CALL(T, scal, &n, P(&alpha), P(p[0]), &l[0]);
    });
    if constexpr (!IsComplex<T>::value) {
      // The results go to the elements of a third vector.
      CompareStrides<T>(
          "dot, nrm2, asum, amax", {Vec(n), Vec(n), Vec(4)},
          [&](T** p, const int* l) {
            const size_t inc = l[2];
            if constexpr (std::is_same_v<T, float>) {
              p[2][0] = sdot_(&n, p[0], &l[0], p[1], &l[1]);
              p[2][inc] = snrm2_(&n, p[0], &l[0]);
              p[2][2 * inc] = sasum_(&n, p[0], &l[0]);
              p[2][3 * inc] = static_cast<T>(isamax_(&n, p[0], &l[0]));
            } else {
              p[2][0] = ddot_(&n, p[0], &l[0], p[1], &l[1]);
              p[2][inc] = dnrm2_(&n, p[0], &l[0]);
              p[2][2 * inc] = dasum_(&n, p[0], &l[0]);
              p[2][3 * inc] = static_cast<T>(idamax_(&n, p[0], &l[0]));
            }
          });
      CompareStrides<T>("rot", {Vec(n), Vec(n)}, [&](T** p, const int* l) {
        const T c = T(0.6), s = T(0.8);
        HWYBLAS_CALL_REAL(T, rot, &n, p[0], &l[0], p[1], &l[1], &c, &s);
      });
    }
  });
}

TYPED_TEST(LargeStrideTest, Level2) {
  using T = TypeParam;
  ForEachTarget([] {
    const T alpha = MakeScalar<T>(0.5, 0.25);
    for (const char* t : {"N", "T", "C"}) {
      CompareStrides<T>(
          "gemv", {Mat(n, n), Vec(n), Vec(n)}, [&](T** p, const int* l) {
            HWYBLAS_CALL(T, gemv, t, &n, &n, P(&alpha), P(p[0]), &l[0], P(p[1]),
                         &l[1], P(&alpha), P(p[2]), &l[2]);
          });
      CompareStrides<T>("gbmv", {Mat(kl + ku + 1, n), Vec(n), Vec(n)},
                        [&](T** p, const int* l) {
                          HWYBLAS_CALL(T, gbmv, t, &n, &n, &kl, &ku, P(&alpha),
                                       P(p[0]), &l[0], P(p[1]), &l[1],
                                       P(&alpha), P(p[2]), &l[2]);
                        });
      for (const char* u : {"U", "L"}) {
        for (bool back : {false, true}) {
          CompareStrides<T>(
              "trmv", {Mat(n, n), Vec(n)},
              [&](T** p, const int* l) {
                HWYBLAS_CALL(T, trmv, u, t, "N", &n, P(p[0]), &l[0], P(p[1]),
                             &l[1]);
              },
              back);
          CompareStrides<T>(
              "trsv", {Mat(n, n), Vec(n)},
              [&](T** p, const int* l) {
                HWYBLAS_CALL(T, trsv, u, t, "N", &n, P(p[0]), &l[0], P(p[1]),
                             &l[1]);
              },
              back);
        }
        CompareStrides<T>("tbmv", {Mat(kb + 1, n), Vec(n)},
                          [&](T** p, const int* l) {
                            HWYBLAS_CALL(T, tbmv, u, t, "U", &n, &kb, P(p[0]),
                                         &l[0], P(p[1]), &l[1]);
                          });
        CompareStrides<T>("tbsv", {Mat(kb + 1, n), Vec(n)},
                          [&](T** p, const int* l) {
                            HWYBLAS_CALL(T, tbsv, u, t, "U", &n, &kb, P(p[0]),
                                         &l[0], P(p[1]), &l[1]);
                          });
      }
    }
    if constexpr (!IsComplex<T>::value) {
      for (const char* u : {"U", "L"}) {
        CompareStrides<T>(
            "symv", {Mat(n, n), Vec(n), Vec(n)}, [&](T** p, const int* l) {
              HWYBLAS_CALL_REAL(T, symv, u, &n, &alpha, p[0], &l[0], p[1],
                                &l[1], &alpha, p[2], &l[2]);
            });
        CompareStrides<T>(
            "sbmv", {Mat(kb + 1, n), Vec(n), Vec(n)}, [&](T** p, const int* l) {
              HWYBLAS_CALL_REAL(T, sbmv, u, &n, &kb, &alpha, p[0], &l[0], p[1],
                                &l[1], &alpha, p[2], &l[2]);
            });
        CompareStrides<T>("syr", {Vec(n), Mat(n, n)}, [&](T** p, const int* l) {
          HWYBLAS_CALL_REAL(T, syr, u, &n, &alpha, p[0], &l[0], p[1], &l[1]);
        });
        CompareStrides<T>("syr2", {Vec(n), Vec(n), Mat(n, n)},
                          [&](T** p, const int* l) {
                            HWYBLAS_CALL_REAL(T, syr2, u, &n, &alpha, p[0],
                                              &l[0], p[1], &l[1], p[2], &l[2]);
                          });
      }
      CompareStrides<T>("ger", {Vec(n), Vec(n), Mat(n, n)},
                        [&](T** p, const int* l) {
                          HWYBLAS_CALL_REAL(T, ger, &n, &n, &alpha, p[0], &l[0],
                                            p[1], &l[1], p[2], &l[2]);
                        });
    }
  });
}

TYPED_TEST(LargeStrideTest, Level3) {
  using T = TypeParam;
  ForEachTarget([] {
    const T alpha = MakeScalar<T>(0.5, 0.25);
    const char* trans[] = {"N", "T", "C"};
    for (int t = 0; t < 3; ++t) {
      CompareStrides<T>(
          "gemm", {Mat(n, n), Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
            HWYBLAS_CALL(T, gemm, trans[t], trans[(t + 1) % 3], &n, &n, &n,
                         P(&alpha), P(p[0]), &l[0], P(p[1]), &l[1], P(&alpha),
                         P(p[2]), &l[2]);
          });
      for (const char* side : {"L", "R"}) {
        for (const char* u : {"U", "L"}) {
          CompareStrides<T>(
              "trmm", {Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
                HWYBLAS_CALL(T, trmm, side, u, trans[t], "N", &n, &n, P(&alpha),
                             P(p[0]), &l[0], P(p[1]), &l[1]);
              });
          CompareStrides<T>(
              "trsm", {Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
                HWYBLAS_CALL(T, trsm, side, u, trans[t], "N", &n, &n, P(&alpha),
                             P(p[0]), &l[0], P(p[1]), &l[1]);
              });
        }
      }
    }
    for (const char* u : {"U", "L"}) {
      for (const char* side : {"L", "R"}) {
        CompareStrides<T>("symm", {Mat(n, n), Mat(n, n), Mat(n, n)},
                          [&](T** p, const int* l) {
                            HWYBLAS_CALL(T, symm, side, u, &n, &n, P(&alpha),
                                         P(p[0]), &l[0], P(p[1]), &l[1],
                                         P(&alpha), P(p[2]), &l[2]);
                          });
      }
      for (const char* t : {"N", "T"}) {
        CompareStrides<T>(
            "syrk", {Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
              HWYBLAS_CALL(T, syrk, u, t, &n, &n, P(&alpha), P(p[0]), &l[0],
                           P(&alpha), P(p[1]), &l[1]);
            });
        CompareStrides<T>("syr2k", {Mat(n, n), Mat(n, n), Mat(n, n)},
                          [&](T** p, const int* l) {
                            HWYBLAS_CALL(T, syr2k, u, t, &n, &n, P(&alpha),
                                         P(p[0]), &l[0], P(p[1]), &l[1],
                                         P(&alpha), P(p[2]), &l[2]);
                          });
      }
    }
    CompareStrides<T>("omatcopy, imatcopy", {Mat(n, n), Mat(n, n)},
                      [&](T** p, const int* l) {
                        HWYBLAS_CALL(T, omatcopy, "C", "T", &n, &n, P(&alpha),
                                     P(p[0]), &l[0], P(p[1]), &l[1]);
                        HWYBLAS_CALL(T, omatcopy, "C", "N", &n, &n, P(&alpha),
                                     P(p[0]), &l[0], P(p[1]), &l[1]);
                        HWYBLAS_CALL(T, imatcopy, "C", "T", &n, &n, P(&alpha),
                                     P(p[0]), &l[0], &l[0]);
                      });
  });
}

}  // namespace
}  // namespace hwyblas_test
