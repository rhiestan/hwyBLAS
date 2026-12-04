// LAPACK routines with leading dimensions so large that element offsets do not
// fit in 32 bits.
#include <complex>
#include <vector>

#include "gtest/gtest.h"
#include "hwyblas/hwyblas.h"
#include "hwyblas/lapack.h"
#include "large_stride_util.h"
#include "test_util.h"

// s/d##REAL##_ or c/z##CPLX##_ according to T, where the names differ.
#define HWYBLAS_CALL_BOTH(T, REAL, CPLX, ...)   \
  do {                                          \
    HWYBLAS_CALL_REAL(T, REAL, __VA_ARGS__);    \
    HWYBLAS_CALL_COMPLEX(T, CPLX, __VA_ARGS__); \
  } while (0)

namespace hwyblas_test {
namespace {

constexpr int n = kStrideN, half = kStrideN / 2, nrhs = 8, one = 1;
constexpr int lwork = 400000, liwork = 10000;

template <typename T>
class LargeStrideLapackTest : public ::testing::Test {};

using ScalarTypes =
    ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(LargeStrideLapackTest, ScalarTypes);

TYPED_TEST(LargeStrideLapackTest, LinearEquations) {
  using T = TypeParam;
  using R = RealT<T>;
  ForEachTarget([] {
    std::vector<T> work(lwork);
    std::vector<R> rwork(2 * n);
    std::vector<int> ipiv(n);
    int info = 0, rank = 0;
    CompareStrides<T>("getrf, getrs, getri", {Mat(n, n), Mat(n, nrhs)},
                      [&](T** p, const int* l) {
                        HWYBLAS_CALL(T, getrf, &n, &n, P(p[0]), &l[0],
                                     ipiv.data(), &info);
                        HWYBLAS_CALL(T, getrs, "N", &n, &nrhs, P(p[0]), &l[0],
                                     ipiv.data(), P(p[1]), &l[1], &info);
                        HWYBLAS_CALL(T, getri, &n, P(p[0]), &l[0], ipiv.data(),
                                     P(work.data()), &lwork, &info);
                      });
    for (const char* u : {"U", "L"}) {
      CompareStrides<T>("potrf, potrs", {Mat(n, n), Mat(n, nrhs)},
                        [&](T** p, const int* l) {
                          HWYBLAS_CALL(T, potrf, u, &n, P(p[0]), &l[0], &info);
                          HWYBLAS_CALL(T, potrs, u, &n, &nrhs, P(p[0]), &l[0],
                                       P(p[1]), &l[1], &info);
                        });
      CompareStrides<T>(
          "potri, pstrf, trtri", {Mat(n, n)}, [&](T** p, const int* l) {
            const R tol = -1;
            HWYBLAS_CALL(T, potrf, u, &n, P(p[0]), &l[0], &info);
            HWYBLAS_CALL(T, potri, u, &n, P(p[0]), &l[0], &info);
            HWYBLAS_CALL(T, pstrf, u, &n, P(p[0]), &l[0], ipiv.data(), &rank,
                         &tol, rwork.data(), &info);
            HWYBLAS_CALL(T, trtri, u, "N", &n, P(p[0]), &l[0], &info);
          });
      CompareStrides<T>("sytrf", {Mat(n, n)}, [&](T** p, const int* l) {
        HWYBLAS_CALL(T, sytrf, u, &n, P(p[0]), &l[0], ipiv.data(),
                     P(work.data()), &lwork, &info);
      });
    }
  });
}

// QR, LQ, RQ, QL and RZ factorizations, applying and forming their Q.
TYPED_TEST(LargeStrideLapackTest, OrthogonalFactorizations) {
  using T = TypeParam;
  ForEachTarget([] {
    std::vector<T> work(lwork), tau(n);
    int info = 0;
    CompareStrides<T>("geqrf", {Mat(n, n)}, [&](T** p, const int* l) {
      HWYBLAS_CALL(T, geqrf, &n, &n, P(p[0]), &l[0], P(tau.data()),
                   P(work.data()), &lwork, &info);
    });
    CompareStrides<T>(
        "gelqf, mlq, glq", {Mat(n, n), Mat(n, nrhs)}, [&](T** p, const int* l) {
          HWYBLAS_CALL(T, gelqf, &n, &n, P(p[0]), &l[0], P(tau.data()),
                       P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, ormlq, unmlq, "L", "N", &n, &nrhs, &n, P(p[0]),
                            &l[0], P(tau.data()), P(p[1]), &l[1],
                            P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, orglq, unglq, &n, &n, &n, P(p[0]), &l[0],
                            P(tau.data()), P(work.data()), &lwork, &info);
        });
    CompareStrides<T>(
        "gerqf, mrq, grq", {Mat(n, n), Mat(n, nrhs)}, [&](T** p, const int* l) {
          HWYBLAS_CALL(T, gerqf, &n, &n, P(p[0]), &l[0], P(tau.data()),
                       P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, ormrq, unmrq, "L", "N", &n, &nrhs, &n, P(p[0]),
                            &l[0], P(tau.data()), P(p[1]), &l[1],
                            P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, orgrq, ungrq, &n, &n, &n, P(p[0]), &l[0],
                            P(tau.data()), P(work.data()), &lwork, &info);
        });
    CompareStrides<T>(
        "geqlf, mql, gql", {Mat(n, n), Mat(n, nrhs)}, [&](T** p, const int* l) {
          HWYBLAS_CALL(T, geqlf, &n, &n, P(p[0]), &l[0], P(tau.data()),
                       P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, ormql, unmql, "L", "N", &n, &nrhs, &n, P(p[0]),
                            &l[0], P(tau.data()), P(p[1]), &l[1],
                            P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, orgql, ungql, &n, &n, &n, P(p[0]), &l[0],
                            P(tau.data()), P(work.data()), &lwork, &info);
        });
    CompareStrides<T>(
        "tzrzf, mrz", {Mat(n, n), Mat(n, nrhs)}, [&](T** p, const int* l) {
          const int below = n - half;
          HWYBLAS_CALL(T, tzrzf, &half, &n, P(p[0]), &l[0], P(tau.data()),
                       P(work.data()), &lwork, &info);
          HWYBLAS_CALL_BOTH(T, ormrz, unmrz, "L", "N", &n, &nrhs, &half, &below,
                            P(p[0]), &l[0], P(tau.data()), P(p[1]), &l[1],
                            P(work.data()), &lwork, &info);
        });
    CompareStrides<T>("geqrt, gemqrt", {Mat(n, n), Mat(32, n), Mat(n, nrhs)},
                      [&](T** p, const int* l) {
                        const int nb = 32;
                        HWYBLAS_CALL(T, geqrt, &n, &n, &nb, P(p[0]), &l[0],
                                     P(p[1]), &l[1], P(work.data()), &info);
                        HWYBLAS_CALL(T, gemqrt, "L", "N", &n, &nrhs, &n, &nb,
                                     P(p[0]), &l[0], P(p[1]), &l[1], P(p[2]),
                                     &l[2], P(work.data()), &info);
                      });
  });
}

// Reductions, QR with column pivoting and the SVD of tall and wide matrices.
TYPED_TEST(LargeStrideLapackTest, ReductionsAndSvd) {
  using T = TypeParam;
  using R = RealT<T>;
  ForEachTarget([] {
    std::vector<T> work(lwork), tau(n), tauq(n);
    std::vector<R> d(n), e(n), rwork(8 * n);
    std::vector<int> jpvt(n);
    int info = 0;
    for (bool wide : {false, true}) {
      const int rows = wide ? half : n, cols = wide ? n : half;
      CompareStrides<T>("gebrd", {Mat(rows, cols)}, [&](T** p, const int* l) {
        HWYBLAS_CALL(T, gebrd, &rows, &cols, P(p[0]), &l[0], d.data(), e.data(),
                     P(tauq.data()), P(tau.data()), P(work.data()), &lwork,
                     &info);
      });
      CompareStrides<T>("geqp3", {Mat(rows, cols)}, [&](T** p, const int* l) {
        jpvt.assign(n, 0);
        if constexpr (IsComplex<T>::value) {
          HWYBLAS_CALL_COMPLEX(T, geqp3, &rows, &cols, P(p[0]), &l[0],
                               jpvt.data(), P(tau.data()), P(work.data()),
                               &lwork, rwork.data(), &info);
        } else {
          HWYBLAS_CALL_REAL(T, geqp3, &rows, &cols, p[0], &l[0], jpvt.data(),
                            tau.data(), work.data(), &lwork, &info);
        }
      });
      // JOBU and JOBVT; 'O' overwrites A, which only one of them may do.
      for (const char* job : {"A", "S", "O"}) {
        const char* jobvt = job[0] == 'O' ? "S" : job;
        CompareStrides<T>(
            "gesvd", {Mat(rows, cols), Mat(rows, rows), Mat(cols, cols)},
            [&](T** p, const int* l) {
              if constexpr (IsComplex<T>::value) {
                HWYBLAS_CALL_COMPLEX(T, gesvd, job, jobvt, &rows, &cols,
                                     P(p[0]), &l[0], d.data(), P(p[1]), &l[1],
                                     P(p[2]), &l[2], P(work.data()), &lwork,
                                     rwork.data(), &info);
              } else {
                HWYBLAS_CALL_REAL(T, gesvd, job, jobvt, &rows, &cols, p[0],
                                  &l[0], d.data(), p[1], &l[1], p[2], &l[2],
                                  work.data(), &lwork, &info);
              }
            });
      }
    }
    CompareStrides<T>("gehrd, ghr", {Mat(n, n)}, [&](T** p, const int* l) {
      HWYBLAS_CALL(T, gehrd, &n, &one, &n, P(p[0]), &l[0], P(tau.data()),
                   P(work.data()), &lwork, &info);
      HWYBLAS_CALL_BOTH(T, orghr, unghr, &n, &one, &n, P(p[0]), &l[0],
                        P(tau.data()), P(work.data()), &lwork, &info);
    });
    for (const char* u : {"U", "L"}) {
      CompareStrides<T>("trd, gtr", {Mat(n, n)}, [&](T** p, const int* l) {
        HWYBLAS_CALL_BOTH(T, sytrd, hetrd, u, &n, P(p[0]), &l[0], d.data(),
                          e.data(), P(tau.data()), P(work.data()), &lwork,
                          &info);
        HWYBLAS_CALL_BOTH(T, orgtr, ungtr, u, &n, P(p[0]), &l[0], P(tau.data()),
                          P(work.data()), &lwork, &info);
      });
    }
  });
}

// The real eigenvalue, SVD and least squares drivers.
TYPED_TEST(LargeStrideLapackTest, Drivers) {
  using T = TypeParam;
  if constexpr (IsComplex<T>::value) {
    GTEST_SKIP() << "real types only";
  } else {
    ForEachTarget([] {
      std::vector<T> work(lwork), w(n), wi(n);
      std::vector<int> iwork(liwork), isuppz(size_t{2} * n);
      int info = 0, rank = 0, m = 0;
      for (const char* u : {"U", "L"}) {
        CompareStrides<T>("syev", {Mat(n, n)}, [&](T** p, const int* l) {
          HWYBLAS_CALL_REAL(T, syev, "V", u, &n, p[0], &l[0], w.data(),
                            work.data(), &lwork, &info);
        });
        CompareStrides<T>("syevd", {Mat(n, n)}, [&](T** p, const int* l) {
          HWYBLAS_CALL_REAL(T, syevd, "V", u, &n, p[0], &l[0], w.data(),
                            work.data(), &lwork, iwork.data(), &liwork, &info);
        });
      }
      CompareStrides<T>(
          "syevr", {Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
            const T zero = 0;
            HWYBLAS_CALL_REAL(T, syevr, "V", "A", "U", &n, p[0], &l[0], &zero,
                              &zero, &one, &n, &zero, &m, w.data(), p[1], &l[1],
                              isuppz.data(), work.data(), &lwork, iwork.data(),
                              &liwork, &info);
          });
      CompareStrides<T>(
          "geev", {Mat(n, n), Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
            HWYBLAS_CALL_REAL(T, geev, "V", "V", &n, p[0], &l[0], w.data(),
                              wi.data(), p[1], &l[1], p[2], &l[2], work.data(),
                              &lwork, &info);
          });
      CompareStrides<T>(
          "gesdd", {Mat(n, n), Mat(n, n), Mat(n, n)}, [&](T** p, const int* l) {
            HWYBLAS_CALL_REAL(T, gesdd, "A", &n, &n, p[0], &l[0], w.data(),
                              p[1], &l[1], p[2], &l[2], work.data(), &lwork,
                              iwork.data(), &info);
          });
      CompareStrides<T>(
          "gelsd", {Mat(n, n), Mat(n, nrhs)}, [&](T** p, const int* l) {
            const T rcond = -1;
            HWYBLAS_CALL_REAL(T, gelsd, &n, &n, &nrhs, p[0], &l[0], p[1], &l[1],
                              w.data(), &rcond, &rank, work.data(), &lwork,
                              iwork.data(), &info);
          });
    });
  }
}

}  // namespace
}  // namespace hwyblas_test
