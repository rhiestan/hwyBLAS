// Harness for the tests with huge leading dimensions and increments.
//
// A routine is run on compact operands, then once per operand with that
// operand's leading dimension (or increment) so large that element offsets
// pass 2**31, and the results must agree. Such an operand spans many
// gigabytes of address space, which is only reserved: just the pages holding
// its elements are committed, a few megabytes. An access anywhere else
// faults.
#ifndef HWYBLAS_TESTS_LARGE_STRIDE_UTIL_H_
#define HWYBLAS_TESTS_LARGE_STRIDE_UTIL_H_

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "test_util.h"

namespace hwyblas_test {

constexpr int kStrideN = 200;
// Used as leading dimension and increment: (kStrideN - 1) * kHuge > 2**31.
constexpr int kHuge = 11000000;

// Reserved address space, of which Commit() makes ranges accessible.
class Reservation {
 public:
  explicit Reservation(size_t bytes) : bytes_(bytes) {
#ifdef _WIN32
    base_ = static_cast<char*>(
        VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS));
#else
    void* p = mmap(nullptr, bytes, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    base_ = p == MAP_FAILED ? nullptr : static_cast<char*>(p);
#endif
  }
  ~Reservation() {
    if (base_ == nullptr) return;
#ifdef _WIN32
    VirtualFree(base_, 0, MEM_RELEASE);
    static_cast<void>(bytes_);  // only munmap needs it
#else
    munmap(base_, bytes_);
#endif
  }
  Reservation(const Reservation&) = delete;
  Reservation& operator=(const Reservation&) = delete;

  char* base() const { return base_; }

  bool Commit(size_t offset, size_t length) {
#ifdef _WIN32
    return VirtualAlloc(base_ + offset, length, MEM_COMMIT, PAGE_READWRITE) !=
           nullptr;
#else
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t begin = offset / page * page;
    return mprotect(base_ + begin, offset + length - begin,
                    PROT_READ | PROT_WRITE) == 0;
#endif
  }

 private:
  size_t bytes_;
  char* base_ = nullptr;
};

// A rows x cols matrix, or a vector of `rows` elements if cols = 0.
struct Operand {
  int rows, cols;
};
inline Operand Mat(int rows, int cols) { return {rows, cols}; }
inline Operand Vec(int n) { return {n, 0}; }

// `call(p, ld)` gets, for each operand, its pointer and its leading dimension
// or increment. With `backwards`, the vectors have negative increments.
// Square operands are Hermitian and diagonally dominant.
template <typename T>
void CompareStrides(const std::string& name, const std::vector<Operand>& ops,
                    const std::function<void(T**, const int*)>& call,
                    bool backwards = false) {
  using R = RealT<T>;
  if (sizeof(void*) < 8) GTEST_SKIP() << "needs a 64-bit address space";
  const size_t count = ops.size();
  Random<T> rng(1);
  std::vector<std::vector<T>> init;
  for (const Operand& op : ops) {
    const size_t r = op.rows, c = std::max(op.cols, 1);
    std::vector<T> a = rng.Vector(r * c);
    if (op.cols != 0 && r == c) {
      for (size_t j = 0; j < c; ++j) {
        a[j + j * r] = T(static_cast<R>(std::real(a[j + j * r]) + 2 * r));
        for (size_t i = j + 1; i < r; ++i) a[j + i * r] = Conj(a[i + j * r]);
      }
    }
    init.push_back(a);
  }

  std::vector<std::vector<T>> compact;  // results with compact operands
  for (int huge = -1; huge < static_cast<int>(count); ++huge) {
    std::vector<std::vector<T>> data = init;
    std::vector<T*> ptr(count);
    std::vector<int> ld(count);
    // Position of element (i, j) of operand k, in elements.
    const auto offset = [&](size_t k, size_t i, size_t j) -> size_t {
      const bool big = static_cast<int>(k) == huge;
      if (ops[k].cols != 0) return i + j * (big ? kHuge : ops[k].rows);
      return (backwards ? ops[k].rows - 1 - i : i) * (big ? kHuge : 1);
    };

    Reservation memory(
        huge < 0 ? 1
                 : static_cast<size_t>(uint64_t{kStrideN} * kHuge * sizeof(T)));
    ASSERT_LE(huge < 0 ? 0 : std::max(ops[huge].rows, ops[huge].cols),
              kStrideN);
    if (memory.base() == nullptr) {
      GTEST_SKIP() << "cannot reserve the address space";
    }
    for (size_t k = 0; k < count; ++k) {
      const bool big = static_cast<int>(k) == huge;
      const size_t r = ops[k].rows, c = std::max(ops[k].cols, 1);
      ld[k] = ops[k].cols != 0 ? (big ? kHuge : ops[k].rows)
                               : (big ? kHuge : 1) * (backwards ? -1 : 1);
      if (big) {
        ptr[k] = reinterpret_cast<T*>(memory.base());
        for (size_t j = 0; j < c; ++j) {
          if (ops[k].cols != 0) {
            ASSERT_TRUE(
                memory.Commit(offset(k, 0, j) * sizeof(T), r * sizeof(T)));
          } else {
            for (size_t i = 0; i < r; ++i) {
              ASSERT_TRUE(
                  memory.Commit(offset(k, i, 0) * sizeof(T), sizeof(T)));
            }
          }
        }
      } else {
        ptr[k] = data[k].data();
      }
      for (size_t j = 0; j < c; ++j) {
        for (size_t i = 0; i < r; ++i) {
          ptr[k][offset(k, i, j)] = init[k][i + j * r];
        }
      }
    }

    call(ptr.data(), ld.data());

    // Gather the results in logical order.
    std::vector<std::vector<T>> result(count);
    for (size_t k = 0; k < count; ++k) {
      const size_t r = ops[k].rows, c = std::max(ops[k].cols, 1);
      result[k].resize(r * c);
      for (size_t j = 0; j < c; ++j) {
        for (size_t i = 0; i < r; ++i) {
          result[k][i + j * r] = ptr[k][offset(k, i, j)];
        }
      }
    }
    if (huge < 0) {
      compact = result;
      continue;
    }
    const double tol = Eps<T>() < 1e-10 ? 1e-9 : 2e-3;
    for (size_t k = 0; k < count; ++k) {
      double scale = 1, worst = 0;
      for (const T& v : compact[k]) scale = std::max(scale, Abs(v));
      for (size_t i = 0; i < compact[k].size(); ++i) {
        const double d = Abs(result[k][i] - compact[k][i]);
        if (!(d <= worst)) worst = d;  // also keeps NaN
      }
      EXPECT_LE(worst, tol * scale)
          << name << ": result " << k << " differs with operand " << huge
          << " strided" << (backwards ? ", backwards" : "");
    }
  }
}

}  // namespace hwyblas_test

#endif  // HWYBLAS_TESTS_LARGE_STRIDE_UTIL_H_
