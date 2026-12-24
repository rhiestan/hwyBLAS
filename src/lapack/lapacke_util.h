// The shared parts of the LAPACKE functions (lapacke*.cc): the reference
// LAPACKE's utilities (NaN checks, transposes) as templates over the four
// precisions, and the helpers that do what all functions do:
//  - CallWork: the body of the LAPACKE_xyyzzz_work functions. In row-major
//    layout, it checks the leading dimensions, copies the matrices into
//    column-major temporaries (transposing them) and back, and adjusts INFO.
//  - WithWorkspace and WithWorkArray: the LAPACKE_xyyzzz functions of
//    routines with a workspace: a workspace query (for LWORK), then the
//    allocation.
//
// Derived from LAPACKE, Copyright (c) 2010, Intel Corp. (BSD license), and
// LAPACK, see LICENSE-LAPACK.
#ifndef HWYBLAS_SRC_LAPACK_LAPACKE_UTIL_H_
#define HWYBLAS_SRC_LAPACK_LAPACKE_UTIL_H_

#include <stddef.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>

#include "hwyblas/lapacke.h"
#include "src/lapack/lapack_common.h"

namespace hwyblas {
namespace lapacke {

using lapack::RealOrComplex;
using lapack::RoutineName;

// ---------------------------------------------------------------------------
// Utilities (LAPACKE's utils/)

inline bool ValidLayout(int matrix_layout) {
  return matrix_layout == LAPACK_COL_MAJOR || matrix_layout == LAPACK_ROW_MAJOR;
}

template <typename T>
bool IsNan(const T& x) {
  if constexpr (IsComplex<T>::value) {
    return std::isnan(x.real()) || std::isnan(x.imag());
  } else {
    return std::isnan(x);
  }
}

// LAPACKE_x_nancheck: whether the vector x (n elements with increment incx;
// only x[0] for incx = 0) contains a NaN.
template <typename T>
bool VectorNancheck(lapack_int n, const T* x, lapack_int incx) {
  if (incx == 0) return IsNan(x[0]);
  const lapack_int inc = incx > 0 ? incx : -incx;
  const ptrdiff_t end = static_cast<ptrdiff_t>(n) * inc;
  for (ptrdiff_t i = 0; i < end; i += inc) {
    if (IsNan(x[i])) return true;
  }
  return false;
}

// LAPACKE_xge_nancheck: whether the m x n matrix A (in the given layout)
// contains a NaN. Like the reference, it looks at most at lda rows (columns
// for row-major A).
template <typename T>
bool GeNancheck(int matrix_layout, lapack_int m, lapack_int n, const T* a,
                lapack_int lda) {
  if (a == nullptr) return false;
  if (matrix_layout == LAPACK_COL_MAJOR) {
    for (lapack_int j = 0; j < n; ++j) {
      for (lapack_int i = 0; i < std::min(m, lda); ++i) {
        if (IsNan(a[i + static_cast<size_t>(j) * lda])) return true;
      }
    }
  } else if (matrix_layout == LAPACK_ROW_MAJOR) {
    for (lapack_int i = 0; i < m; ++i) {
      for (lapack_int j = 0; j < std::min(n, lda); ++j) {
        if (IsNan(a[static_cast<size_t>(i) * lda + j])) return true;
      }
    }
  }
  return false;
}

// LAPACKE_xtr_nancheck: whether the triangle uplo ('U' or 'L') of the
// n x n matrix A contains a NaN; without the diagonal for diag = 'U'.
// Returns false for invalid arguments.
template <typename T>
bool TrNancheck(int matrix_layout, char uplo, char diag, lapack_int n,
                const T* a, lapack_int lda) {
  if (a == nullptr) return false;
  const bool colmaj = (matrix_layout == LAPACK_COL_MAJOR);
  const bool lower = lapack::Lsame(uplo, 'L');
  const bool unit = lapack::Lsame(diag, 'U');
  if ((!colmaj && matrix_layout != LAPACK_ROW_MAJOR) ||
      (!lower && !lapack::Lsame(uplo, 'U')) ||
      (!unit && !lapack::Lsame(diag, 'N'))) {
    // Just exit if any of input parameters are wrong.
    return false;
  }
  // If unit, then don't touch diagonal, start from 1st column or row.
  const lapack_int st = unit ? 1 : 0;
  // Column-major upper and row-major lower are the same, and so are
  // column-major lower and row-major upper.
  if (colmaj != lower) {
    for (lapack_int j = st; j < n; ++j) {
      for (lapack_int i = 0; i < std::min(j + 1 - st, lda); ++i) {
        if (IsNan(a[i + static_cast<size_t>(j) * lda])) return true;
      }
    }
  } else {
    for (lapack_int j = 0; j < n - st; ++j) {
      for (lapack_int i = j + st; i < std::min(n, lda); ++i) {
        if (IsNan(a[i + static_cast<size_t>(j) * lda])) return true;
      }
    }
  }
  return false;
}

// LAPACKE_xtz_nancheck: whether the m x n trapezoidal matrix A contains a
// NaN: its triangle uplo (without the diagonal for diag = 'U') at the front
// (direct = 'F') or back ('B'), and the rectangular rest. Returns false for
// invalid arguments.
template <typename T>
bool TzNancheck(int matrix_layout, char direct, char uplo, char diag,
                lapack_int m, lapack_int n, const T* a, lapack_int lda) {
  if (a == nullptr) return false;
  const bool colmaj = (matrix_layout == LAPACK_COL_MAJOR);
  const bool front = lapack::Lsame(direct, 'F');
  const bool lower = lapack::Lsame(uplo, 'L');
  const bool unit = lapack::Lsame(diag, 'U');
  if ((!colmaj && matrix_layout != LAPACK_ROW_MAJOR) ||
      (!front && !lapack::Lsame(direct, 'B')) ||
      (!lower && !lapack::Lsame(uplo, 'U')) ||
      (!unit && !lapack::Lsame(diag, 'N'))) {
    // Just exit if any of input parameters are wrong.
    return false;
  }
  // Initial offsets and sizes of triangular and rectangular parts.
  const lapack_int tri_n = std::min(m, n);
  const lapack_int rect_m = m > n ? m - n : m;
  const lapack_int rect_n = n > m ? n - m : n;
  // Offset of k rows (along_ld false: k elements, else k leading dimensions).
  const auto offset = [lda](lapack_int k, bool along_ld) {
    return static_cast<ptrdiff_t>(k) * (along_ld ? lda : 1);
  };
  ptrdiff_t tri_offset = 0;
  ptrdiff_t rect_offset = -1;
  // Fix offsets depending on the shape of the matrix.
  if (front) {
    if (lower && m > n) {
      rect_offset = offset(tri_n, !colmaj);
    } else if (!lower && n > m) {
      rect_offset = offset(tri_n, colmaj);
    }
  } else {
    if (m > n) {
      tri_offset = offset(rect_m, !colmaj);
      if (!lower) rect_offset = 0;
    } else if (n > m) {
      tri_offset = offset(rect_n, colmaj);
      if (lower) rect_offset = 0;
    }
  }
  // Check rectangular part.
  if (rect_offset >= 0 &&
      GeNancheck(matrix_layout, rect_m, rect_n, a + rect_offset, lda)) {
    return true;
  }
  // Check triangular part.
  return TrNancheck(matrix_layout, uplo, diag, tri_n, a + tri_offset, lda);
}

// LAPACKE_xpo_nancheck: the triangle uplo of the symmetric (Hermitian)
// matrix A.
template <typename T>
bool PoNancheck(int matrix_layout, char uplo, lapack_int n, const T* a,
                lapack_int lda) {
  return TrNancheck(matrix_layout, uplo, 'N', n, a, lda);
}

// LAPACKE_xgb_nancheck: whether the m x n band matrix A with kl
// subdiagonals and ku superdiagonals contains a NaN. A is in band storage:
// column-major, A(i, j) in ab[ku+i-j + j*ldab]; row-major, the transpose,
// ab[(ku+i-j)*ldab + j].
template <typename T>
bool GbNancheck(int matrix_layout, lapack_int m, lapack_int n, lapack_int kl,
                lapack_int ku, const T* ab, lapack_int ldab) {
  if (ab == nullptr) return false;
  const bool colmaj = matrix_layout == LAPACK_COL_MAJOR;
  if (!colmaj && matrix_layout != LAPACK_ROW_MAJOR) return false;
  for (lapack_int j = 0; j < n; ++j) {
    for (lapack_int i = std::max<lapack_int>(ku - j, 0);
         i < std::min(m + ku - j, kl + ku + 1); ++i) {
      if (IsNan(colmaj ? ab[i + static_cast<size_t>(j) * ldab]
                       : ab[static_cast<size_t>(i) * ldab + j])) {
        return true;
      }
    }
  }
  return false;
}

// LAPACKE_xpb_nancheck: the symmetric (Hermitian) band matrix of order n
// with kd super- (uplo = 'U') or subdiagonals ('L'). Returns false for an
// invalid uplo.
template <typename T>
bool PbNancheck(int matrix_layout, char uplo, lapack_int n, lapack_int kd,
                const T* ab, lapack_int ldab) {
  if (lapack::Lsame(uplo, 'U')) {
    return GbNancheck(matrix_layout, n, n, 0, kd, ab, ldab);
  } else if (lapack::Lsame(uplo, 'L')) {
    return GbNancheck(matrix_layout, n, n, kd, 0, ab, ldab);
  }
  return false;
}

// LAPACKE_xtb_nancheck: the triangular band matrix of order n with kd super-
// (uplo = 'U') or subdiagonals ('L'); without the diagonal for diag = 'U'.
// Returns false for invalid arguments.
template <typename T>
bool TbNancheck(int matrix_layout, char uplo, char diag, lapack_int n,
                lapack_int kd, const T* ab, lapack_int ldab) {
  const bool upper = lapack::Lsame(uplo, 'U');
  const bool unit = lapack::Lsame(diag, 'U');
  if ((!upper && !lapack::Lsame(uplo, 'L')) ||
      (!unit && !lapack::Lsame(diag, 'N'))) {
    return false;
  }
  if (!unit) return PbNancheck(matrix_layout, uplo, n, kd, ab, ldab);
  // The band of order n - 1 beside the diagonal.
  const bool column = matrix_layout == LAPACK_COL_MAJOR;
  const ptrdiff_t offset = upper == column ? ldab : 1;
  return GbNancheck(matrix_layout, n - 1, n - 1, upper ? 0 : kd - 1,
                    upper ? kd - 1 : 0, ab + offset, ldab);
}

// LAPACKE_xpp_nancheck: the n * (n + 1) / 2 elements of a packed matrix.
template <typename T>
bool PpNancheck(lapack_int n, const T* ap) {
  return VectorNancheck(n * (n + 1) / 2, ap, 1);
}

// The position of element (i, j) (0-based) of the triangle `upper` of an n x n
// matrix in column-major packed storage; row-major packed storage holds (i, j)
// where column-major storage of the other triangle holds (j, i).
inline ptrdiff_t PackedIndex(bool upper, ptrdiff_t n, ptrdiff_t i,
                             ptrdiff_t j) {
  return upper ? i + j * (j + 1) / 2 : i + j * (2 * n - j - 1) / 2;
}

// LAPACKE_xtp_nancheck: like PpNancheck, without the diagonal for diag = 'U'.
// Returns false for invalid arguments.
template <typename T>
bool TpNancheck(int matrix_layout, char uplo, char diag, lapack_int n,
                const T* ap) {
  const bool upper = lapack::Lsame(uplo, 'U');
  const bool unit = lapack::Lsame(diag, 'U');
  if ((!upper && !lapack::Lsame(uplo, 'L')) ||
      (!unit && !lapack::Lsame(diag, 'N'))) {
    return false;
  }
  if (!unit) return PpNancheck(n, ap);
  const bool column = matrix_layout == LAPACK_COL_MAJOR;
  for (lapack_int j = 0; j < n; ++j) {
    for (lapack_int i = upper ? 0 : j + 1; i < (upper ? j : n); ++i) {
      const ptrdiff_t k =
          column ? PackedIndex(upper, n, i, j) : PackedIndex(!upper, n, j, i);
      if (IsNan(ap[k])) return true;
    }
  }
  return false;
}

// LAPACKE_xpp_trans: copies the packed triangle `uplo` of an n x n matrix in
// the given layout to the other layout. Does nothing for an invalid uplo.
template <typename T>
void PpTrans(int matrix_layout, char uplo, lapack_int n, const T* in, T* out) {
  const bool upper = lapack::Lsame(uplo, 'U');
  if (!upper && !lapack::Lsame(uplo, 'L')) return;
  const bool column = matrix_layout == LAPACK_COL_MAJOR;
  for (lapack_int j = 0; j < n; ++j) {
    for (lapack_int i = upper ? 0 : j; i < (upper ? j + 1 : n); ++i) {
      const ptrdiff_t c = PackedIndex(upper, n, i, j);
      const ptrdiff_t r = PackedIndex(!upper, n, j, i);
      out[column ? r : c] = in[column ? c : r];
    }
  }
}

// LAPACKE_xge_trans: copies the transpose of the m x n matrix `in` (in the
// given layout) to `out`, which then holds it in the other layout. In case
// of incorrect m, n, ldin or ldout it does nothing (or copies less).
template <typename T>
void GeTrans(int matrix_layout, lapack_int m, lapack_int n, const T* in,
             lapack_int ldin, T* out, lapack_int ldout) {
  if (in == nullptr || out == nullptr) return;
  lapack_int x, y;
  if (matrix_layout == LAPACK_COL_MAJOR) {
    x = n;
    y = m;
  } else if (matrix_layout == LAPACK_ROW_MAJOR) {
    x = m;
    y = n;
  } else {
    return;  // unknown input layout
  }
  for (lapack_int i = 0; i < std::min(y, ldin); ++i) {
    for (lapack_int j = 0; j < std::min(x, ldout); ++j) {
      out[static_cast<size_t>(i) * ldout + j] =
          in[static_cast<size_t>(j) * ldin + i];
    }
  }
}

// LAPACKE_xtr_trans: like GeTrans, for the triangle uplo of the n x n
// matrix `in` (without the diagonal for diag = 'U'). Does nothing for
// invalid arguments.
template <typename T>
void TrTrans(int matrix_layout, char uplo, char diag, lapack_int n, const T* in,
             lapack_int ldin, T* out, lapack_int ldout) {
  if (in == nullptr || out == nullptr) return;
  const bool colmaj = (matrix_layout == LAPACK_COL_MAJOR);
  const bool lower = lapack::Lsame(uplo, 'L');
  const bool unit = lapack::Lsame(diag, 'U');
  if ((!colmaj && matrix_layout != LAPACK_ROW_MAJOR) ||
      (!lower && !lapack::Lsame(uplo, 'U')) ||
      (!unit && !lapack::Lsame(diag, 'N'))) {
    // Just exit if any of input parameters are wrong.
    return;
  }
  // If unit, then don't touch diagonal, start from 1st column or row.
  const lapack_int st = unit ? 1 : 0;
  // Column-major upper and row-major lower are the same, and so are
  // column-major lower and row-major upper.
  if (colmaj != lower) {
    for (lapack_int j = st; j < std::min(n, ldout); ++j) {
      for (lapack_int i = 0; i < std::min(j + 1 - st, ldin); ++i) {
        out[j + static_cast<size_t>(i) * ldout] =
            in[i + static_cast<size_t>(j) * ldin];
      }
    }
  } else {
    for (lapack_int j = 0; j < std::min(n - st, ldout); ++j) {
      for (lapack_int i = j + st; i < std::min(n, ldin); ++i) {
        out[j + static_cast<size_t>(i) * ldout] =
            in[i + static_cast<size_t>(j) * ldin];
      }
    }
  }
}

// LAPACKE_xgb_trans: like GeTrans, for the band storage of the m x n band
// matrix `in` with kl subdiagonals and ku superdiagonals (see GbNancheck).
// Like the reference, it copies at most ldin rows of a column-major `in`
// (ldout of a column-major `out`) and min(n, ldout) columns (min(n, ldin)).
template <typename T>
void GbTrans(int matrix_layout, lapack_int m, lapack_int n, lapack_int kl,
             lapack_int ku, const T* in, lapack_int ldin, T* out,
             lapack_int ldout) {
  if (in == nullptr || out == nullptr) return;
  if (matrix_layout == LAPACK_COL_MAJOR) {
    for (lapack_int j = 0; j < std::min(ldout, n); ++j) {
      for (lapack_int i = std::max<lapack_int>(ku - j, 0);
           i < std::min({ldin, m + ku - j, kl + ku + 1}); ++i) {
        out[static_cast<size_t>(i) * ldout + j] =
            in[i + static_cast<size_t>(j) * ldin];
      }
    }
  } else if (matrix_layout == LAPACK_ROW_MAJOR) {
    for (lapack_int j = 0; j < std::min(n, ldin); ++j) {
      for (lapack_int i = std::max<lapack_int>(ku - j, 0);
           i < std::min({ldout, m + ku - j, kl + ku + 1}); ++i) {
        out[i + static_cast<size_t>(j) * ldout] =
            in[static_cast<size_t>(i) * ldin + j];
      }
    }
  }
}

// The function names of the error messages, e.g. Name<double>("getrf") =
// "LAPACKE_dgetrf".
template <typename T>
std::string Name(const char* rest) {
  std::string name = RoutineName::Of<T>(rest).c_str();
  for (char& c : name) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return "LAPACKE_" + name;
}

inline void Xerbla(const std::string& name, lapack_int info) {
  LAPACKE_xerbla(name.c_str(), info);
}

// ---------------------------------------------------------------------------
// The common parts of the functions

// A matrix argument of a LAPACKE_xyyzzz_work function. In row-major layout,
// the LAPACK routine gets a column-major copy (rows x cols, as the routine
// sees the matrix).
template <typename T>
struct MatrixArg {
  T* data;
  lapack_int rows;
  lapack_int cols;
  lapack_int ld;
  // INFO (minus the position of ld) if ld < cols in row-major layout.
  lapack_int ld_info;
  // Whether the routine reads the matrix (it is copied in) and writes it
  // (it is copied back). A matrix that is only read may be const; its
  // const is cast away only to keep one type for all arguments.
  bool in = true;
  bool out = true;
  // 'U' or 'L': only this triangle of the n x n matrix is copied
  // (LAPACKE_xtr_trans), as for xPOTRF; otherwise all of it.
  char uplo = 'G';
  // Whether all of the matrix is copied back, also with uplo 'U' or 'L'
  // (e.g. the eigenvectors of xSYEV that overwrite A).
  bool out_general = false;
  // false: the routine does not reference the matrix (e.g. Z of xSTEQR for
  // COMPZ = 'N'), which then gets no temporary (a null pointer).
  bool used = true;
  // For uplo 'B': a band matrix of band_m rows (and cols columns) with kl
  // subdiagonals and ku superdiagonals, in band storage of rows = kl+ku+1
  // rows (LAPACKE_xgb_trans).
  lapack_int band_m = 0;
  lapack_int kl = 0;
  lapack_int ku = 0;
  // false: ld is not checked in row-major layout either (Q of xTREXC for
  // COMPQ = 'N').
  bool check_ld = true;
  // Not 0: a packed matrix of order band_m with the triangle 'U' or 'L'
  // (LAPACKE_xpp_trans).
  char packed = 0;
};

// A packed matrix argument (see MatrixArg::packed): the triangle uplo of an
// n x n matrix.
template <typename T>
MatrixArg<T> Packed(T* ap, char uplo, lapack_int n) {
  const lapack_int size = n > 0 ? n * (n + 1) / 2 : 1;
  MatrixArg<T> arg{ap, size, 1, size, 0};
  arg.packed = uplo;
  arg.band_m = n;
  arg.check_ld = false;
  return arg;
}

// A matrix that the routine only reads.
template <typename T>
MatrixArg<T> Input(const T* a, lapack_int rows, lapack_int cols, lapack_int ld,
                   lapack_int ld_info) {
  return {const_cast<T*>(a), rows, cols, ld, ld_info, true, false};
}

// A band matrix argument (see MatrixArg::band_m): the m x n matrix with
// kl subdiagonals and ku superdiagonals in band storage `ab` (ldab).
template <typename T>
MatrixArg<T> Band(T* ab, lapack_int m, lapack_int n, lapack_int kl,
                  lapack_int ku, lapack_int ldab, lapack_int ld_info) {
  MatrixArg<T> arg{ab, kl + ku + 1, n, ldab, ld_info};
  arg.uplo = 'B';
  arg.band_m = m;
  arg.kl = kl;
  arg.ku = ku;
  return arg;
}

// The symmetric (Hermitian) band matrix of order n with kd super- (uplo =
// 'U') or subdiagonals ('L'), as LAPACKE_xpb_trans copies it.
template <typename T>
MatrixArg<T> SymmetricBand(T* ab, char uplo, lapack_int n, lapack_int kd,
                           lapack_int ldab, lapack_int ld_info) {
  const bool upper = lapack::Lsame(uplo, 'U');
  MatrixArg<T> arg =
      Band(ab, n, n, upper ? 0 : kd, upper ? kd : 0, ldab, ld_info);
  // LAPACKE_xpb_trans copies nothing for an invalid uplo.
  if (!upper && !lapack::Lsame(uplo, 'L')) arg.band_m = 0;
  return arg;
}

template <typename T>
void Transpose(int matrix_layout, const MatrixArg<T>& arg, const T* in,
               lapack_int ldin, T* out, lapack_int ldout) {
  const bool back = matrix_layout == LAPACK_COL_MAJOR;
  if (arg.packed != 0) {
    PpTrans(matrix_layout, arg.packed, arg.band_m, in, out);
  } else if (arg.uplo == 'B') {
    GbTrans(matrix_layout, arg.band_m, arg.cols, arg.kl, arg.ku, in, ldin, out,
            ldout);
  } else if ((arg.uplo == 'U' || arg.uplo == 'L') &&
             !(back && arg.out_general)) {
    TrTrans(matrix_layout, arg.uplo, 'N', arg.rows, in, ldin, out, ldout);
  } else {
    GeTrans(matrix_layout, arg.rows, arg.cols, in, ldin, out, ldout);
  }
}

// The body of a LAPACKE_xyyzzz_work function `name`: calls
// lapack(a, ld), which calls the LAPACK routine with the matrices a[i] and
// their leading dimensions ld[i] and returns INFO, and adjusts INFO (minus
// one for an invalid argument: matrix_layout is the first one).
//
// In row-major layout, it first checks the leading dimensions, then copies
// the matrices into column-major temporaries, and back after the call. A
// workspace query (`query`) gets the caller's matrices (with the leading
// dimensions of the temporaries), as in the reference.
template <typename T, size_t N, typename Lapack>
lapack_int CallWork(int matrix_layout, const std::string& name, bool query,
                    const std::array<MatrixArg<T>, N>& args,
                    const Lapack& lapack) {
  std::array<T*, N> a{};
  std::array<lapack_int, N> ld{};
  if (matrix_layout == LAPACK_COL_MAJOR) {
    // Call LAPACK function and adjust info.
    for (size_t i = 0; i < N; ++i) {
      a[i] = args[i].data;
      ld[i] = args[i].ld;
    }
    const lapack_int info = lapack(a, ld);
    return info < 0 ? info - 1 : info;
  }
  if (matrix_layout != LAPACK_ROW_MAJOR) {
    Xerbla(name, -1);
    return -1;
  }

  // Check leading dimension(s).
  for (const MatrixArg<T>& arg : args) {
    if (arg.check_ld && arg.ld < arg.cols) {
      Xerbla(name, arg.ld_info);
      return arg.ld_info;
    }
  }
  for (size_t i = 0; i < N; ++i) {
    ld[i] = std::max<lapack_int>(1, args[i].rows);
  }
  // Query optimal working array(s) size if requested.
  if (query) {
    for (size_t i = 0; i < N; ++i) a[i] = args[i].data;
    const lapack_int info = lapack(a, ld);
    return info < 0 ? info - 1 : info;
  }

  // Allocate memory for temporary array(s).
  const auto free_all = [&a] {
    for (T* p : a) free(p);
  };
  for (size_t i = 0; i < N; ++i) {
    if (!args[i].used) continue;
    a[i] = static_cast<T*>(malloc(sizeof(T) * static_cast<size_t>(ld[i]) *
                                  std::max<lapack_int>(1, args[i].cols)));
    if (a[i] == nullptr) {
      free_all();
      Xerbla(name, LAPACK_TRANSPOSE_MEMORY_ERROR);
      return LAPACK_TRANSPOSE_MEMORY_ERROR;
    }
  }
  // Transpose input matrices.
  for (size_t i = 0; i < N; ++i) {
    if (args[i].used && args[i].in) {
      Transpose(LAPACK_ROW_MAJOR, args[i], args[i].data, args[i].ld, a[i],
                ld[i]);
    }
  }
  // Call LAPACK function and adjust info.
  lapack_int info = lapack(a, ld);
  if (info < 0) info = info - 1;
  // Transpose output matrices.
  for (size_t i = 0; i < N; ++i) {
    if (args[i].used && args[i].out) {
      Transpose(LAPACK_COL_MAJOR, args[i], a[i], ld[i], args[i].data,
                args[i].ld);
    }
  }
  // Release memory and exit.
  free_all();
  return info;
}

// The rest of a LAPACKE_xyyzzz function `name` after its NaN checks, for a
// routine with a workspace: work(work, lwork) calls LAPACKE_xyyzzz_work.
// Queries the optimal workspace size, allocates it and calls work.
template <typename T, typename Work>
lapack_int WithWorkspace(const std::string& name, const Work& work) {
  // Query optimal working array(s) size.
  T work_query = T(0);
  lapack_int info = work(&work_query, -1);
  if (info != 0) return info;
  const lapack_int lwork = static_cast<lapack_int>(std::real(work_query));
  // Allocate memory for work arrays.
  // At least one element: some routines report 0 and still write WORK(1)
  // (e.g. complex xSYSV_AA with N = 0).
  const size_t size = lwork == 0 ? 1 : static_cast<size_t>(lwork);
  T* buffer = static_cast<T*>(malloc(sizeof(T) * size));
  if (buffer == nullptr) {
    Xerbla(name, LAPACK_WORK_MEMORY_ERROR);
    return LAPACK_WORK_MEMORY_ERROR;
  }
  // Call middle-level interface.
  info = work(buffer, lwork);
  // Release memory and exit.
  free(buffer);
  return info;
}

// The rest of a LAPACKE_xyyzzz function `name` for a routine with a work
// array of `size` elements (e.g. xGEQR2): allocates it and calls
// work(work).
template <typename T, typename Work>
lapack_int WithWorkArray(const std::string& name, size_t size,
                         const Work& work) {
  // Allocate memory for working array(s).
  T* buffer = static_cast<T*>(malloc(sizeof(T) * (size == 0 ? 1 : size)));
  if (buffer == nullptr) {
    Xerbla(name, LAPACK_WORK_MEMORY_ERROR);
    return LAPACK_WORK_MEMORY_ERROR;
  }
  // Call middle-level interface.
  const lapack_int info = work(buffer);
  // Release memory and exit.
  free(buffer);
  return info;
}

// Allocates the work arrays of a routine whose real version takes WORK
// (real_size elements) and IWORK (int_size), and its complex version WORK
// (complex_size) and RWORK (rwork_size), and calls f(work, rwork, iwork)
// with null pointers for the arrays that T's routine does not take.
template <typename T, typename F>
lapack_int WithWork(const std::string& name, lapack_int real_size,
                    lapack_int int_size, lapack_int complex_size,
                    lapack_int rwork_size, const F& f) {
  using R = RealT<T>;
  if constexpr (IsComplex<T>::value) {
    return WithWorkArray<R>(
        name, std::max<lapack_int>(1, rwork_size), [&](R* rwork) {
          return WithWorkArray<T>(
              name, std::max<lapack_int>(1, complex_size), [&](T* work) {
                return f(work, rwork, static_cast<lapack_int*>(nullptr));
              });
        });
  } else {
    return WithWorkArray<lapack_int>(
        name, std::max<lapack_int>(1, int_size), [&](lapack_int* iwork) {
          return WithWorkArray<T>(
              name, std::max<lapack_int>(1, real_size), [&](T* work) {
                return f(work, static_cast<R*>(nullptr), iwork);
              });
        });
  }
}

// The rest of a LAPACKE_xyyzzz function `name` for a routine with WORK,
// IWORK and, for complex T, RWORK, whose sizes it returns in a workspace
// query: work(work, lwork, rwork, lrwork, iwork, liwork) calls
// LAPACKE_xyyzzz_work. Queries the sizes, allocates the arrays and calls
// work (for real T with a null RWORK).
template <typename T, typename Work>
lapack_int WithWorkspaces(const std::string& name, const Work& work) {
  using R = RealT<T>;
  // Query optimal working array(s) size.
  T work_query = T(0);
  R rwork_query = R(0);
  lapack_int iwork_query = 0;
  lapack_int info =
      work(&work_query, -1, &rwork_query, -1, &iwork_query, lapack_int{-1});
  if (info != 0) return info;
  const lapack_int liwork = iwork_query;
  const lapack_int lrwork = static_cast<lapack_int>(rwork_query);
  const lapack_int lwork = static_cast<lapack_int>(std::real(work_query));
  // Allocate memory for work arrays and call middle-level interface.
  return WithWorkArray<lapack_int>(name, liwork, [&](lapack_int* iwork) {
    if constexpr (IsComplex<T>::value) {
      return WithWorkArray<R>(name, lrwork, [&](R* rwork) {
        return WithWorkArray<T>(name, lwork, [&](T* w) {
          return work(w, lwork, rwork, lrwork, iwork, liwork);
        });
      });
    } else {
      return WithWorkArray<T>(name, lwork, [&](T* w) {
        return work(w, lwork, static_cast<R*>(nullptr), lapack_int{0}, iwork,
                    liwork);
      });
    }
  });
}

// The n x n eigenvector (or Schur vector) matrix V of xGEEV, xGEEVX,
// xGGEV and xGGES, which the routine only writes, if wanted. LDV is checked in
// row-major layout as in the reference: ldv >= 1, and ldv >= n if the vectors
// are wanted.
template <typename T>
MatrixArg<T> Eigenvectors(T* v, lapack_int n, lapack_int ldv, bool wanted,
                          lapack_int ld_info) {
  MatrixArg<T> arg{v, n, wanted ? std::max<lapack_int>(1, n) : 1, ldv, ld_info};
  arg.in = false;
  arg.used = arg.out = wanted;
  return arg;
}

// Calls f with a work array of `size` elements of A if `needed`, else with
// a null pointer.
template <typename A, typename F>
lapack_int MaybeWithWorkArray(const std::string& name, bool needed,
                              lapack_int size, const F& f) {
  if (!needed) return f(static_cast<A*>(nullptr));
  return WithWorkArray<A>(name, size, f);
}

// A matrix that the routine reads if `in` and writes if `out` (and does not
// reference otherwise), e.g. Q of xGGHRD: read for COMPQ = 'V', written
// for 'I' or 'V'.
template <typename T>
MatrixArg<T> Optional(T* a, lapack_int rows, lapack_int cols, lapack_int ld,
                      lapack_int ld_info, bool in, bool out) {
  MatrixArg<T> arg{a, rows, cols, ld, ld_info};
  arg.in = in;
  arg.out = out;
  arg.used = in || out;
  return arg;
}

// A triangular matrix argument: only the triangle uplo is transposed.
template <typename T>
MatrixArg<T> Triangle(MatrixArg<T> arg, char uplo) {
  arg.uplo = lapack::Lsame(uplo, 'U') ? 'U' : 'L';
  return arg;
}

// Whether the NaN checks are on (LAPACKE_get_nancheck).
inline bool NanCheck() { return LAPACKE_get_nancheck() != 0; }

}  // namespace lapacke
}  // namespace hwyblas

#endif  // HWYBLAS_SRC_LAPACK_LAPACKE_UTIL_H_
