add_library(hwyblas
  band_packed.cc
  cblas.cc
  common.cc
  gemm.cc
  gemv.cc
  level1.cc
  level2.cc
  level3.cc
  matcopy.cc
  trsm.cc
)
add_library(hwyblas::hwyblas ALIAS hwyblas)

# LAPACK, ported from the reference implementation (see src/lapack/).
if(HWYBLAS_LAPACK)
  target_sources(hwyblas PRIVATE
    lapack/auxiliary.cc
    lapack/environment.cc
    lapack/factor_kernels.cc
    lapack/gesvx.cc
    lapack/rotation_kernels.cc
    lapack/bdsdc.cc
    lapack/gbsv.cc
    lapack/bdsqr.cc
    lapack/bidiagonal.cc
    lapack/gels.cc
    lapack/gelsd.cc
    lapack/geqp3.cc
    lapack/geqrf.cc
    lapack/geqrt.cc
    lapack/gglse.cc
    lapack/gghrd.cc
    lapack/gtsv.cc
    lapack/gesdd.cc
    lapack/gesvd.cc
    lapack/gees.cc
    lapack/geev.cc
    lapack/ggev.cc
    lapack/ggsvd3.cc
    lapack/getrf.cc
    lapack/hessenberg.cc
    lapack/hgeqz.cc
    lapack/hseqr.cc
    lapack/householder.cc
    lapack/lapacke.cc
    lapack/lapacke_band.cc
    lapack/lapacke_geev.cc
    lapack/lapacke_ggev.cc
    lapack/lapacke_gels.cc
    lapack/lapacke_geqrt.cc
    lapack/lapacke_linear.cc
    lapack/lapacke_symmetric.cc
    lapack/lapacke_syevd.cc
    lapack/lapacke_syevr.cc
    lapack/lasq.cc
    lapack/norms.cc
    lapack/pbsv.cc
    lapack/posv.cc
    lapack/potrf.cc
    lapack/small_aux.cc
    lapack/lapacke_small.cc
    lapack/lapacke_packed.cc
    lapack/lapacke_band_drivers.cc
    lapack/band_aux.cc
    lapack/lapacke_sytrf_variants.cc
    lapack/sytrf_rook.cc
    lapack/sysv_rook.cc
    lapack/sytrf_rk.cc
    lapack/sysv_rk.cc
    lapack/sysv_aa.cc
    lapack/sytri2.cc
    lapack/packed_aux.cc
    lapack/ppsv.cc
    lapack/spsv.cc
    lapack/hpsv.cc
    lapack/tptrs.cc
    lapack/gbbrd.cc
    lapack/gbsvx.cc
    lapack/gtsvx.cc
    lapack/pbsvx.cc
    lapack/tbrfs.cc
    lapack/steqr.cc
    lapack/triangular.cc
    lapack/tzrzf.cc
    lapack/stebz.cc
    lapack/stedc.cc
    lapack/stemr.cc
    lapack/syev.cc
    lapack/syevd.cc
    lapack/syevr.cc
    lapack/syevx.cc
    lapack/tgevc.cc
    lapack/tgsen.cc
    lapack/sygv.cc
    lapack/sysv.cc
    lapack/sytrf.cc
    lapack/tridiagonal.cc
    lapack/trevc.cc
    lapack/trsen.cc
    lapack/trsna.cc
    lapack/ungqr.cc
    lapack/ungtr.cc
  )
endif()

# GCC -O3 if-converts loops with std::complex products, which makes the call
# to the NaN fallback (__mulsc3) unconditional: about 10x slower loops.
if(HWYBLAS_LAPACK AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  get_target_property(_srcs hwyblas SOURCES)
  list(FILTER _srcs INCLUDE REGEX "^lapack/")
  set_source_files_properties(${_srcs}
    PROPERTIES COMPILE_OPTIONS -fno-tree-loop-if-convert)
endif()

target_include_directories(hwyblas
  PUBLIC  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  # Highway's foreach_target re-includes sources as "src/<file>".
  PRIVATE ${PROJECT_SOURCE_DIR}
)
# hwyblas_options only applies to building hwyblas, not to its users (and
# is not exported).
target_link_libraries(hwyblas PRIVATE hwy::hwy
                                      $<BUILD_INTERFACE:hwyblas_options>)
target_compile_definitions(hwyblas
  PRIVATE HWYBLAS_BUILDING
  # Skip SIMD targets that bring no benefit for floating-point BLAS (they
  # would only cost compile time) and scalable-vector targets, which the
  # fixed-size micro-kernels do not support.
  PRIVATE "HWY_DISABLED_TARGETS=(HWY_SSSE3|HWY_AVX3_DL|HWY_AVX3_SPR|HWY_AVX10_2|HWY_SVE|HWY_SVE2|HWY_SVE_256|HWY_SVE2_128|HWY_RVV)"
)
if(BUILD_SHARED_LIBS)
  target_compile_definitions(hwyblas PRIVATE HWYBLAS_SHARED_BUILD)
endif()
set_target_properties(hwyblas PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
