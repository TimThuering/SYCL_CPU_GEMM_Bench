# Interface target `bench_flags`: everything that depends on the flow.
# Linked by all project targets, so every translation unit sees the same flags.

add_library(bench_flags INTERFACE)

separate_arguments(_arch_flags  UNIX_COMMAND "${ARCH_FLAGS}")
separate_arguments(_extra_flags UNIX_COMMAND "${SYCL_EXTRA_FLAGS}")

set(_sycl_flags "")
if(SYCL_IMPL STREQUAL "acpp")
  if(SYCL_TARGETS STREQUAL "")
    message(FATAL_ERROR "SYCL_IMPL=acpp requires SYCL_TARGETS (e.g. omp.accelerated, omp.library-only, generic)")
  endif()
  if(NOT CMAKE_CXX_COMPILER MATCHES "acpp")
    message(WARNING "SYCL_IMPL=acpp but CMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} does not look like acpp")
  endif()
  set(_sycl_flags "--acpp-targets=${SYCL_TARGETS}")
  target_compile_definitions(bench_flags INTERFACE BENCH_SYCL=1 BENCH_IMPL_ACPP=1)
  # library-only mode (no compiler support): nd_range kernels run on fibers (src/backend_sycl/arena.cpp)
  if(SYCL_TARGETS STREQUAL "omp.library-only")
    target_compile_definitions(bench_flags INTERFACE BENCH_ACPP_LIBRARY_ONLY=1)
  endif()

elseif(SYCL_IMPL STREQUAL "dpcpp")
  if(SYCL_TARGETS STREQUAL "")
    message(FATAL_ERROR "SYCL_IMPL=dpcpp requires SYCL_TARGETS (e.g. native_cpu, spir64)")
  endif()
  set(_sycl_flags "-fsycl" "-fsycl-targets=${SYCL_TARGETS}")
  target_compile_definitions(bench_flags INTERFACE BENCH_SYCL=1 BENCH_IMPL_DPCPP=1)
  # Native CPU with the Vecz vectorizer (on unless switched off): store order of the init kernels
  # (src/backend_sycl/arena.cpp)
  if(SYCL_TARGETS STREQUAL "native_cpu" AND NOT SYCL_EXTRA_FLAGS MATCHES "sycl-native-cpu-no-vecz")
    target_compile_definitions(bench_flags INTERFACE BENCH_NATIVE_CPU_VECZ=1)
  endif()

elseif(SYCL_IMPL STREQUAL "none")
  if(NOT SYCL_TARGETS STREQUAL "")
    message(WARNING "SYCL_TARGETS is ignored for SYCL_IMPL=none")
  endif()
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(bench_flags INTERFACE OpenMP::OpenMP_CXX)
  target_compile_definitions(bench_flags INTERFACE BENCH_SYCL=0 BENCH_IMPL_NONE=1)

elseif(SYCL_IMPL STREQUAL "none_opencl")
  if(NOT SYCL_TARGETS STREQUAL "")
    message(WARNING "SYCL_TARGETS is ignored for SYCL_IMPL=none_opencl")
  endif()
  # Headers: those of the PoCL installation ($POCL_ROOT, set by the pocl module) if available, so they
  # match the runtime and are the same on every machine (searched there exclusively first; otherwise
  # e.g. a loader module in CMAKE_PREFIX_PATH would win), else the standard locations.
  # Library: the ICD loader (libOpenCL); systems without the unversioned development symlink only
  # have libOpenCL.so.1.
  if(DEFINED ENV{POCL_ROOT})
    find_path(OpenCL_INCLUDE_DIR NAMES CL/cl.h PATHS "$ENV{POCL_ROOT}/include" NO_DEFAULT_PATH)
  endif()
  find_path(OpenCL_INCLUDE_DIR NAMES CL/cl.h)
  find_library(OpenCL_LIBRARY NAMES OpenCL libOpenCL.so.1)
  find_package(OpenCL 3.0 REQUIRED)
  target_link_libraries(bench_flags INTERFACE OpenCL::OpenCL)
  target_compile_definitions(bench_flags INTERFACE BENCH_SYCL=0 BENCH_IMPL_OPENCL=1
                                                   CL_TARGET_OPENCL_VERSION=300)

else()
  message(FATAL_ERROR "Unknown SYCL_IMPL='${SYCL_IMPL}' (expected acpp | dpcpp | none | none_opencl)")
endif()

# SYCL_EXTRA_FLAGS and ARCH_FLAGS are passed as one option group each ("SHELL:"): CMake de-duplicates single options
# across the list, which removed the host -march when the same -march also appeared in a device option pair such as
# "-Xsycl-target-frontend=native_cpu -march=..." (DPC++ Native CPU: host code then without -march, I-07). Groups are
# only compared as a whole, so the command line is exactly _sycl_flags, SYCL_EXTRA_FLAGS, ARCH_FLAGS.
set(_flag_groups ${_sycl_flags})
if(_extra_flags)
  list(APPEND _flag_groups "SHELL:${SYCL_EXTRA_FLAGS}")
endif()
if(_arch_flags)
  list(APPEND _flag_groups "SHELL:${ARCH_FLAGS}")
endif()
target_compile_options(bench_flags INTERFACE ${_flag_groups})
target_link_options(bench_flags    INTERFACE ${_flag_groups})

target_compile_definitions(bench_flags INTERFACE
  GEMM_MR=${GEMM_MR}
  GEMM_NR=${GEMM_NR}
  GEMM_KC=${GEMM_KC}
  GEMM_MC=${GEMM_MC}
  BENCH_VEC_VARIANTS=$<BOOL:${BENCH_VEC_VARIANTS}>
)

# Effective flag string, recorded in the build info
string(JOIN " " BENCH_EFFECTIVE_FLAGS ${_sycl_flags} ${_extra_flags} ${_arch_flags})
