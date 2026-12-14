# Flow definitions (sourced by env.sh): which modules, how to configure, how to run.
# Modules below for the software stack llvm21 (default); GB_STACK=llvm22 (env.sh) replaces them per flow_modules:
#   acpp/88ae0ef_omp -> acpp/f93989d_omp, acpp/88ae0ef_omp_pocl -> acpp/f93989d_omp_pocl,
#   dpcpp/7.1.0_nativecpu_pocl -> dpcpp/7.1.0_nativecpu_pocl_llvm22, llvm/21.1.8 -> llvm/22.1.8,
#   pocl/7.2_pthread -> pocl/7.2_llvm22_pthread; dpcpp/7.1.0_nativecpu is the same in both stacks.
#
#   flow             module(s)                     build                             run time
#   acpp_omp_accel   acpp/88ae0ef_omp              acpp, omp.accelerated             OpenMP threads, pinned
#   acpp_omp_libonly acpp/88ae0ef_omp              acpp, omp.library-only            OpenMP threads, pinned
#   acpp_generic     acpp/88ae0ef_omp              acpp, generic (JIT)               OpenMP threads, pinned
#   acpp_pocl        acpp/88ae0ef_omp_pocl         acpp (OpenCL backend), generic    PoCL pthread, POCL_AFFINITY
#   dpcpp_native     dpcpp/7.1.0_nativecpu         DPC++ native_cpu (Vecz)           Native CPU pool, not pinned
#   dpcpp_native_novecz  dpcpp/7.1.0_nativecpu     DPC++ native_cpu, Vecz off        Native CPU pool, not pinned
#   dpcpp_native_vec     dpcpp/7.1.0_nativecpu     as dpcpp_native, vector variants built (experimental)
#   dpcpp_native_novecz_fma  dpcpp/7.1.0_nativecpu as dpcpp_native_novecz, -ffp-contract=fast
#   dpcpp_native_novecz_nolv dpcpp/7.1.0_nativecpu as dpcpp_native_novecz, -fno-vectorize (no loop vectorizer)
#   dpcpp_pocl       dpcpp/7.1.0_nativecpu_pocl    DPC++ spir64 (JIT by PoCL)        PoCL pthread, POCL_AFFINITY
#   dpcpp_pocl_fma   dpcpp/7.1.0_nativecpu_pocl    as dpcpp_pocl, -ffp-contract=fast PoCL pthread, POCL_AFFINITY
#   dpcpp_pocl_noearly dpcpp/7.1.0_nativecpu_pocl  as dpcpp_pocl, -fno-sycl-early-optimizations (unoptimized SPIR-V)
#   omp_twin         llvm/21.1.8                   clang++, SYCL_IMPL=none           OpenMP threads, pinned
#   opencl_pocl      pocl/7.2_pthread              clang++, SYCL_IMPL=none_opencl    PoCL pthread, POCL_AFFINITY
#                                                  (kernels: OpenCL C, JIT by PoCL)
#
# Every run is confined with taskset to the first t cores (same core set for all flows);
# pinning inside that set only where the runtime supports it natively.
#
# Fixes that need other compiler flags are new flows above (own build, e.g. dpcpp_native_novecz).
# Fixes that only need a different run-time environment are DERIVED flows (below): same binary and modules
# as their base flow, plus extra environment variables; nothing is built for them.

GB_ALL_FLOWS="acpp_omp_accel acpp_omp_libonly acpp_generic acpp_pocl dpcpp_native dpcpp_native_novecz dpcpp_pocl"
GB_ALL_FLOWS+=" dpcpp_pocl_fma dpcpp_pocl_noearly omp_twin opencl_pocl"
GB_ALL_FLOWS+=" dpcpp_native_vec dpcpp_native_novecz_fma dpcpp_native_novecz_nolv"

# Derived flows: [name]="<base flow>|VAR=value VAR2=value" (values without spaces). Usable everywhere a flow
# name is (machine profile GB_FLOWS, campaign FLOWS, run_one.sh); the results are stored under the derived name.
#   e.g. [acpp_generic_adapt0]="acpp_generic|ACPP_ADAPTIVITY_LEVEL=0"
declare -A GB_DERIVED_FLOWS=(
  # PoCL work-group compiler (S1 analysis, F-S1-01):
  #   _novec:  work-group method "loops" = work-item loops without vectorization (PoCL vectorizes only with
  #            loopvec, the default, or cbs); the implicit loop barriers (loop swap) stay
  #   _noswap: no implicit barriers in uniform loops of barrier-free kernels (POCL_FORCE_PARALLEL_OUTER_LOOP=0)
  #            -> the work-item loop stays around the whole kernel body, like the other implementations
  [opencl_pocl_novec]="opencl_pocl|POCL_WORK_GROUP_METHOD=loops"
  [opencl_pocl_noswap]="opencl_pocl|POCL_FORCE_PARALLEL_OUTER_LOOP=0"
  [dpcpp_pocl_novec]="dpcpp_pocl|POCL_WORK_GROUP_METHOD=loops"
  [dpcpp_pocl_noswap]="dpcpp_pocl|POCL_FORCE_PARALLEL_OUTER_LOOP=0"
  [acpp_pocl_noswap]="acpp_pocl|POCL_FORCE_PARALLEL_OUTER_LOOP=0"
  #   _cbs:    work-group method "cbs" (continuation-based synchronization) instead of loopvec
  [opencl_pocl_cbs]="opencl_pocl|POCL_WORK_GROUP_METHOD=cbs"
  [dpcpp_pocl_cbs]="dpcpp_pocl|POCL_WORK_GROUP_METHOD=cbs"
  # PoCL work-group size (S2 analysis): PoCL's local-size heuristic puts a 1D range of 1000 / 1024 work-items
  # into one work-group (= one thread). A maximum work-group size of 16 gives 125 groups of 8 (N=1000) / 64 groups
  # of 16 (N=1024). Only for launches without an explicit work-group size (AdaptiveCpp always passes its own,
  # 128 or 1024, which would then be rejected; hence no acpp_pocl_wg16).
  #   _wg16:   POCL_MAX_WORK_GROUP_SIZE=16
  [opencl_pocl_wg16]="opencl_pocl|POCL_MAX_WORK_GROUP_SIZE=16"
  [dpcpp_pocl_wg16]="dpcpp_pocl|POCL_MAX_WORK_GROUP_SIZE=16"
  [opencl_pocl_noswap_wg16]="opencl_pocl|POCL_FORCE_PARALLEL_OUTER_LOOP=0 POCL_MAX_WORK_GROUP_SIZE=16"
  [dpcpp_pocl_noswap_wg16]="dpcpp_pocl|POCL_FORCE_PARALLEL_OUTER_LOOP=0 POCL_MAX_WORK_GROUP_SIZE=16"
  # Thread pinning (S2 analysis): the Native CPU thread pool cannot be pinned; omp_twin without binding shows
  # whether unpinned threads alone cause its slower and more variable runtimes (same taskset core set)
  #   _nobind: OMP_PROC_BIND=false (overrides the flow's close binding; OMP_PLACES then has no effect)
  [omp_twin_nobind]="omp_twin|OMP_PROC_BIND=false"
  # Transparent huge pages (S3 analysis): the nodes run THP in "madvise" mode, so the matrices (allocated through
  # glibc malloc by every implementation: aligned_alloc, USM, PoCL buffers) sit on 4 KB pages. The glibc tunable makes
  # malloc advise THP (madvise MADV_HUGEPAGE) for its allocations (glibc >= 2.35); nothing else changes.
  #   _thp:    GLIBC_TUNABLES=glibc.malloc.hugetlb=1
  [omp_twin_thp]="omp_twin|GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
  [acpp_omp_accel_thp]="acpp_omp_accel|GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
  [acpp_pocl_thp]="acpp_pocl|GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
  [dpcpp_native_thp]="dpcpp_native|GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
  [dpcpp_pocl_thp]="dpcpp_pocl|GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
  # acpp_pocl's cap at ~65 GF/s in S3 (rows / vec_j): PoCL's thread pinning off (POCL_AFFINITY=1 in the base flow)
  #   _noaff:  POCL_AFFINITY=0
  [acpp_pocl_noaff]="acpp_pocl|POCL_AFFINITY=0"
  # acpp_generic faster than acpp_omp_accel with the identical hot loop (S3_g): run-time specialization of the JIT
  #   _adapt0: ACPP_ADAPTIVITY_LEVEL=0 (no specialization on launch values such as the work-group size)
  [acpp_generic_adapt0]="acpp_generic|ACPP_ADAPTIVITY_LEVEL=0"
  # acpp_pocl: PoCL vectorizes the k loop of ACpp's SPIR-V (the vectorize(disable) hint does not survive SPIR-V)
  #   _novec:  work-group method "loops" (no loop / SLP vectorization in PoCL), as opencl_pocl_novec / dpcpp_pocl_novec
  [acpp_pocl_novec]="acpp_pocl|POCL_WORK_GROUP_METHOD=loops"
  # dpcpp_pocl_fma (FP contraction) without PoCL vectorization, as dpcpp_pocl_novec (S3: nobr_ best with _novec)
  [dpcpp_pocl_fma_novec]="dpcpp_pocl_fma|POCL_WORK_GROUP_METHOD=loops"
  # Native CPU thread pool: 64 unpinned workers plus the submitting thread, which waits in a yield loop
  # (threadpool.hpp wait_for_all_pending_tasks); with 64 cores two threads can share a core and the static split of
  # the work-groups waits for the slowest worker. One worker less leaves a core for the submitting thread.
  #   _h63:    SYCL_NATIVE_CPU_HOST_THREADS=63 (overrides the flow's thread count; use with 64 threads only)
  [dpcpp_native_h63]="dpcpp_native|SYCL_NATIVE_CPU_HOST_THREADS=63"
  [dpcpp_native_novecz_fma_h63]="dpcpp_native_novecz_fma|SYCL_NATIVE_CPU_HOST_THREADS=63"
  # PoCL's loop vectorizer remarks on stderr (campaign stderr.log): why PoCL does not pack the tile (diagnostic)
  #   _remarks: POCL_VECTORIZER_REMARKS=1
  [opencl_pocl_remarks]="opencl_pocl|POCL_VECTORIZER_REMARKS=1"
  [opencl_pocl_thp]="opencl_pocl|GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
)

flow_base() {  # <flow> -> flow whose build, modules and base environment are used
  local d=${GB_DERIVED_FLOWS[$1]:-}
  if [ -n "$d" ]; then echo "${d%%|*}"; else echo "$1"; fi
}

flow_extra_env() {  # <flow> -> extra VAR=value words of a derived flow (empty otherwise)
  local d=${GB_DERIVED_FLOWS[$1]:-}
  if [ -n "$d" ]; then echo "${d#*|}"; fi
}

flow_check() {  # <flow>
  local f=$1
  if [ -n "${GB_DERIVED_FLOWS[$f]:-}" ]; then f=$(flow_base "$1"); fi
  case " $GB_ALL_FLOWS " in
    *" $f "*) ;;
    *) die "unknown flow '$1' (known: $GB_ALL_FLOWS ${!GB_DERIVED_FLOWS[*]})" ;;
  esac
}

# Module names of the software stack (GB_STACK, env.sh)
gb_stack_llvm() { case ${GB_STACK:-llvm21} in llvm22) echo 22.1.8 ;; *) echo 21.1.8 ;; esac; }

flow_modules() {  # <flow> -> module names
  local acpp=acpp/88ae0ef_omp sfx=""
  if [ "${GB_STACK:-llvm21}" = llvm22 ]; then acpp=acpp/f93989d_omp sfx=_llvm22; fi
  case $(flow_base "$1") in
    acpp_omp_accel|acpp_omp_libonly|acpp_generic) echo $acpp ;;
    acpp_pocl) echo ${acpp}_pocl ;;
    dpcpp_native|dpcpp_native_novecz|dpcpp_native_vec|dpcpp_native_novecz_fma|dpcpp_native_novecz_nolv)
      echo dpcpp/7.1.0_nativecpu ;;
    dpcpp_pocl|dpcpp_pocl_fma|dpcpp_pocl_noearly) echo dpcpp/7.1.0_nativecpu_pocl$sfx ;;
    omp_twin) echo llvm/$(gb_stack_llvm) ;;
    opencl_pocl) echo pocl/7.2${sfx}_pthread ;;
  esac
}

# Clean module environment with only the flow's modules. Every llvm module loaded (directly or as a dependency)
# must be the one of the software stack, so one process never mixes two LLVM versions.
flow_load() {  # <flow>
  module purge
  module use "$GB_MODULE_TREE"
  local m l
  for m in $(flow_modules "$1"); do module load "$m" || die "module load $m failed"; done
  for l in $(module -t list 2>&1 | awk '/^llvm\//{print $1}'); do
    if [ "$l" != "llvm/$(gb_stack_llvm)" ]; then   # exit 3 = ERROR in runs.tsv (not 1 = VERIFY_FAIL)
      echo "error: flow $1, stack $GB_STACK: module $l loaded, expected llvm/$(gb_stack_llvm)" >&2; exit 3
    fi
  done
}

# CMake options of the flow -> array FLOW_CMAKE_ARGS (after flow_load)
flow_cmake_args() {  # <flow> (derived flows: the base flow's options)
  local arch; arch=$(gb_arch "$(flow_base "$1")")
  case $(flow_base "$1") in
    acpp_omp_accel)   FLOW_CMAKE_ARGS=(-DCMAKE_CXX_COMPILER=acpp -DSYCL_IMPL=acpp -DSYCL_TARGETS=omp.accelerated "-DARCH_FLAGS=$arch") ;;
    acpp_omp_libonly) FLOW_CMAKE_ARGS=(-DCMAKE_CXX_COMPILER=acpp -DSYCL_IMPL=acpp -DSYCL_TARGETS=omp.library-only "-DARCH_FLAGS=$arch") ;;
    # generic: the kernel ISA is chosen by the JIT at run time; host code gets the native ISA
    acpp_generic|acpp_pocl)
                      FLOW_CMAKE_ARGS=(-DCMAKE_CXX_COMPILER=acpp -DSYCL_IMPL=acpp -DSYCL_TARGETS=generic "-DARCH_FLAGS=$arch") ;;
    # Native CPU: -march only reaches host code, the device part needs -Xsycl-target-frontend=native_cpu
    # Vec variants (explicit vector types in the kernel) left out: Vecz crashes in its scalarizer on device code with
    # V (setup notes), untested with explicit vector types; without V they would be scalarized anyway (novecz has them)
    dpcpp_native)     FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=native_cpu
                                       "-DARCH_FLAGS=$arch" "-DSYCL_EXTRA_FLAGS=-Xsycl-target-frontend=native_cpu $arch"
                                       -DBENCH_VEC_VARIANTS=OFF) ;;
    dpcpp_native_novecz)
                      FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=native_cpu
                                       "-DARCH_FLAGS=$arch"
                                       "-DSYCL_EXTRA_FLAGS=-Xsycl-target-frontend=native_cpu $arch -mllvm -sycl-native-cpu-no-vecz") ;;
    # S3 Native CPU experiments (own builds): Vecz with the vector variants (device ISA as dpcpp_native); novecz with FP
    # contraction (its vector code has separate fmul + fadd); novecz without the loop vectorizer (since the I-07 fix it
    # vectorizes scalar register tiles along k, the vectorize(disable) pragma does not survive the Native CPU pipeline)
    dpcpp_native_vec) FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=native_cpu
                                       "-DARCH_FLAGS=$arch" "-DSYCL_EXTRA_FLAGS=-Xsycl-target-frontend=native_cpu $arch") ;;
    dpcpp_native_novecz_fma)
                      FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=native_cpu
                                       "-DARCH_FLAGS=$arch"
                                       "-DSYCL_EXTRA_FLAGS=-Xsycl-target-frontend=native_cpu $arch -mllvm -sycl-native-cpu-no-vecz -ffp-contract=fast") ;;
    dpcpp_native_novecz_nolv)
                      FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=native_cpu
                                       "-DARCH_FLAGS=$arch"
                                       "-DSYCL_EXTRA_FLAGS=-Xsycl-target-frontend=native_cpu $arch -mllvm -sycl-native-cpu-no-vecz -fno-vectorize") ;;
    # spir64: kernels are compiled by PoCL at run time (ISA fixed by the PoCL build); host code native ISA
    dpcpp_pocl)       FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=spir64 "-DARCH_FLAGS=$arch") ;;
    # FP contraction (fused multiply-add): the DPC++ SPIR-V path emits separate fmul + fadd by default (F-S1-05)
    dpcpp_pocl_fma)   FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=spir64 "-DARCH_FLAGS=$arch"
                                       "-DSYCL_EXTRA_FLAGS=-ffp-contract=fast") ;;
    # device code without DPC++'s LLVM optimizations before the SPIR-V translation: PoCL optimizes it, as in the OpenCL C path
    dpcpp_pocl_noearly) FLOW_CMAKE_ARGS=("-DCMAKE_CXX_COMPILER=$DPCPP_ROOT/bin/clang++" -DSYCL_IMPL=dpcpp -DSYCL_TARGETS=spir64 "-DARCH_FLAGS=$arch"
                                       "-DSYCL_EXTRA_FLAGS=-fno-sycl-early-optimizations") ;;
    omp_twin)         FLOW_CMAKE_ARGS=(-DCMAKE_CXX_COMPILER=clang++ -DSYCL_IMPL=none "-DARCH_FLAGS=$arch") ;;
    # OpenCL headers from $POCL_ROOT/include, loader libOpenCL (system on peak, module on blade)
    opencl_pocl)      FLOW_CMAKE_ARGS=(-DCMAKE_CXX_COMPILER=clang++ -DSYCL_IMPL=none_opencl "-DARCH_FLAGS=$arch") ;;
  esac
}

# Run-time environment for t threads (after flow_load; exported in the current shell).
# cache_dir: empty directory for JIT / kernel caches, so every run compiles its kernels in the
# cold iteration (no reuse of caches from earlier runs).
flow_run_env() {  # <flow> <threads> <cache_dir>
  local f t=$2 cache=$3 kv
  f=$(flow_base "$1")
  case $f in
    acpp_omp_accel|acpp_omp_libonly|acpp_generic|omp_twin)
      export OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores
      if [ "$f" != omp_twin ]; then export ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=$cache/acpp; fi ;;
    acpp_pocl)
      export ACPP_VISIBILITY_MASK=ocl ACPP_APPDB_DIR=$cache/acpp
      export POCL_DEVICES=pthread POCL_CPU_MAX_CU_COUNT=$t POCL_AFFINITY=1 POCL_CACHE_DIR=$cache/pocl ;;
    dpcpp_native|dpcpp_native_novecz|dpcpp_native_vec|dpcpp_native_novecz_fma|dpcpp_native_novecz_nolv)
      export ONEAPI_DEVICE_SELECTOR=native_cpu:cpu SYCL_NATIVE_CPU_HOST_THREADS=$t ;;
    dpcpp_pocl|dpcpp_pocl_fma|dpcpp_pocl_noearly|opencl_pocl)
      if [ "$f" != opencl_pocl ]; then export ONEAPI_DEVICE_SELECTOR=opencl:cpu; fi
      export POCL_DEVICES=pthread POCL_CPU_MAX_CU_COUNT=$t POCL_AFFINITY=1 POCL_CACHE_DIR=$cache/pocl ;;
  esac
  # derived flow: extra variables last, so they can also override the base flow's settings
  for kv in $(flow_extra_env "$1"); do export "${kv?}"; done
}
