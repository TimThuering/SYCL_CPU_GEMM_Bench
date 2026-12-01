#include "program.hpp"

#include <stdexcept>

#include "params.hpp"

namespace bench {

std::string stage_build_options() {
  return "-DMR=" + std::to_string(gemm::MR) + " -DNR=" + std::to_string(gemm::NR) +
         " -DKC=" + std::to_string(gemm::KC) + " -DMC=" + std::to_string(gemm::MC);
}

cl_kernel ClStageProgram::kernel(const char* name) {
  if (program_.get() == nullptr) {
    std::string options = stage_build_options();
    if (!options_.empty()) options += " " + options_;
    program_ = build_program(rt_, source_, options);
  }
  for (const auto& [n, k] : kernels_)
    if (n == name) return k.get();
  // When kernels_ grows, the ClKernel owners are moved, but the cl_kernel values they hold do not
  // change: handles returned earlier stay valid
  kernels_.emplace_back(name, make_kernel(program_, name));
  return kernels_.back().second.get();
}

ClProgram build_program(const ClRuntime& rt, const char* source, const std::string& options) {
  cl_int err = CL_SUCCESS;
  ClProgram program(clCreateProgramWithSource(rt.context.get(), 1, &source, nullptr, &err));
  cl_check(err, "clCreateProgramWithSource");

  const cl_device_id dev = rt.device.device;
  err = clBuildProgram(program.get(), 1, &dev, options.c_str(), nullptr, nullptr);
  if (err == CL_BUILD_PROGRAM_FAILURE) {
    std::size_t size = 0;
    clGetProgramBuildInfo(program.get(), dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
    std::string log(size, '\0');
    clGetProgramBuildInfo(program.get(), dev, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
    throw std::runtime_error("clBuildProgram failed (options '" + options + "'):\n" + log);
  }
  cl_check(err, "clBuildProgram");
  return program;
}

ClKernel make_kernel(const ClProgram& program, const char* name) {
  cl_int err = CL_SUCCESS;
  ClKernel kernel(clCreateKernel(program.get(), name, &err));
  cl_check(err, ("clCreateKernel(" + std::string(name) + ")").c_str());
  return kernel;
}

namespace {

// Enqueue with the event recorded for finish() (execution status check)
void enqueue(const ClRuntime& rt, cl_kernel kernel, cl_uint dims, const std::size_t* global,
             const std::size_t* local = nullptr) {
  cl_event event = nullptr;
  cl_check(clEnqueueNDRangeKernel(rt.queue.get(), kernel, dims, nullptr, global, local, 0, nullptr, &event),
           "clEnqueueNDRangeKernel");
  rt.launches.emplace_back(ClEvent(event), kernel);
}

} // namespace

void enqueue_1d(const ClRuntime& rt, cl_kernel kernel, std::size_t g0) {
  const std::size_t global[1] = {g0};
  enqueue(rt, kernel, 1, global);
}

void enqueue_2d(const ClRuntime& rt, cl_kernel kernel, std::size_t g0, std::size_t g1) {
  const std::size_t global[2] = {g0, g1};
  enqueue(rt, kernel, 2, global);
}

void enqueue_1d(const ClRuntime& rt, cl_kernel kernel, std::size_t g0, std::size_t l0) {
  const std::size_t global[1] = {g0};
  const std::size_t local[1] = {l0};
  enqueue(rt, kernel, 1, global, local);
}

void enqueue_2d(const ClRuntime& rt, cl_kernel kernel, std::size_t g0, std::size_t g1, std::size_t l0,
                std::size_t l1) {
  const std::size_t global[2] = {g0, g1};
  const std::size_t local[2] = {l0, l1};
  enqueue(rt, kernel, 2, global, local);
}

std::size_t max_work_group_size(const ClRuntime& rt, cl_kernel kernel) {
  std::size_t size = 0;
  cl_check(clGetKernelWorkGroupInfo(kernel, rt.device.device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(size), &size,
                                    nullptr),
           "clGetKernelWorkGroupInfo");
  return size;
}

} // namespace bench
