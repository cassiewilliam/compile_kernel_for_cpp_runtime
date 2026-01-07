#include "kernel_runtime/triton_kernel.hpp"

namespace kernel_runtime {

TritonKernel::TritonKernel(std::shared_ptr<LoadedKernel> kernel)
    : kernel_(std::move(kernel))
{
}

} // namespace kernel_runtime

