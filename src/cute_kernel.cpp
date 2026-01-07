#include "kernel_runtime/cute_kernel.hpp"

namespace kernel_runtime {

// ============================================================================
// CuteKernel
// ============================================================================

CuteKernel::CuteKernel(std::shared_ptr<LoadedKernel> kernel)
    : kernel_(std::move(kernel))
{
}

// ============================================================================
// CuteGEMMKernel
// ============================================================================

dim3 CuteGEMMKernel::compute_grid() const {
    // 从 metadata 获取 tile 大小
    const auto& meta = kernel_->metadata();
    int tile_m = meta.block_m > 0 ? meta.block_m : tile_M_;
    int tile_n = meta.block_n > 0 ? meta.block_n : tile_N_;
    
    int grid_m = (M_ + tile_m - 1) / tile_m;
    int grid_n = (N_ + tile_n - 1) / tile_n;
    
    // CUTLASS 通常使用 1D grid，将 2D 问题线性化
    // 或者使用 cluster 进行分组
    return dim3(grid_m * grid_n, 1, 1);
}

void CuteGEMMKernel::run(cudaStream_t stream) {
    launch(compute_grid(), stream);
}

} // namespace kernel_runtime
