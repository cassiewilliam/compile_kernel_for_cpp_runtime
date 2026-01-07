#include "kernel_runtime/deepgemm_kernel.hpp"

namespace kernel_runtime {

DeepGEMMKernel::DeepGEMMKernel(std::shared_ptr<LoadedKernel> kernel)
    : kernel_(std::move(kernel))
{
}

std::unique_ptr<DeepGEMMKernel> DeepGEMMKernel::create(
    const std::string& kernel_path,
    const DeepGEMMConfig& config
) {
    // 根据配置选择合适的 kernel 变体
    std::string suffix;
    
    switch (config.input_dtype) {
        case DeepGEMMConfig::DataType::FP16:
            suffix = "_fp16";
            break;
        case DeepGEMMConfig::DataType::BF16:
            suffix = "_bf16";
            break;
        case DeepGEMMConfig::DataType::FP8_E4M3:
            suffix = "_fp8e4m3";
            break;
        case DeepGEMMConfig::DataType::FP8_E5M2:
            suffix = "_fp8e5m2";
            break;
        default:
            suffix = "_fp32";
            break;
    }
    
    std::string full_path = kernel_path + "/deepgemm" + suffix + ".cubin";
    
    KernelMetadata meta;
    meta.name = "deepgemm" + suffix;
    meta.cubin_path = full_path;
    meta.default_block_x = 128;
    meta.default_block_y = 1;
    meta.block_m = 128;
    meta.block_n = 128;
    
    auto loaded = KernelLoader::load_cubin(full_path, meta.name, meta);
    auto kernel = std::make_unique<DeepGEMMKernel>(std::shared_ptr<LoadedKernel>(std::move(loaded)));
    kernel->config_ = config;
    
    return kernel;
}

DeepGEMMKernel& DeepGEMMKernel::set_gemm(
    void* A, void* B, void* C, void* D,
    int M, int N, int K,
    float alpha, float beta
) {
    kernel_->set_arg("ptr_A", KernelArg(A));
    kernel_->set_arg("ptr_B", KernelArg(B));
    kernel_->set_arg("ptr_C", KernelArg(C));
    kernel_->set_arg("ptr_D", KernelArg(D));
    kernel_->set_arg("M", KernelArg(M));
    kernel_->set_arg("N", KernelArg(N));
    kernel_->set_arg("K", KernelArg(K));
    kernel_->set_arg("alpha", KernelArg(alpha));
    kernel_->set_arg("beta", KernelArg(beta));
    
    M_ = M;
    N_ = N;
    K_ = K;
    alpha_ = alpha;
    beta_ = beta;
    
    return *this;
}

DeepGEMMKernel& DeepGEMMKernel::set_strides(int ldA, int ldB, int ldC, int ldD) {
    kernel_->set_arg("ldA", KernelArg(ldA));
    kernel_->set_arg("ldB", KernelArg(ldB));
    kernel_->set_arg("ldC", KernelArg(ldC));
    kernel_->set_arg("ldD", KernelArg(ldD));
    return *this;
}

DeepGEMMKernel& DeepGEMMKernel::set_scales(void* scale_A, void* scale_B) {
    kernel_->set_arg("scale_A", KernelArg(scale_A));
    kernel_->set_arg("scale_B", KernelArg(scale_B));
    return *this;
}

DeepGEMMKernel& DeepGEMMKernel::set_bias(void* bias) {
    kernel_->set_arg("bias", KernelArg(bias));
    return *this;
}

dim3 DeepGEMMKernel::compute_grid() const {
    // 基于 tile 大小计算 grid
    int tile_m = 128;  // 可从配置读取
    int tile_n = 128;
    
    int grid_m = (M_ + tile_m - 1) / tile_m;
    int grid_n = (N_ + tile_n - 1) / tile_n;
    
    return dim3(grid_m * grid_n, 1, 1);
}

void DeepGEMMKernel::run(cudaStream_t stream) {
    kernel_->launch(compute_grid(), stream);
}

// ============================================================================
// GroupedGEMMKernel
// ============================================================================

GroupedGEMMKernel& GroupedGEMMKernel::set_grouped_gemm(
    void* A,
    const std::vector<void*>& expert_weights,
    void* C,
    const int* expert_ids,
    int num_experts,
    int num_tokens,
    int hidden_dim,
    int intermediate_dim
) {
    // 设置基本参数
    raw()->set_arg("A", KernelArg(A));
    raw()->set_arg("C", KernelArg(C));
    raw()->set_arg("expert_ids", KernelArg(const_cast<int*>(expert_ids)));
    raw()->set_arg("num_experts", KernelArg(num_experts));
    raw()->set_arg("num_tokens", KernelArg(num_tokens));
    raw()->set_arg("hidden_dim", KernelArg(hidden_dim));
    raw()->set_arg("intermediate_dim", KernelArg(intermediate_dim));
    
    // 设置专家权重指针数组
    // 注意：实际实现可能需要将指针数组拷贝到 GPU
    
    return *this;
}

GroupedGEMMKernel& GroupedGEMMKernel::set_topk(int topk) {
    raw()->set_arg("topk", KernelArg(topk));
    return *this;
}

} // namespace kernel_runtime

