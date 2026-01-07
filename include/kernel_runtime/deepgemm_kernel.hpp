#pragma once

#include <memory>
#include <string>
#include <vector>

#include "kernel_loader.hpp"

namespace kernel_runtime {

/**
 * @brief DeepGEMM Kernel 配置
 */
struct DeepGEMMConfig {
    // 问题类型
    enum class GEMMType {
        DENSE,          // 标准稠密 GEMM
        GROUPED,        // Grouped GEMM
        BATCHED,        // Batched GEMM
        SPARSE          // 稀疏 GEMM (experimental)
    };
    GEMMType type = GEMMType::DENSE;
    
    // 数据类型
    enum class DataType {
        FP16,
        BF16,
        FP32,
        FP8_E4M3,
        FP8_E5M2
    };
    DataType input_dtype = DataType::FP16;
    DataType output_dtype = DataType::FP16;
    DataType accumulator_dtype = DataType::FP32;
    
    // 布局
    enum class Layout {
        ROW_MAJOR,      // A: MxK, B: KxN
        COL_MAJOR,      // A: KxM, B: NxK
        TN              // A: KxM (transposed), B: KxN
    };
    Layout layout = Layout::ROW_MAJOR;
    
    // 优化提示
    bool use_tensorcore = true;
    bool fuse_gelu = false;
    bool fuse_bias = false;
    int num_stages = 3;
    int swizzle_log = 3;
};

/**
 * @brief DeepGEMM Kernel 专用 wrapper
 * 
 * DeepGEMM 是针对 Hopper/Ada 架构优化的 GEMM 库。
 * 支持 FP8 和各种专家混合 (MoE) 场景。
 */
class DeepGEMMKernel {
public:
    explicit DeepGEMMKernel(std::shared_ptr<LoadedKernel> kernel);
    
    /**
     * @brief 使用配置创建
     */
    static std::unique_ptr<DeepGEMMKernel> create(
        const std::string& kernel_path,
        const DeepGEMMConfig& config
    );
    
    /**
     * @brief 获取底层 kernel
     */
    LoadedKernel* raw() { return kernel_.get(); }
    const LoadedKernel* raw() const { return kernel_.get(); }
    
    /**
     * @brief 获取 kernel 名称
     */
    const std::string& name() const { return kernel_->name(); }
    
    /**
     * @brief 设置 GEMM 参数: D = alpha * A @ B + beta * C
     */
    DeepGEMMKernel& set_gemm(
        void* A, void* B, void* C, void* D,
        int M, int N, int K,
        float alpha = 1.0f, float beta = 0.0f
    );
    
    /**
     * @brief 设置 strides
     */
    DeepGEMMKernel& set_strides(int ldA, int ldB, int ldC, int ldD);
    
    /**
     * @brief 设置 scale 因子 (FP8)
     */
    DeepGEMMKernel& set_scales(void* scale_A, void* scale_B);
    
    /**
     * @brief 设置 bias (fused)
     */
    DeepGEMMKernel& set_bias(void* bias);
    
    /**
     * @brief 运行 GEMM
     */
    void run(cudaStream_t stream = nullptr);
    
    /**
     * @brief 获取配置
     */
    const DeepGEMMConfig& config() const { return config_; }
    
private:
    std::shared_ptr<LoadedKernel> kernel_;
    DeepGEMMConfig config_;
    
    int M_ = 0, N_ = 0, K_ = 0;
    float alpha_ = 1.0f, beta_ = 0.0f;
    
    dim3 compute_grid() const;
};

/**
 * @brief Grouped GEMM for MoE (专家混合模型)
 */
class GroupedGEMMKernel : public DeepGEMMKernel {
public:
    using DeepGEMMKernel::DeepGEMMKernel;
    
    /**
     * @brief 设置 grouped GEMM
     * @param A 输入 token embeddings
     * @param B 专家权重列表
     * @param C 输出
     * @param expert_ids 每个 token 对应的专家 ID
     * @param num_experts 专家数量
     * @param num_tokens token 数量
     */
    GroupedGEMMKernel& set_grouped_gemm(
        void* A,
        const std::vector<void*>& expert_weights,
        void* C,
        const int* expert_ids,
        int num_experts,
        int num_tokens,
        int hidden_dim,
        int intermediate_dim
    );
    
    /**
     * @brief 设置 top-k routing
     */
    GroupedGEMMKernel& set_topk(int topk);
};

} // namespace kernel_runtime

