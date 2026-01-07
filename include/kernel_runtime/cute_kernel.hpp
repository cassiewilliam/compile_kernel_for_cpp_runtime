#pragma once

#include <memory>
#include <string>
#include <cmath>

#include "kernel_loader.hpp"

namespace kernel_runtime {

/**
 * @brief CuteDSL Kernel 专用 wrapper
 * 
 * CuteDSL (来自 NVIDIA CUTLASS 3.x) 编译的 kernel 封装。
 * 提供类型安全的参数设置和友好的 API。
 */
class CuteKernel {
public:
    explicit CuteKernel(std::shared_ptr<LoadedKernel> kernel);
    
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
     * @brief 设置参数 (通用)
     */
    template<typename T>
    CuteKernel& set(const std::string& name, T value) {
        kernel_->set_arg(name, KernelArg(value));
        return *this;
    }
    
    /**
     * @brief 设置指针参数
     */
    CuteKernel& set_ptr(const std::string& name, void* ptr) {
        kernel_->set_arg(name, KernelArg(ptr));
        return *this;
    }
    
    /**
     * @brief 设置整数参数
     */
    CuteKernel& set_int(const std::string& name, int value) {
        kernel_->set_arg(name, KernelArg(value));
        return *this;
    }
    
    /**
     * @brief 设置浮点参数
     */
    CuteKernel& set_float(const std::string& name, float value) {
        kernel_->set_arg(name, KernelArg(value));
        return *this;
    }
    
    /**
     * @brief 清除参数
     */
    CuteKernel& clear() {
        kernel_->clear_args();
        return *this;
    }
    
    /**
     * @brief 启动 kernel
     */
    void launch(dim3 grid, cudaStream_t stream = nullptr) {
        kernel_->launch(grid, stream);
    }
    
    /**
     * @brief 自动计算 grid 启动
     */
    void launch_auto(size_t problem_size, cudaStream_t stream = nullptr) {
        kernel_->launch_auto(problem_size, stream);
    }
    
    /**
     * @brief 2D 问题自动计算 grid 启动
     */
    void launch_auto_2d(size_t M, size_t N, cudaStream_t stream = nullptr) {
        kernel_->launch_auto_2d(M, N, stream);
    }
    
protected:
    std::shared_ptr<LoadedKernel> kernel_;
};

/**
 * @brief CuteDSL GEMM Kernel 专用类
 * 
 * D = alpha * A @ B + beta * C
 * 
 * 针对 CUTLASS 风格的 GEMM kernel 优化的接口。
 * 支持多种数据类型和布局配置。
 */
class CuteGEMMKernel : public CuteKernel {
public:
    using CuteKernel::CuteKernel;
    
    /**
     * @brief 设置问题规模
     */
    CuteGEMMKernel& set_problem_size(int M, int N, int K) {
        set("M", M);
        set("N", N);
        set("K", K);
        M_ = M;
        N_ = N;
        K_ = K;
        return *this;
    }
    
    /**
     * @brief 设置矩阵指针
     * @param A 矩阵 A (M x K)
     * @param B 矩阵 B (K x N) 
     * @param C 输入矩阵 C (M x N), 用于 beta * C
     * @param D 输出矩阵 D (M x N)
     */
    CuteGEMMKernel& set_matrices(void* A, void* B, void* C, void* D) {
        set_ptr("ptr_A", A);
        set_ptr("ptr_B", B);
        set_ptr("ptr_C", C);
        set_ptr("ptr_D", D);
        return *this;
    }
    
    /**
     * @brief 简化版: C = A @ B (in-place)
     */
    CuteGEMMKernel& set_matrices(void* A, void* B, void* C, int M, int N, int K) {
        set_problem_size(M, N, K);
        set_matrices(A, B, C, C);  // D = C (in-place)
        set_strides(K, N, N, N);   // Row-major
        set_epilogue(1.0f, 0.0f);  // alpha=1, beta=0
        return *this;
    }
    
    /**
     * @brief 设置 alpha 和 beta
     * D = alpha * A @ B + beta * C
     */
    CuteGEMMKernel& set_epilogue(float alpha, float beta) {
        set("alpha", alpha);
        set("beta", beta);
        alpha_ = alpha;
        beta_ = beta;
        return *this;
    }
    
    /**
     * @brief 设置 leading dimensions
     */
    CuteGEMMKernel& set_strides(int ldA, int ldB, int ldC, int ldD) {
        set("ldA", ldA);
        set("ldB", ldB);
        set("ldC", ldC);
        set("ldD", ldD);
        return *this;
    }
    
    /**
     * @brief 运行 GEMM
     */
    void run(cudaStream_t stream = nullptr);
    
    /**
     * @brief 获取推荐的 grid 大小
     */
    dim3 compute_grid() const;
    
    // Getters
    int M() const { return M_; }
    int N() const { return N_; }
    int K() const { return K_; }
    float alpha() const { return alpha_; }
    float beta() const { return beta_; }
    
private:
    int M_ = 0, N_ = 0, K_ = 0;
    float alpha_ = 1.0f, beta_ = 0.0f;
    
    // Tile 大小 (从 metadata 读取)
    int tile_M_ = 128;
    int tile_N_ = 128;
};

/**
 * @brief CuteDSL Softmax Kernel
 * 
 * output[i] = exp(input[i] - max) / sum(exp(input - max))
 */
class CuteSoftmaxKernel : public CuteKernel {
public:
    using CuteKernel::CuteKernel;
    
    /**
     * @brief 设置输入输出
     */
    CuteSoftmaxKernel& set_tensors(
        void* input, void* output,
        int n_rows, int n_cols
    ) {
        set_ptr("input_ptr", input);
        set_ptr("output_ptr", output);
        set_int("n_rows", n_rows);
        set_int("n_cols", n_cols);
        set_int("input_row_stride", n_cols);
        set_int("output_row_stride", n_cols);
        n_rows_ = n_rows;
        n_cols_ = n_cols;
        return *this;
    }
    
    /**
     * @brief 设置 strides (高级用法)
     */
    CuteSoftmaxKernel& set_strides(int input_stride, int output_stride) {
        set_int("input_row_stride", input_stride);
        set_int("output_row_stride", output_stride);
        return *this;
    }
    
    /**
     * @brief 运行 softmax
     */
    void run(cudaStream_t stream = nullptr) {
        // 每行一个 block
        launch(dim3(n_rows_, 1, 1), stream);
    }
    
private:
    int n_rows_ = 0;
    int n_cols_ = 0;
};

/**
 * @brief CuteDSL LayerNorm Kernel
 * 
 * output = (input - mean) / sqrt(var + eps) * weight + bias
 */
class CuteLayerNormKernel : public CuteKernel {
public:
    using CuteKernel::CuteKernel;
    
    /**
     * @brief 设置输入输出
     */
    CuteLayerNormKernel& set_tensors(
        void* input, void* output,
        void* weight, void* bias,
        int n_rows, int n_cols
    ) {
        set_ptr("input_ptr", input);
        set_ptr("output_ptr", output);
        set_ptr("weight_ptr", weight);
        set_ptr("bias_ptr", bias);
        set_int("n_rows", n_rows);
        set_int("n_cols", n_cols);
        n_rows_ = n_rows;
        n_cols_ = n_cols;
        return *this;
    }
    
    /**
     * @brief 设置 epsilon
     */
    CuteLayerNormKernel& set_eps(float eps) {
        set_float("eps", eps);
        return *this;
    }
    
    /**
     * @brief 运行 LayerNorm
     */
    void run(cudaStream_t stream = nullptr) {
        launch(dim3(n_rows_, 1, 1), stream);
    }
    
private:
    int n_rows_ = 0;
    int n_cols_ = 0;
};

/**
 * @brief CuteDSL RMSNorm Kernel (用于 LLaMA 等)
 * 
 * output = input / sqrt(mean(input^2) + eps) * weight
 */
class CuteRMSNormKernel : public CuteKernel {
public:
    using CuteKernel::CuteKernel;
    
    /**
     * @brief 设置输入输出
     */
    CuteRMSNormKernel& set_tensors(
        void* input, void* output, void* weight,
        int n_rows, int n_cols
    ) {
        set_ptr("input_ptr", input);
        set_ptr("output_ptr", output);
        set_ptr("weight_ptr", weight);
        set_int("n_rows", n_rows);
        set_int("n_cols", n_cols);
        n_rows_ = n_rows;
        n_cols_ = n_cols;
        return *this;
    }
    
    CuteRMSNormKernel& set_eps(float eps) {
        set_float("eps", eps);
        return *this;
    }
    
    void run(cudaStream_t stream = nullptr) {
        launch(dim3(n_rows_, 1, 1), stream);
    }
    
private:
    int n_rows_ = 0;
    int n_cols_ = 0;
};

/**
 * @brief CuteDSL Flash Attention Kernel
 * 
 * output = softmax(Q @ K^T / sqrt(d)) @ V
 */
class CuteAttentionKernel : public CuteKernel {
public:
    using CuteKernel::CuteKernel;
    
    /**
     * @brief 设置 QKV 张量
     * @param Q Query (batch, heads, seq_q, head_dim)
     * @param K Key (batch, heads, seq_k, head_dim)
     * @param V Value (batch, heads, seq_k, head_dim)
     * @param O Output (batch, heads, seq_q, head_dim)
     */
    CuteAttentionKernel& set_qkv(
        void* Q, void* K, void* V, void* O,
        int batch, int heads, int seq_len, int head_dim
    ) {
        set_ptr("Q_ptr", Q);
        set_ptr("K_ptr", K);
        set_ptr("V_ptr", V);
        set_ptr("O_ptr", O);
        set_int("batch", batch);
        set_int("heads", heads);
        set_int("seq_len", seq_len);
        set_int("head_dim", head_dim);
        
        batch_ = batch;
        heads_ = heads;
        seq_len_ = seq_len;
        head_dim_ = head_dim;
        
        // 默认 scale
        set_scale(1.0f / std::sqrt(static_cast<float>(head_dim)));
        
        return *this;
    }
    
    /**
     * @brief 设置 softmax scale
     */
    CuteAttentionKernel& set_scale(float scale) {
        set_float("scale", scale);
        return *this;
    }
    
    /**
     * @brief 设置因果 mask
     */
    CuteAttentionKernel& set_causal(bool causal) {
        set_int("causal", causal ? 1 : 0);
        causal_ = causal;
        return *this;
    }
    
    /**
     * @brief 运行 attention
     */
    void run(cudaStream_t stream = nullptr) {
        // Grid: (num_q_blocks, batch * heads)
        const int block_m = 128;  // Q block size
        int num_q_blocks = (seq_len_ + block_m - 1) / block_m;
        launch(dim3(num_q_blocks, batch_ * heads_, 1), stream);
    }
    
private:
    int batch_ = 0;
    int heads_ = 0;
    int seq_len_ = 0;
    int head_dim_ = 0;
    bool causal_ = false;
};

/**
 * @brief CuteDSL Batched GEMM Kernel
 * 
 * 批量矩阵乘法，用于 MHA 中的 Q @ K^T 和 attn @ V
 */
class CuteBatchedGEMMKernel : public CuteKernel {
public:
    using CuteKernel::CuteKernel;
    
    /**
     * @brief 设置 batched GEMM
     * @param A (batch, M, K)
     * @param B (batch, K, N)
     * @param C (batch, M, N)
     */
    CuteBatchedGEMMKernel& set_batched(
        void* A, void* B, void* C,
        int batch, int M, int N, int K
    ) {
        set_ptr("ptr_A", A);
        set_ptr("ptr_B", B);
        set_ptr("ptr_C", C);
        set_int("batch", batch);
        set_int("M", M);
        set_int("N", N);
        set_int("K", K);
        
        // Strides
        set_int("stride_A", M * K);
        set_int("stride_B", K * N);
        set_int("stride_C", M * N);
        
        batch_ = batch;
        M_ = M;
        N_ = N;
        K_ = K;
        
        return *this;
    }
    
    CuteBatchedGEMMKernel& set_alpha_beta(float alpha, float beta) {
        set_float("alpha", alpha);
        set_float("beta", beta);
        return *this;
    }
    
    void run(cudaStream_t stream = nullptr) {
        const int tile_m = 128;
        const int tile_n = 128;
        int grid_m = (M_ + tile_m - 1) / tile_m;
        int grid_n = (N_ + tile_n - 1) / tile_n;
        launch(dim3(grid_m * grid_n, batch_, 1), stream);
    }
    
private:
    int batch_ = 0;
    int M_ = 0, N_ = 0, K_ = 0;
};

} // namespace kernel_runtime
