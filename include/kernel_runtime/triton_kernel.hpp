#pragma once

#include <memory>
#include <string>
#include <optional>

#include "kernel_loader.hpp"

namespace kernel_runtime {

/**
 * @brief Triton Kernel 专用 wrapper
 * 
 * 提供类型安全的参数设置和更友好的 API。
 */
class TritonKernel {
public:
    explicit TritonKernel(std::shared_ptr<LoadedKernel> kernel);
    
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
    TritonKernel& set(const std::string& name, T value) {
        kernel_->set_arg(name, KernelArg(value));
        return *this;
    }
    
    /**
     * @brief 设置指针参数
     */
    TritonKernel& set_ptr(const std::string& name, void* ptr) {
        kernel_->set_arg(name, KernelArg(ptr));
        return *this;
    }
    
    /**
     * @brief 设置整数参数
     */
    TritonKernel& set_int(const std::string& name, int value) {
        kernel_->set_arg(name, KernelArg(value));
        return *this;
    }
    
    /**
     * @brief 设置浮点参数
     */
    TritonKernel& set_float(const std::string& name, float value) {
        kernel_->set_arg(name, KernelArg(value));
        return *this;
    }
    
    /**
     * @brief 清除参数
     */
    TritonKernel& clear() {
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
    
private:
    std::shared_ptr<LoadedKernel> kernel_;
};

/**
 * @brief Triton MatMul Kernel 专用类
 */
class TritonMatMulKernel : public TritonKernel {
public:
    using TritonKernel::TritonKernel;
    
    /**
     * @brief 设置矩阵 C = A @ B
     * @param A 输入矩阵 A (M x K)
     * @param B 输入矩阵 B (K x N)
     * @param C 输出矩阵 C (M x N)
     * @param M, N, K 矩阵维度
     */
    TritonMatMulKernel& set_matrices(
        void* A, void* B, void* C,
        int M, int N, int K
    ) {
        set_ptr("a_ptr", A);
        set_ptr("b_ptr", B);
        set_ptr("c_ptr", C);
        set_int("M", M);
        set_int("N", N);
        set_int("K", K);
        set_int("stride_am", K);
        set_int("stride_ak", 1);
        set_int("stride_bk", N);
        set_int("stride_bn", 1);
        set_int("stride_cm", N);
        set_int("stride_cn", 1);
        M_ = M;
        N_ = N;
        return *this;
    }
    
    /**
     * @brief 设置 strides (高级用法)
     */
    TritonMatMulKernel& set_strides(
        int stride_am, int stride_ak,
        int stride_bk, int stride_bn,
        int stride_cm, int stride_cn
    ) {
        set_int("stride_am", stride_am);
        set_int("stride_ak", stride_ak);
        set_int("stride_bk", stride_bk);
        set_int("stride_bn", stride_bn);
        set_int("stride_cm", stride_cm);
        set_int("stride_cn", stride_cn);
        return *this;
    }
    
    /**
     * @brief 启动 matmul kernel
     */
    void run(cudaStream_t stream = nullptr) {
        launch_auto_2d(M_, N_, stream);
    }
    
private:
    int M_ = 0, N_ = 0;
};

/**
 * @brief Triton Softmax Kernel 专用类
 */
class TritonSoftmaxKernel : public TritonKernel {
public:
    using TritonKernel::TritonKernel;
    
    /**
     * @brief 设置 softmax 输入输出
     * @param input 输入张量
     * @param output 输出张量
     * @param n_rows 行数
     * @param n_cols 列数
     */
    TritonSoftmaxKernel& set_tensors(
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
        return *this;
    }
    
    /**
     * @brief 启动 softmax kernel
     */
    void run(cudaStream_t stream = nullptr) {
        launch_auto(n_rows_, stream);
    }
    
private:
    int n_rows_ = 0;
};

} // namespace kernel_runtime

