/**
 * @file test_integration.cpp
 * @brief 集成测试
 */

#include <gtest/gtest.h>
#include <memory>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

class IntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        
        // 初始化全局注册表
        try {
            init_global_registry(COMPILED_KERNELS_DIR);
        } catch (...) {
            // 可能已经初始化
        }
    }
};

// 测试 KernelRegistry 扫描
TEST_F(IntegrationTest, RegistryScan) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    auto kernels = registry.list_kernels();
    
    std::cout << "Found " << kernels.size() << " kernels:" << std::endl;
    for (const auto& info : kernels) {
        std::cout << "  - " << info.name << " (";
        switch (info.type) {
            case KernelType::TRITON:
                std::cout << "Triton";
                break;
            case KernelType::CUTE_DSL:
                std::cout << "CuteDSL";
                break;
            case KernelType::DEEPGEMM:
                std::cout << "DeepGEMM";
                break;
            default:
                std::cout << "Custom";
        }
        std::cout << ")" << std::endl;
    }
    
    // 不要求必须有 kernel，但扫描不应该失败
    SUCCEED();
}

// 测试按类型筛选
TEST_F(IntegrationTest, FilterByType) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    auto triton_kernels = registry.list_kernels_by_type(KernelType::TRITON);
    
    std::cout << "Triton kernels: " << triton_kernels.size() << std::endl;
    
    for (const auto& k : triton_kernels) {
        EXPECT_EQ(k.type, KernelType::TRITON);
    }
}

// 测试 has_kernel
TEST_F(IntegrationTest, HasKernel) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    // 检查不存在的 kernel
    EXPECT_FALSE(registry.has_kernel("nonexistent_kernel_12345"));
}

// 测试全局注册表
TEST_F(IntegrationTest, GlobalRegistry) {
    try {
        auto& reg = global_registry();
        
        // 全局注册表应该已初始化
        auto kernels = reg.list_kernels();
        std::cout << "Global registry has " << kernels.size() << " kernels" << std::endl;
        
        SUCCEED();
    } catch (const std::exception& e) {
        // 可能未初始化
        GTEST_SKIP() << "Global registry not available: " << e.what();
    }
}

// 测试预加载
TEST_F(IntegrationTest, Preload) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    // 预加载不应该崩溃
    EXPECT_NO_THROW(registry.preload_all());
}

// 测试释放未使用
TEST_F(IntegrationTest, ReleaseUnused) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    // 释放不应该崩溃
    EXPECT_NO_THROW(registry.release_unused());
}

// 端到端测试: MatMul + Softmax
TEST_F(IntegrationTest, MatMulSoftmaxPipeline) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    // 检查所需 kernel 是否可用
    if (!registry.has_kernel("matmul") || !registry.has_kernel("softmax")) {
        GTEST_SKIP() << "Required kernels not available";
    }
    
    const int M = 64, N = 64, K = 64;
    
    // 分配内存
    __half* d_A;
    __half* d_B;
    __half* d_C;
    float* d_scores;
    float* d_probs;
    
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_scores, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_probs, M * N * sizeof(float)));
    
    // 初始化 (简单填充)
    std::vector<__half> h_A(M * K, __float2half(0.1f));
    std::vector<__half> h_B(K * N, __float2half(0.1f));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(__half), cudaMemcpyHostToDevice));
    
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    
    try {
        // 1. MatMul: C = A @ B
        auto matmul = std::make_shared<TritonMatMulKernel>(
            registry.get_raw_kernel("matmul")
        );
        matmul->set_matrices(d_A, d_B, d_C, M, N, K);
        matmul->run(stream);
        
        // 2. 转换为 float (简单实现)
        // 实际应该用专门的 kernel
        
        // 3. Softmax
        auto softmax = std::make_shared<TritonSoftmaxKernel>(
            registry.get_raw_kernel("softmax")
        );
        softmax->set_tensors(d_scores, d_probs, M, N);
        softmax->run(stream);
        
        CUDA_CHECK(cudaStreamSynchronize(stream));
        
        std::cout << "MatMul + Softmax pipeline completed successfully" << std::endl;
        SUCCEED();
        
    } catch (const std::exception& e) {
        FAIL() << "Pipeline failed: " << e.what();
    }
    
    // 清理
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_probs));
}

// 测试错误处理
TEST_F(IntegrationTest, ErrorHandling) {
    KernelRegistry registry(COMPILED_KERNELS_DIR);
    registry.scan_and_register();
    
    // 尝试获取不存在的 kernel
    EXPECT_THROW(
        registry.get_triton_kernel("nonexistent_kernel"),
        std::runtime_error
    );
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

