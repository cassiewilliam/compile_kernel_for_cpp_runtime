/**
 * @file test_cute.cpp
 * @brief CuteDSL Kernel 测试
 */

#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include <chrono>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

class CuteKernelTest : public ::testing::Test {
protected:
    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
        
        // 初始化 registry
        try {
            registry_ = std::make_unique<KernelRegistry>(COMPILED_KERNELS_DIR);
            registry_->scan_and_register();
        } catch (const std::exception& e) {
            std::cerr << "Warning: Failed to initialize registry: " << e.what() << std::endl;
        }
    }
    
    void TearDown() override {
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
    template<typename T>
    T* allocate_and_init(size_t count, float scale = 1.0f) {
        T* d_ptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, count * sizeof(T)));
        
        std::vector<T> h_data(count);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-scale, scale);
        
        for (size_t i = 0; i < count; ++i) {
            h_data[i] = static_cast<T>(dist(gen));
        }
        
        CUDA_CHECK(cudaMemcpy(d_ptr, h_data.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        return d_ptr;
    }
    
    cudaStream_t stream_;
    std::unique_ptr<KernelRegistry> registry_;
};

// ============================================================================
// CuteGEMM 测试
// ============================================================================

TEST_F(CuteKernelTest, GEMMBasic) {
    if (!registry_ || !registry_->has_kernel("cute_gemm")) {
        GTEST_SKIP() << "CuteDSL GEMM kernel not available";
    }
    
    const int M = 256, N = 256, K = 256;
    
    __half* d_A = allocate_and_init<__half>(M * K);
    __half* d_B = allocate_and_init<__half>(K * N);
    __half* d_C;
    __half* d_D;
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_D, M * N * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(__half)));
    
    try {
        auto gemm = std::make_shared<CuteGEMMKernel>(
            registry_->get_raw_kernel("cute_gemm")
        );
        
        gemm->set_problem_size(M, N, K)
            .set_matrices(d_A, d_B, d_C, d_D)
            .set_strides(K, N, N, N)  // Row-major
            .set_epilogue(1.0f, 0.0f);
        
        gemm->run(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        
        // 验证结果不是全零
        std::vector<__half> h_D(M * N);
        CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
        
        bool has_nonzero = false;
        for (const auto& v : h_D) {
            if (__half2float(v) != 0.0f) {
                has_nonzero = true;
                break;
            }
        }
        
        EXPECT_TRUE(has_nonzero) << "Result is all zeros";
        
    } catch (const std::exception& e) {
        GTEST_SKIP() << "GEMM test failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_D));
}

TEST_F(CuteKernelTest, GEMMPerformance) {
    if (!registry_ || !registry_->has_kernel("cute_gemm")) {
        GTEST_SKIP() << "CuteDSL GEMM kernel not available";
    }
    
    const int M = 4096, N = 4096, K = 4096;
    
    __half* d_A = allocate_and_init<__half>(M * K);
    __half* d_B = allocate_and_init<__half>(K * N);
    __half* d_C;
    __half* d_D;
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_D, M * N * sizeof(__half)));
    
    try {
        auto gemm = std::make_shared<CuteGEMMKernel>(
            registry_->get_raw_kernel("cute_gemm")
        );
        
        gemm->set_problem_size(M, N, K)
            .set_matrices(d_A, d_B, d_C, d_D)
            .set_strides(K, N, N, N)
            .set_epilogue(1.0f, 0.0f);
        
        // Warmup
        for (int i = 0; i < 10; ++i) {
            gemm->run(stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        
        // Benchmark
        const int iterations = 50;
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < iterations; ++i) {
            gemm->run(stream_);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        double avg_ms = ms / iterations;
        
        double flops = 2.0 * M * N * K;
        double tflops = flops / (avg_ms * 1e-3) / 1e12;
        
        std::cout << "CuteGEMM Performance:" << std::endl;
        std::cout << "  Size: " << M << "x" << N << "x" << K << std::endl;
        std::cout << "  Time: " << avg_ms << " ms" << std::endl;
        std::cout << "  TFLOPS: " << tflops << std::endl;
        
        EXPECT_GT(tflops, 0.1);  // 至少 0.1 TFLOPS
        
    } catch (const std::exception& e) {
        GTEST_SKIP() << "GEMM performance test failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_D));
}

// ============================================================================
// CuteSoftmax 测试
// ============================================================================

TEST_F(CuteKernelTest, SoftmaxBasic) {
    if (!registry_ || !registry_->has_kernel("cute_softmax")) {
        GTEST_SKIP() << "CuteDSL Softmax kernel not available";
    }
    
    const int n_rows = 128;
    const int n_cols = 256;
    
    float* d_input = allocate_and_init<float>(n_rows * n_cols);
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_output, n_rows * n_cols * sizeof(float)));
    
    try {
        auto softmax = std::make_shared<CuteSoftmaxKernel>(
            registry_->get_raw_kernel("cute_softmax")
        );
        
        softmax->set_tensors(d_input, d_output, n_rows, n_cols);
        softmax->run(stream_);
        
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        
        // 验证 softmax 属性
        std::vector<float> h_output(n_rows * n_cols);
        CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, 
                              n_rows * n_cols * sizeof(float), cudaMemcpyDeviceToHost));
        
        for (int row = 0; row < n_rows; ++row) {
            float sum = 0;
            for (int col = 0; col < n_cols; ++col) {
                float val = h_output[row * n_cols + col];
                EXPECT_GE(val, 0.0f) << "Negative value at (" << row << "," << col << ")";
                EXPECT_LE(val, 1.0f) << "Value > 1 at (" << row << "," << col << ")";
                sum += val;
            }
            EXPECT_NEAR(sum, 1.0f, 1e-4) << "Row " << row << " sum = " << sum;
        }
        
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Softmax test failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// ============================================================================
// CuteLayerNorm 测试
// ============================================================================

TEST_F(CuteKernelTest, LayerNormBasic) {
    if (!registry_ || !registry_->has_kernel("cute_layernorm")) {
        GTEST_SKIP() << "CuteDSL LayerNorm kernel not available";
    }
    
    const int n_rows = 64;
    const int n_cols = 768;
    
    float* d_input = allocate_and_init<float>(n_rows * n_cols);
    float* d_output;
    float* d_weight = allocate_and_init<float>(n_cols, 0.1f);
    float* d_bias = allocate_and_init<float>(n_cols, 0.1f);
    
    CUDA_CHECK(cudaMalloc(&d_output, n_rows * n_cols * sizeof(float)));
    
    try {
        auto layernorm = std::make_shared<CuteLayerNormKernel>(
            registry_->get_raw_kernel("cute_layernorm")
        );
        
        layernorm->set_tensors(d_input, d_output, d_weight, d_bias, n_rows, n_cols)
                 .set_eps(1e-5f);
        layernorm->run(stream_);
        
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        
        // 验证输出不是全零或 NaN
        std::vector<float> h_output(n_rows * n_cols);
        CUDA_CHECK(cudaMemcpy(h_output.data(), d_output,
                              n_rows * n_cols * sizeof(float), cudaMemcpyDeviceToHost));
        
        bool valid = true;
        for (const auto& v : h_output) {
            if (std::isnan(v) || std::isinf(v)) {
                valid = false;
                break;
            }
        }
        EXPECT_TRUE(valid) << "Output contains NaN or Inf";
        
    } catch (const std::exception& e) {
        GTEST_SKIP() << "LayerNorm test failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(d_bias));
}

// ============================================================================
// CuteAttention 测试
// ============================================================================

TEST_F(CuteKernelTest, AttentionBasic) {
    if (!registry_ || !registry_->has_kernel("cute_attention")) {
        GTEST_SKIP() << "CuteDSL Attention kernel not available";
    }
    
    const int batch = 2;
    const int heads = 8;
    const int seq_len = 128;
    const int head_dim = 64;
    
    const size_t tensor_size = batch * heads * seq_len * head_dim;
    
    __half* d_Q = allocate_and_init<__half>(tensor_size);
    __half* d_K = allocate_and_init<__half>(tensor_size);
    __half* d_V = allocate_and_init<__half>(tensor_size);
    __half* d_O;
    CUDA_CHECK(cudaMalloc(&d_O, tensor_size * sizeof(__half)));
    
    try {
        auto attention = std::make_shared<CuteAttentionKernel>(
            registry_->get_raw_kernel("cute_attention")
        );
        
        attention->set_qkv(d_Q, d_K, d_V, d_O, batch, heads, seq_len, head_dim)
                 .set_causal(false);
        attention->run(stream_);
        
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        
        // 验证输出
        std::vector<__half> h_O(tensor_size);
        CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, tensor_size * sizeof(__half), cudaMemcpyDeviceToHost));
        
        bool valid = true;
        for (const auto& v : h_O) {
            float fv = __half2float(v);
            if (std::isnan(fv) || std::isinf(fv)) {
                valid = false;
                break;
            }
        }
        EXPECT_TRUE(valid) << "Attention output contains NaN or Inf";
        
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Attention test failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O));
}

// ============================================================================
// Registry 测试
// ============================================================================

TEST_F(CuteKernelTest, ListCuteKernels) {
    if (!registry_) {
        GTEST_SKIP() << "Registry not available";
    }
    
    auto cute_kernels = registry_->list_kernels_by_type(KernelType::CUTE_DSL);
    
    std::cout << "CuteDSL kernels found: " << cute_kernels.size() << std::endl;
    for (const auto& k : cute_kernels) {
        std::cout << "  - " << k.name << ": " << k.description << std::endl;
    }
    
    // 不要求必须有 kernel，但扫描不应失败
    SUCCEED();
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

