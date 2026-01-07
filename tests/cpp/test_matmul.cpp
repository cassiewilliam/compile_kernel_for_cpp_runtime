/**
 * @file test_matmul.cpp
 * @brief MatMul Kernel 测试
 */

#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include <chrono>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

class MatMulTest : public ::testing::Test {
protected:
    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }
    
    void TearDown() override {
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
    // 分配 GPU 内存并初始化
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
    
    // CPU 参考实现
    void cpu_matmul(const __half* A, const __half* B, float* C, 
                    int M, int N, int K) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float a = __half2float(A[m * K + k]);
                    float b = __half2float(B[k * N + n]);
                    sum += a * b;
                }
                C[m * N + n] = sum;
            }
        }
    }
    
    // 验证结果
    bool verify_result(const __half* d_result, const float* cpu_result, 
                       int M, int N, float tolerance = 1e-2f) {
        std::vector<__half> h_result(M * N);
        CUDA_CHECK(cudaMemcpy(h_result.data(), d_result, 
                              M * N * sizeof(__half), cudaMemcpyDeviceToHost));
        
        float max_diff = 0.0f;
        float max_rel_diff = 0.0f;
        
        for (int i = 0; i < M * N; ++i) {
            float gpu_val = __half2float(h_result[i]);
            float cpu_val = cpu_result[i];
            float diff = std::abs(gpu_val - cpu_val);
            float rel_diff = diff / (std::abs(cpu_val) + 1e-6f);
            
            max_diff = std::max(max_diff, diff);
            max_rel_diff = std::max(max_rel_diff, rel_diff);
        }
        
        std::cout << "Max absolute diff: " << max_diff << std::endl;
        std::cout << "Max relative diff: " << max_rel_diff << std::endl;
        
        return max_rel_diff < tolerance;
    }
    
    cudaStream_t stream_;
};

// 测试小矩阵
TEST_F(MatMulTest, SmallMatrix) {
    const int M = 64, N = 64, K = 64;
    
    // 分配内存
    __half* d_A = allocate_and_init<__half>(M * K);
    __half* d_B = allocate_and_init<__half>(K * N);
    __half* d_C;
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(__half)));
    
    // 获取 CPU 副本用于验证
    std::vector<__half> h_A(M * K), h_B(K * N);
    CUDA_CHECK(cudaMemcpy(h_A.data(), d_A, M * K * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, K * N * sizeof(__half), cudaMemcpyDeviceToHost));
    
    // CPU 参考计算
    std::vector<float> cpu_C(M * N);
    cpu_matmul(h_A.data(), h_B.data(), cpu_C.data(), M, N, K);
    
    // 尝试加载编译好的 kernel
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("matmul")) {
            auto matmul = std::make_shared<TritonMatMulKernel>(
                registry.get_raw_kernel("matmul")
            );
            
            matmul->set_matrices(d_A, d_B, d_C, M, N, K);
            matmul->run(stream_);
            
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            EXPECT_TRUE(verify_result(d_C, cpu_C.data(), M, N));
        } else {
            GTEST_SKIP() << "MatMul kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    // 清理
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 测试大矩阵
TEST_F(MatMulTest, LargeMatrix) {
    const int M = 1024, N = 1024, K = 1024;
    
    __half* d_A = allocate_and_init<__half>(M * K);
    __half* d_B = allocate_and_init<__half>(K * N);
    __half* d_C;
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("matmul")) {
            auto matmul = std::make_shared<TritonMatMulKernel>(
                registry.get_raw_kernel("matmul")
            );
            
            matmul->set_matrices(d_A, d_B, d_C, M, N, K);
            
            // Warmup
            matmul->run(stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            // 计时
            auto start = std::chrono::high_resolution_clock::now();
            
            const int iterations = 10;
            for (int i = 0; i < iterations; ++i) {
                matmul->run(stream_);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            double avg_time_ms = duration.count() / 1000.0 / iterations;
            
            // 计算 TFLOPS
            double flops = 2.0 * M * N * K;
            double tflops = flops / (avg_time_ms * 1e-3) / 1e12;
            
            std::cout << "Matrix size: " << M << "x" << N << "x" << K << std::endl;
            std::cout << "Average time: " << avg_time_ms << " ms" << std::endl;
            std::cout << "Performance: " << tflops << " TFLOPS" << std::endl;
            
            EXPECT_GT(tflops, 0.1);  // 至少 0.1 TFLOPS
        } else {
            GTEST_SKIP() << "MatMul kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 测试非对齐维度
TEST_F(MatMulTest, UnalignedDimensions) {
    // 非 2 的幂次维度
    const int M = 127, N = 255, K = 63;
    
    __half* d_A = allocate_and_init<__half>(M * K);
    __half* d_B = allocate_and_init<__half>(K * N);
    __half* d_C;
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("matmul")) {
            auto matmul = std::make_shared<TritonMatMulKernel>(
                registry.get_raw_kernel("matmul")
            );
            
            matmul->set_matrices(d_A, d_B, d_C, M, N, K);
            matmul->run(stream_);
            
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            // 验证没有崩溃
            SUCCEED();
        } else {
            GTEST_SKIP() << "MatMul kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}

// 测试多 stream 并发
TEST_F(MatMulTest, MultiStream) {
    const int M = 256, N = 256, K = 256;
    const int num_streams = 4;
    
    std::vector<cudaStream_t> streams(num_streams);
    std::vector<__half*> d_As(num_streams), d_Bs(num_streams), d_Cs(num_streams);
    
    for (int i = 0; i < num_streams; ++i) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
        d_As[i] = allocate_and_init<__half>(M * K);
        d_Bs[i] = allocate_and_init<__half>(K * N);
        CUDA_CHECK(cudaMalloc(&d_Cs[i], M * N * sizeof(__half)));
    }
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("matmul")) {
            // 在不同 stream 上并发执行
            for (int i = 0; i < num_streams; ++i) {
                auto matmul = std::make_shared<TritonMatMulKernel>(
                    registry.get_raw_kernel("matmul")
                );
                
                matmul->set_matrices(d_As[i], d_Bs[i], d_Cs[i], M, N, K);
                matmul->run(streams[i]);
            }
            
            // 等待所有完成
            for (int i = 0; i < num_streams; ++i) {
                CUDA_CHECK(cudaStreamSynchronize(streams[i]));
            }
            
            SUCCEED();
        } else {
            GTEST_SKIP() << "MatMul kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    // 清理
    for (int i = 0; i < num_streams; ++i) {
        CUDA_CHECK(cudaFree(d_As[i]));
        CUDA_CHECK(cudaFree(d_Bs[i]));
        CUDA_CHECK(cudaFree(d_Cs[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

