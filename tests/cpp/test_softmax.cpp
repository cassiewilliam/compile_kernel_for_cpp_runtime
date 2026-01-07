/**
 * @file test_softmax.cpp
 * @brief Softmax Kernel 测试
 */

#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include <numeric>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

class SoftmaxTest : public ::testing::Test {
protected:
    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }
    
    void TearDown() override {
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
    // CPU 参考实现
    void cpu_softmax(const float* input, float* output, int n_rows, int n_cols) {
        for (int row = 0; row < n_rows; ++row) {
            const float* in_row = input + row * n_cols;
            float* out_row = output + row * n_cols;
            
            // 找最大值
            float max_val = *std::max_element(in_row, in_row + n_cols);
            
            // 计算 exp(x - max) 和 sum
            float sum = 0.0f;
            for (int col = 0; col < n_cols; ++col) {
                out_row[col] = std::exp(in_row[col] - max_val);
                sum += out_row[col];
            }
            
            // 归一化
            for (int col = 0; col < n_cols; ++col) {
                out_row[col] /= sum;
            }
        }
    }
    
    // 验证结果
    bool verify_softmax(const float* d_result, const float* cpu_result,
                        int n_rows, int n_cols, float tolerance = 1e-5f) {
        std::vector<float> h_result(n_rows * n_cols);
        CUDA_CHECK(cudaMemcpy(h_result.data(), d_result,
                              n_rows * n_cols * sizeof(float), cudaMemcpyDeviceToHost));
        
        float max_diff = 0.0f;
        
        for (int i = 0; i < n_rows * n_cols; ++i) {
            float diff = std::abs(h_result[i] - cpu_result[i]);
            max_diff = std::max(max_diff, diff);
        }
        
        std::cout << "Max difference: " << max_diff << std::endl;
        return max_diff < tolerance;
    }
    
    // 验证 softmax 属性
    bool verify_softmax_properties(const float* d_result, int n_rows, int n_cols) {
        std::vector<float> h_result(n_rows * n_cols);
        CUDA_CHECK(cudaMemcpy(h_result.data(), d_result,
                              n_rows * n_cols * sizeof(float), cudaMemcpyDeviceToHost));
        
        for (int row = 0; row < n_rows; ++row) {
            const float* row_data = h_result.data() + row * n_cols;
            
            // 检查所有值在 [0, 1] 范围内
            for (int col = 0; col < n_cols; ++col) {
                if (row_data[col] < 0.0f || row_data[col] > 1.0f) {
                    std::cerr << "Value out of range at (" << row << ", " << col 
                              << "): " << row_data[col] << std::endl;
                    return false;
                }
            }
            
            // 检查行和为 1
            float sum = std::accumulate(row_data, row_data + n_cols, 0.0f);
            if (std::abs(sum - 1.0f) > 1e-4f) {
                std::cerr << "Row " << row << " sum = " << sum << " (expected 1.0)" << std::endl;
                return false;
            }
        }
        
        return true;
    }
    
    cudaStream_t stream_;
};

// 测试基本功能
TEST_F(SoftmaxTest, BasicFunctionality) {
    const int n_rows = 32;
    const int n_cols = 128;
    
    // 分配内存
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, n_rows * n_cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n_rows * n_cols * sizeof(float)));
    
    // 初始化输入
    std::vector<float> h_input(n_rows * n_cols);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (auto& v : h_input) {
        v = dist(gen);
    }
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), 
                          n_rows * n_cols * sizeof(float), cudaMemcpyHostToDevice));
    
    // CPU 参考
    std::vector<float> cpu_output(n_rows * n_cols);
    cpu_softmax(h_input.data(), cpu_output.data(), n_rows, n_cols);
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("softmax")) {
            auto softmax = std::make_shared<TritonSoftmaxKernel>(
                registry.get_raw_kernel("softmax")
            );
            
            softmax->set_tensors(d_input, d_output, n_rows, n_cols);
            softmax->run(stream_);
            
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            EXPECT_TRUE(verify_softmax(d_output, cpu_output.data(), n_rows, n_cols));
            EXPECT_TRUE(verify_softmax_properties(d_output, n_rows, n_cols));
        } else {
            GTEST_SKIP() << "Softmax kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// 测试大输入
TEST_F(SoftmaxTest, LargeInput) {
    const int n_rows = 1024;
    const int n_cols = 4096;  // 大于典型的 BLOCK_SIZE
    
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, n_rows * n_cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n_rows * n_cols * sizeof(float)));
    
    std::vector<float> h_input(n_rows * n_cols);
    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (auto& v : h_input) {
        v = dist(gen);
    }
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(),
                          n_rows * n_cols * sizeof(float), cudaMemcpyHostToDevice));
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("softmax")) {
            auto softmax = std::make_shared<TritonSoftmaxKernel>(
                registry.get_raw_kernel("softmax")
            );
            
            softmax->set_tensors(d_input, d_output, n_rows, n_cols);
            softmax->run(stream_);
            
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            EXPECT_TRUE(verify_softmax_properties(d_output, n_rows, n_cols));
        } else {
            GTEST_SKIP() << "Softmax kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// 测试数值稳定性 (大值)
TEST_F(SoftmaxTest, NumericalStabilityLarge) {
    const int n_rows = 16;
    const int n_cols = 64;
    
    float* d_input;
    float* d_output;
    CUDA_CHECK(cudaMalloc(&d_input, n_rows * n_cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, n_rows * n_cols * sizeof(float)));
    
    // 使用大值测试数值稳定性
    std::vector<float> h_input(n_rows * n_cols);
    std::mt19937 gen(456);
    std::uniform_real_distribution<float> dist(80.0f, 100.0f);  // 大值
    for (auto& v : h_input) {
        v = dist(gen);
    }
    
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(),
                          n_rows * n_cols * sizeof(float), cudaMemcpyHostToDevice));
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("softmax")) {
            auto softmax = std::make_shared<TritonSoftmaxKernel>(
                registry.get_raw_kernel("softmax")
            );
            
            softmax->set_tensors(d_input, d_output, n_rows, n_cols);
            softmax->run(stream_);
            
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            // 检查没有 NaN 或 Inf
            std::vector<float> h_output(n_rows * n_cols);
            CUDA_CHECK(cudaMemcpy(h_output.data(), d_output,
                                  n_rows * n_cols * sizeof(float), cudaMemcpyDeviceToHost));
            
            bool has_nan_inf = false;
            for (const auto& v : h_output) {
                if (std::isnan(v) || std::isinf(v)) {
                    has_nan_inf = true;
                    break;
                }
            }
            
            EXPECT_FALSE(has_nan_inf) << "Output contains NaN or Inf";
            EXPECT_TRUE(verify_softmax_properties(d_output, n_rows, n_cols));
        } else {
            GTEST_SKIP() << "Softmax kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

// 测试原地操作
TEST_F(SoftmaxTest, InPlace) {
    const int n_rows = 64;
    const int n_cols = 256;
    
    float* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, n_rows * n_cols * sizeof(float)));
    
    std::vector<float> h_input(n_rows * n_cols);
    std::mt19937 gen(789);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (auto& v : h_input) {
        v = dist(gen);
    }
    
    CUDA_CHECK(cudaMemcpy(d_data, h_input.data(),
                          n_rows * n_cols * sizeof(float), cudaMemcpyHostToDevice));
    
    try {
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        if (registry.has_kernel("softmax")) {
            auto softmax = std::make_shared<TritonSoftmaxKernel>(
                registry.get_raw_kernel("softmax")
            );
            
            // 原地操作: input == output
            softmax->set_tensors(d_data, d_data, n_rows, n_cols);
            softmax->run(stream_);
            
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            
            EXPECT_TRUE(verify_softmax_properties(d_data, n_rows, n_cols));
        } else {
            GTEST_SKIP() << "Softmax kernel not compiled yet";
        }
    } catch (const std::exception& e) {
        GTEST_SKIP() << "Kernel loading failed: " << e.what();
    }
    
    CUDA_CHECK(cudaFree(d_data));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

