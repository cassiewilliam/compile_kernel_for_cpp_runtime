/**
 * @file simple_matmul.cpp
 * @brief 简单的 MatMul 使用示例
 * 
 * 展示如何使用 kernel_runtime 库加载和执行 Triton kernel
 */

#include <iostream>
#include <vector>
#include <random>
#include <cuda_fp16.h>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

int main() {
    std::cout << "=== Triton MatMul Example ===" << std::endl;
    
    // 1. 初始化 CUDA
    CUDA_CHECK(cudaSetDevice(0));
    
    auto device_info = get_device_info(0);
    std::cout << "Device: " << device_info.name << std::endl;
    std::cout << "Compute Capability: " << device_info.compute_capability_major 
              << "." << device_info.compute_capability_minor << std::endl;
    
    // 2. 定义问题规模
    const int M = 1024;
    const int N = 1024;
    const int K = 1024;
    
    std::cout << "\nMatrix sizes:" << std::endl;
    std::cout << "  A: " << M << " x " << K << std::endl;
    std::cout << "  B: " << K << " x " << N << std::endl;
    std::cout << "  C: " << M << " x " << N << std::endl;
    
    // 3. 分配 GPU 内存
    __half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
    
    // 4. 初始化输入数据
    std::vector<__half> h_A(M * K), h_B(K * N);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (auto& v : h_A) v = __float2half(dist(gen));
    for (auto& v : h_B) v = __float2half(dist(gen));
    
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(__half), cudaMemcpyHostToDevice));
    
    // 5. 创建 CUDA stream
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    
    // 6. 加载 kernel
    std::cout << "\nLoading kernel..." << std::endl;
    
    try {
        // 初始化 kernel 注册表
        KernelRegistry registry(COMPILED_KERNELS_DIR);
        registry.scan_and_register();
        
        // 列出可用的 kernels
        auto kernels = registry.list_kernels();
        std::cout << "Available kernels: " << kernels.size() << std::endl;
        for (const auto& k : kernels) {
            std::cout << "  - " << k.name << std::endl;
        }
        
        if (!registry.has_kernel("matmul")) {
            std::cerr << "\nError: MatMul kernel not found!" << std::endl;
            std::cerr << "Please compile kernels first:" << std::endl;
            std::cerr << "  python python/compile_all.py --output compiled_kernels/" << std::endl;
            return 1;
        }
        
        // 获取 matmul kernel
        auto matmul = std::make_shared<TritonMatMulKernel>(
            registry.get_raw_kernel("matmul")
        );
        
        std::cout << "Kernel loaded successfully!" << std::endl;
        
        // 7. 设置参数并执行
        std::cout << "\nRunning MatMul..." << std::endl;
        
        matmul->set_matrices(d_A, d_B, d_C, M, N, K);
        
        // Warmup
        matmul->run(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        
        // 计时
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        
        const int iterations = 100;
        
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < iterations; ++i) {
            matmul->run(stream);
        }
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        
        float total_time_ms;
        CUDA_CHECK(cudaEventElapsedTime(&total_time_ms, start, stop));
        
        float avg_time_ms = total_time_ms / iterations;
        double flops = 2.0 * M * N * K;
        double tflops = flops / (avg_time_ms * 1e-3) / 1e12;
        
        std::cout << "\nResults:" << std::endl;
        std::cout << "  Iterations: " << iterations << std::endl;
        std::cout << "  Average time: " << avg_time_ms << " ms" << std::endl;
        std::cout << "  Performance: " << tflops << " TFLOPS" << std::endl;
        
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        
        // 8. 验证结果 (可选 - 与 CPU 对比)
        std::cout << "\nVerifying result (first few elements)..." << std::endl;
        
        std::vector<__half> h_C(M * N);
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(__half), cudaMemcpyDeviceToHost));
        
        std::cout << "  C[0,0] = " << __half2float(h_C[0]) << std::endl;
        std::cout << "  C[0,1] = " << __half2float(h_C[1]) << std::endl;
        std::cout << "  C[1,0] = " << __half2float(h_C[N]) << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    // 清理
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    
    std::cout << "\nDone!" << std::endl;
    
    return 0;
}

