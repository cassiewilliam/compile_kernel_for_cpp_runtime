/**
 * @file benchmark_triton.cpp
 * @brief Triton Kernel 专项性能测试
 */

#include <benchmark/benchmark.h>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <random>
#include <cuda_fp16.h>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

// ============================================================================
// 手动计时版本 (更精确)
// ============================================================================

struct BenchmarkResult {
    std::string name;
    int M, N, K;
    double avg_time_ms;
    double min_time_ms;
    double max_time_ms;
    double tflops;
    double bandwidth_gb_s;
};

class TritonBenchmark {
public:
    TritonBenchmark() {
        CUDA_CHECK(cudaSetDevice(0));
        
        registry_ = std::make_unique<KernelRegistry>(COMPILED_KERNELS_DIR);
        registry_->scan_and_register();
    }
    
    ~TritonBenchmark() = default;
    
    BenchmarkResult benchmark_matmul(int M, int N, int K, int iterations = 100) {
        BenchmarkResult result;
        result.name = "matmul";
        result.M = M;
        result.N = N;
        result.K = K;
        
        // 分配内存
        __half *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(__half)));
        
        // 初始化
        std::vector<__half> h_A(M * K), h_B(K * N);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : h_A) v = __float2half(dist(gen));
        for (auto& v : h_B) v = __float2half(dist(gen));
        
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(__half), cudaMemcpyHostToDevice));
        
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        
        // CUDA events for precise timing
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        
        try {
            if (!registry_->has_kernel("matmul")) {
                throw std::runtime_error("MatMul kernel not available");
            }
            
            auto matmul = std::make_shared<TritonMatMulKernel>(
                registry_->get_raw_kernel("matmul")
            );
            
            matmul->set_matrices(d_A, d_B, d_C, M, N, K);
            
            // Warmup
            for (int i = 0; i < 10; ++i) {
                matmul->run(stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            
            // Benchmark
            std::vector<float> times(iterations);
            
            for (int i = 0; i < iterations; ++i) {
                CUDA_CHECK(cudaEventRecord(start, stream));
                matmul->run(stream);
                CUDA_CHECK(cudaEventRecord(stop, stream));
                CUDA_CHECK(cudaEventSynchronize(stop));
                
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                times[i] = ms;
            }
            
            // 计算统计
            float sum = 0, min_t = times[0], max_t = times[0];
            for (float t : times) {
                sum += t;
                min_t = std::min(min_t, t);
                max_t = std::max(max_t, t);
            }
            
            result.avg_time_ms = sum / iterations;
            result.min_time_ms = min_t;
            result.max_time_ms = max_t;
            
            // TFLOPS
            double flops = 2.0 * M * N * K;
            result.tflops = flops / (result.avg_time_ms * 1e-3) / 1e12;
            
            // 带宽
            size_t bytes = (M * K + K * N + M * N) * sizeof(__half);
            result.bandwidth_gb_s = bytes / (result.avg_time_ms * 1e-3) / 1e9;
            
        } catch (const std::exception& e) {
            std::cerr << "Benchmark failed: " << e.what() << std::endl;
            result.avg_time_ms = -1;
        }
        
        // 清理
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        
        return result;
    }
    
    void run_all() {
        std::cout << "\n";
        std::cout << "╔══════════════════════════════════════════════════════════════════════════════╗" << std::endl;
        std::cout << "║                           Triton Kernel Benchmarks                            ║" << std::endl;
        std::cout << "╠══════════════════════════════════════════════════════════════════════════════╣" << std::endl;
        
        // 设备信息
        auto info = get_device_info(0);
        std::cout << "║ Device: " << std::left << std::setw(68) << info.name << " ║" << std::endl;
        std::cout << "║ SM: " << std::left << std::setw(72) 
                  << ("sm_" + std::to_string(info.compute_capability_major * 10 + info.compute_capability_minor)) 
                  << " ║" << std::endl;
        std::cout << "╠══════════════════════════════════════════════════════════════════════════════╣" << std::endl;
        
        // MatMul benchmarks
        std::cout << "║                                  MatMul                                       ║" << std::endl;
        std::cout << "╠═════════════════════════╦═══════════════╦═══════════════╦═════════════════════╣" << std::endl;
        std::cout << "║      Size (MxNxK)       ║   Avg (ms)    ║   TFLOPS      ║     Bandwidth       ║" << std::endl;
        std::cout << "╠═════════════════════════╬═══════════════╬═══════════════╬═════════════════════╣" << std::endl;
        
        std::vector<std::tuple<int, int, int>> sizes = {
            {256, 256, 256},
            {512, 512, 512},
            {1024, 1024, 1024},
            {2048, 2048, 2048},
            {4096, 4096, 4096},
            {8192, 8192, 8192},
            // LLM 常见尺寸
            {1, 4096, 4096},
            {32, 4096, 4096},
            {128, 4096, 4096},
            {512, 4096, 4096},
            {2048, 4096, 11008},  // Llama MLP
        };
        
        for (const auto& [M, N, K] : sizes) {
            auto result = benchmark_matmul(M, N, K, 50);
            
            if (result.avg_time_ms > 0) {
                std::cout << "║ " << std::right << std::setw(5) << M 
                          << " x " << std::setw(5) << N 
                          << " x " << std::setw(5) << K << "     ║ "
                          << std::fixed << std::setprecision(3) << std::setw(11) << result.avg_time_ms << "   ║ "
                          << std::fixed << std::setprecision(2) << std::setw(11) << result.tflops << "   ║ "
                          << std::fixed << std::setprecision(1) << std::setw(13) << result.bandwidth_gb_s << " GB/s  ║"
                          << std::endl;
            } else {
                std::cout << "║ " << std::right << std::setw(5) << M 
                          << " x " << std::setw(5) << N 
                          << " x " << std::setw(5) << K << "     ║ "
                          << std::setw(11) << "FAILED" << "   ║ "
                          << std::setw(11) << "-" << "   ║ "
                          << std::setw(17) << "-" << "  ║"
                          << std::endl;
            }
        }
        
        std::cout << "╚═════════════════════════╩═══════════════╩═══════════════╩═════════════════════╝" << std::endl;
        std::cout << "\n";
    }
    
private:
    std::unique_ptr<KernelRegistry> registry_;
};

int main(int argc, char** argv) {
    TritonBenchmark benchmark;
    benchmark.run_all();
    
    return 0;
}

