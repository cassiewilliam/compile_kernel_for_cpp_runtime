/**
 * @file benchmark_all.cpp
 * @brief 综合性能测试
 */

#include <benchmark/benchmark.h>
#include <random>
#include <cuda_fp16.h>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

// ============================================================================
// MatMul Benchmarks
// ============================================================================

class MatMulBenchmark : public benchmark::Fixture {
public:
    void SetUp(const benchmark::State& state) override {
        M_ = state.range(0);
        N_ = state.range(1);
        K_ = state.range(2);
        
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
        
        // 分配内存
        CUDA_CHECK(cudaMalloc(&d_A_, M_ * K_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_B_, K_ * N_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_C_, M_ * N_ * sizeof(__half)));
        
        // 初始化数据
        std::vector<__half> h_A(M_ * K_), h_B(K_ * N_);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        for (auto& v : h_A) v = __float2half(dist(gen));
        for (auto& v : h_B) v = __float2half(dist(gen));
        
        CUDA_CHECK(cudaMemcpy(d_A_, h_A.data(), M_ * K_ * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B_, h_B.data(), K_ * N_ * sizeof(__half), cudaMemcpyHostToDevice));
        
        // 加载 kernel
        try {
            registry_ = std::make_unique<KernelRegistry>(COMPILED_KERNELS_DIR);
            registry_->scan_and_register();
            
            if (registry_->has_kernel("matmul")) {
                matmul_ = std::make_shared<TritonMatMulKernel>(
                    registry_->get_raw_kernel("matmul")
                );
                kernel_available_ = true;
            }
        } catch (...) {
            kernel_available_ = false;
        }
    }
    
    void TearDown(const benchmark::State&) override {
        CUDA_CHECK(cudaFree(d_A_));
        CUDA_CHECK(cudaFree(d_B_));
        CUDA_CHECK(cudaFree(d_C_));
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
protected:
    int M_, N_, K_;
    __half *d_A_, *d_B_, *d_C_;
    cudaStream_t stream_;
    std::unique_ptr<KernelRegistry> registry_;
    std::shared_ptr<TritonMatMulKernel> matmul_;
    bool kernel_available_ = false;
};

BENCHMARK_DEFINE_F(MatMulBenchmark, Triton)(benchmark::State& state) {
    if (!kernel_available_) {
        state.SkipWithError("Kernel not available");
        return;
    }
    
    matmul_->set_matrices(d_A_, d_B_, d_C_, M_, N_, K_);
    
    // Warmup
    matmul_->run(stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    
    for (auto _ : state) {
        matmul_->run(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    
    // 计算统计
    double flops = 2.0 * M_ * N_ * K_;
    state.counters["TFLOPS"] = benchmark::Counter(
        flops, benchmark::Counter::kIsIterationInvariantRate, 
        benchmark::Counter::kIs1000
    );
    state.counters["M"] = M_;
    state.counters["N"] = N_;
    state.counters["K"] = K_;
}

// 不同矩阵尺寸
BENCHMARK_REGISTER_F(MatMulBenchmark, Triton)
    ->Args({256, 256, 256})
    ->Args({512, 512, 512})
    ->Args({1024, 1024, 1024})
    ->Args({2048, 2048, 2048})
    ->Args({4096, 4096, 4096})
    ->Unit(benchmark::kMicrosecond);

// 非方阵
BENCHMARK_REGISTER_F(MatMulBenchmark, Triton)
    ->Args({1, 4096, 4096})     // batch=1 GEMV
    ->Args({32, 4096, 4096})    // small batch
    ->Args({128, 4096, 4096})   // medium batch
    ->Args({4096, 4096, 128})   // reduction
    ->Unit(benchmark::kMicrosecond);

// ============================================================================
// Softmax Benchmarks
// ============================================================================

class SoftmaxBenchmark : public benchmark::Fixture {
public:
    void SetUp(const benchmark::State& state) override {
        n_rows_ = state.range(0);
        n_cols_ = state.range(1);
        
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
        
        CUDA_CHECK(cudaMalloc(&d_input_, n_rows_ * n_cols_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_, n_rows_ * n_cols_ * sizeof(float)));
        
        std::vector<float> h_input(n_rows_ * n_cols_);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        for (auto& v : h_input) v = dist(gen);
        
        CUDA_CHECK(cudaMemcpy(d_input_, h_input.data(), 
                              n_rows_ * n_cols_ * sizeof(float), cudaMemcpyHostToDevice));
        
        try {
            registry_ = std::make_unique<KernelRegistry>(COMPILED_KERNELS_DIR);
            registry_->scan_and_register();
            
            if (registry_->has_kernel("softmax")) {
                softmax_ = std::make_shared<TritonSoftmaxKernel>(
                    registry_->get_raw_kernel("softmax")
                );
                kernel_available_ = true;
            }
        } catch (...) {
            kernel_available_ = false;
        }
    }
    
    void TearDown(const benchmark::State&) override {
        CUDA_CHECK(cudaFree(d_input_));
        CUDA_CHECK(cudaFree(d_output_));
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
protected:
    int n_rows_, n_cols_;
    float *d_input_, *d_output_;
    cudaStream_t stream_;
    std::unique_ptr<KernelRegistry> registry_;
    std::shared_ptr<TritonSoftmaxKernel> softmax_;
    bool kernel_available_ = false;
};

BENCHMARK_DEFINE_F(SoftmaxBenchmark, Triton)(benchmark::State& state) {
    if (!kernel_available_) {
        state.SkipWithError("Kernel not available");
        return;
    }
    
    softmax_->set_tensors(d_input_, d_output_, n_rows_, n_cols_);
    
    // Warmup
    softmax_->run(stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    
    for (auto _ : state) {
        softmax_->run(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    
    // 计算带宽
    size_t bytes = 2 * n_rows_ * n_cols_ * sizeof(float);  // read + write
    state.counters["GB/s"] = benchmark::Counter(
        bytes, benchmark::Counter::kIsIterationInvariantRate,
        benchmark::Counter::kIs1024
    );
    state.counters["Rows"] = n_rows_;
    state.counters["Cols"] = n_cols_;
}

BENCHMARK_REGISTER_F(SoftmaxBenchmark, Triton)
    ->Args({1024, 128})
    ->Args({1024, 256})
    ->Args({1024, 512})
    ->Args({1024, 1024})
    ->Args({1024, 2048})
    ->Args({1024, 4096})
    ->Args({4096, 4096})
    ->Args({8192, 4096})
    ->Unit(benchmark::kMicrosecond);

// ============================================================================
// cuBLAS 对比 (如果可用)
// ============================================================================

#ifdef USE_CUBLAS
#include <cublas_v2.h>

class CuBLASBenchmark : public benchmark::Fixture {
public:
    void SetUp(const benchmark::State& state) override {
        M_ = state.range(0);
        N_ = state.range(1);
        K_ = state.range(2);
        
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
        cublasCreate(&handle_);
        cublasSetStream(handle_, stream_);
        
        CUDA_CHECK(cudaMalloc(&d_A_, M_ * K_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_B_, K_ * N_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_C_, M_ * N_ * sizeof(__half)));
        
        std::vector<__half> h_A(M_ * K_), h_B(K_ * N_);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        for (auto& v : h_A) v = __float2half(dist(gen));
        for (auto& v : h_B) v = __float2half(dist(gen));
        
        CUDA_CHECK(cudaMemcpy(d_A_, h_A.data(), M_ * K_ * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B_, h_B.data(), K_ * N_ * sizeof(__half), cudaMemcpyHostToDevice));
    }
    
    void TearDown(const benchmark::State&) override {
        CUDA_CHECK(cudaFree(d_A_));
        CUDA_CHECK(cudaFree(d_B_));
        CUDA_CHECK(cudaFree(d_C_));
        cublasDestroy(handle_);
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
protected:
    int M_, N_, K_;
    __half *d_A_, *d_B_, *d_C_;
    cudaStream_t stream_;
    cublasHandle_t handle_;
};

BENCHMARK_DEFINE_F(CuBLASBenchmark, HGEMM)(benchmark::State& state) {
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
    
    // Warmup
    cublasHgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N,
                N_, M_, K_, &alpha, d_B_, N_, d_A_, K_, &beta, d_C_, N_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    
    for (auto _ : state) {
        cublasHgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N,
                    N_, M_, K_, &alpha, d_B_, N_, d_A_, K_, &beta, d_C_, N_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    
    double flops = 2.0 * M_ * N_ * K_;
    state.counters["TFLOPS"] = benchmark::Counter(
        flops, benchmark::Counter::kIsIterationInvariantRate,
        benchmark::Counter::kIs1000
    );
}

BENCHMARK_REGISTER_F(CuBLASBenchmark, HGEMM)
    ->Args({1024, 1024, 1024})
    ->Args({2048, 2048, 2048})
    ->Args({4096, 4096, 4096})
    ->Unit(benchmark::kMicrosecond);

#endif  // USE_CUBLAS

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    // 打印设备信息
    auto info = kernel_runtime::get_device_info(0);
    std::cout << "========================================" << std::endl;
    std::cout << "Benchmark Configuration" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Device: " << info.name << std::endl;
    std::cout << "Compute Capability: " << info.compute_capability_major 
              << "." << info.compute_capability_minor << std::endl;
    std::cout << "Memory: " << (info.total_memory / 1024 / 1024 / 1024) << " GB" << std::endl;
    std::cout << "SMs: " << info.multiprocessor_count << std::endl;
    std::cout << "========================================" << std::endl;
    
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    
    return 0;
}

