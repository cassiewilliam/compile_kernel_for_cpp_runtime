/**
 * @file benchmark_cute.cpp
 * @brief CuteDSL Kernel 性能测试
 */

#include <benchmark/benchmark.h>
#include <random>
#include <iostream>
#include <iomanip>
#include <cuda_fp16.h>

#include "kernel_runtime.hpp"

using namespace kernel_runtime;

// ============================================================================
// CuteGEMM Benchmark
// ============================================================================

class CuteGEMMBenchmark : public benchmark::Fixture {
public:
    void SetUp(const benchmark::State& state) override {
        M_ = state.range(0);
        N_ = state.range(1);
        K_ = state.range(2);
        
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
        
        CUDA_CHECK(cudaMalloc(&d_A_, M_ * K_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_B_, K_ * N_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_C_, M_ * N_ * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_D_, M_ * N_ * sizeof(__half)));
        
        std::vector<__half> h_A(M_ * K_), h_B(K_ * N_);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        for (auto& v : h_A) v = __float2half(dist(gen));
        for (auto& v : h_B) v = __float2half(dist(gen));
        
        CUDA_CHECK(cudaMemcpy(d_A_, h_A.data(), M_ * K_ * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B_, h_B.data(), K_ * N_ * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_C_, 0, M_ * N_ * sizeof(__half)));
        
        try {
            registry_ = std::make_unique<KernelRegistry>(COMPILED_KERNELS_DIR);
            registry_->scan_and_register();
            
            if (registry_->has_kernel("cute_gemm")) {
                gemm_ = std::make_shared<CuteGEMMKernel>(
                    registry_->get_raw_kernel("cute_gemm")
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
        CUDA_CHECK(cudaFree(d_D_));
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
protected:
    int M_, N_, K_;
    __half *d_A_, *d_B_, *d_C_, *d_D_;
    cudaStream_t stream_;
    std::unique_ptr<KernelRegistry> registry_;
    std::shared_ptr<CuteGEMMKernel> gemm_;
    bool kernel_available_ = false;
};

BENCHMARK_DEFINE_F(CuteGEMMBenchmark, GEMM)(benchmark::State& state) {
    if (!kernel_available_) {
        state.SkipWithError("CuteGEMM kernel not available");
        return;
    }
    
    gemm_->set_problem_size(M_, N_, K_)
         .set_matrices(d_A_, d_B_, d_C_, d_D_)
         .set_strides(K_, N_, N_, N_)
         .set_epilogue(1.0f, 0.0f);
    
    // Warmup
    gemm_->run(stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    
    for (auto _ : state) {
        gemm_->run(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    
    double flops = 2.0 * M_ * N_ * K_;
    state.counters["TFLOPS"] = benchmark::Counter(
        flops, benchmark::Counter::kIsIterationInvariantRate,
        benchmark::Counter::kIs1000
    );
}

BENCHMARK_REGISTER_F(CuteGEMMBenchmark, GEMM)
    ->Args({256, 256, 256})
    ->Args({512, 512, 512})
    ->Args({1024, 1024, 1024})
    ->Args({2048, 2048, 2048})
    ->Args({4096, 4096, 4096})
    ->Unit(benchmark::kMicrosecond);

// ============================================================================
// CuteSoftmax Benchmark
// ============================================================================

class CuteSoftmaxBenchmark : public benchmark::Fixture {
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
            
            if (registry_->has_kernel("cute_softmax")) {
                softmax_ = std::make_shared<CuteSoftmaxKernel>(
                    registry_->get_raw_kernel("cute_softmax")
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
    std::shared_ptr<CuteSoftmaxKernel> softmax_;
    bool kernel_available_ = false;
};

BENCHMARK_DEFINE_F(CuteSoftmaxBenchmark, Softmax)(benchmark::State& state) {
    if (!kernel_available_) {
        state.SkipWithError("CuteSoftmax kernel not available");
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
    
    size_t bytes = 2 * n_rows_ * n_cols_ * sizeof(float);
    state.counters["GB/s"] = benchmark::Counter(
        bytes, benchmark::Counter::kIsIterationInvariantRate,
        benchmark::Counter::kIs1024
    );
}

BENCHMARK_REGISTER_F(CuteSoftmaxBenchmark, Softmax)
    ->Args({1024, 256})
    ->Args({1024, 512})
    ->Args({1024, 1024})
    ->Args({1024, 2048})
    ->Args({1024, 4096})
    ->Unit(benchmark::kMicrosecond);

// ============================================================================
// CuteAttention Benchmark
// ============================================================================

class CuteAttentionBenchmark : public benchmark::Fixture {
public:
    void SetUp(const benchmark::State& state) override {
        batch_ = state.range(0);
        heads_ = state.range(1);
        seq_len_ = state.range(2);
        head_dim_ = state.range(3);
        
        size_t tensor_size = batch_ * heads_ * seq_len_ * head_dim_;
        
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&stream_));
        
        CUDA_CHECK(cudaMalloc(&d_Q_, tensor_size * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_K_, tensor_size * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_V_, tensor_size * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_O_, tensor_size * sizeof(__half)));
        
        std::vector<__half> h_data(tensor_size);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : h_data) v = __float2half(dist(gen));
        
        CUDA_CHECK(cudaMemcpy(d_Q_, h_data.data(), tensor_size * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K_, h_data.data(), tensor_size * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V_, h_data.data(), tensor_size * sizeof(__half), cudaMemcpyHostToDevice));
        
        try {
            registry_ = std::make_unique<KernelRegistry>(COMPILED_KERNELS_DIR);
            registry_->scan_and_register();
            
            if (registry_->has_kernel("cute_attention")) {
                attention_ = std::make_shared<CuteAttentionKernel>(
                    registry_->get_raw_kernel("cute_attention")
                );
                kernel_available_ = true;
            }
        } catch (...) {
            kernel_available_ = false;
        }
    }
    
    void TearDown(const benchmark::State&) override {
        CUDA_CHECK(cudaFree(d_Q_));
        CUDA_CHECK(cudaFree(d_K_));
        CUDA_CHECK(cudaFree(d_V_));
        CUDA_CHECK(cudaFree(d_O_));
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }
    
protected:
    int batch_, heads_, seq_len_, head_dim_;
    __half *d_Q_, *d_K_, *d_V_, *d_O_;
    cudaStream_t stream_;
    std::unique_ptr<KernelRegistry> registry_;
    std::shared_ptr<CuteAttentionKernel> attention_;
    bool kernel_available_ = false;
};

BENCHMARK_DEFINE_F(CuteAttentionBenchmark, FlashAttention)(benchmark::State& state) {
    if (!kernel_available_) {
        state.SkipWithError("CuteAttention kernel not available");
        return;
    }
    
    attention_->set_qkv(d_Q_, d_K_, d_V_, d_O_, batch_, heads_, seq_len_, head_dim_)
              .set_causal(false);
    
    // Warmup
    attention_->run(stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    
    for (auto _ : state) {
        attention_->run(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    
    // FLOPs for attention: 4 * B * H * S * S * D (QK^T and attn@V)
    double flops = 4.0 * batch_ * heads_ * seq_len_ * seq_len_ * head_dim_;
    state.counters["TFLOPS"] = benchmark::Counter(
        flops, benchmark::Counter::kIsIterationInvariantRate,
        benchmark::Counter::kIs1000
    );
}

BENCHMARK_REGISTER_F(CuteAttentionBenchmark, FlashAttention)
    ->Args({1, 8, 128, 64})
    ->Args({1, 8, 256, 64})
    ->Args({1, 8, 512, 64})
    ->Args({1, 8, 1024, 64})
    ->Args({1, 32, 512, 128})   // GPT-style
    ->Args({2, 8, 512, 64})     // Batch > 1
    ->Unit(benchmark::kMicrosecond);

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    auto info = kernel_runtime::get_device_info(0);
    std::cout << "========================================" << std::endl;
    std::cout << "CuteDSL Kernel Benchmarks" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Device: " << info.name << std::endl;
    std::cout << "Compute: sm_" << (info.compute_capability_major * 10 + info.compute_capability_minor) << std::endl;
    std::cout << "========================================" << std::endl;
    
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    
    return 0;
}

