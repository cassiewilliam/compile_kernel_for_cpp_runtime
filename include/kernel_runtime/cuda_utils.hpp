#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <sstream>

namespace kernel_runtime {

/**
 * @brief CUDA Driver API 错误检查宏
 */
#define CU_CHECK(call)                                                    \
    do {                                                                  \
        CUresult result = (call);                                         \
        if (result != CUDA_SUCCESS) {                                     \
            const char* errStr;                                           \
            cuGetErrorString(result, &errStr);                            \
            std::ostringstream oss;                                       \
            oss << "CUDA Driver Error: " << errStr                        \
                << " at " << __FILE__ << ":" << __LINE__;                 \
            throw std::runtime_error(oss.str());                          \
        }                                                                 \
    } while (0)

/**
 * @brief CUDA Runtime API 错误检查宏
 */
#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t result = (call);                                      \
        if (result != cudaSuccess) {                                      \
            std::ostringstream oss;                                       \
            oss << "CUDA Runtime Error: " << cudaGetErrorString(result)   \
                << " at " << __FILE__ << ":" << __LINE__;                 \
            throw std::runtime_error(oss.str());                          \
        }                                                                 \
    } while (0)

/**
 * @brief CUDA 设备信息
 */
struct DeviceInfo {
    int device_id;
    std::string name;
    int compute_capability_major;
    int compute_capability_minor;
    size_t total_memory;
    int multiprocessor_count;
    int max_threads_per_block;
    int max_threads_per_multiprocessor;
    int warp_size;
    int max_shared_memory_per_block;
    int max_registers_per_block;
};

/**
 * @brief 获取当前设备信息
 */
inline DeviceInfo get_device_info(int device_id = 0) {
    DeviceInfo info;
    info.device_id = device_id;
    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    
    info.name = prop.name;
    info.compute_capability_major = prop.major;
    info.compute_capability_minor = prop.minor;
    info.total_memory = prop.totalGlobalMem;
    info.multiprocessor_count = prop.multiProcessorCount;
    info.max_threads_per_block = prop.maxThreadsPerBlock;
    info.max_threads_per_multiprocessor = prop.maxThreadsPerMultiProcessor;
    info.warp_size = prop.warpSize;
    info.max_shared_memory_per_block = static_cast<int>(prop.sharedMemPerBlock);
    info.max_registers_per_block = prop.regsPerBlock;
    
    return info;
}

/**
 * @brief 计算 compute capability 字符串 (如 "sm_89")
 */
inline std::string get_sm_version(int device_id = 0) {
    auto info = get_device_info(device_id);
    return "sm_" + std::to_string(info.compute_capability_major * 10 + 
                                   info.compute_capability_minor);
}

/**
 * @brief CUDA Context 管理器
 */
class CUDAContext {
public:
    static CUDAContext& instance() {
        static CUDAContext ctx;
        return ctx;
    }
    
    CUcontext get_context() const { return context_; }
    CUdevice get_device() const { return device_; }
    int get_device_id() const { return device_id_; }
    
    void set_device(int device_id) {
        if (device_id != device_id_) {
            device_id_ = device_id;
            CU_CHECK(cuDeviceGet(&device_, device_id_));
            CU_CHECK(cuCtxCreate(&context_, 0, device_));
        }
    }
    
private:
    CUDAContext() {
        CU_CHECK(cuInit(0));
        device_id_ = 0;
        CU_CHECK(cuDeviceGet(&device_, device_id_));
        CU_CHECK(cuCtxCreate(&context_, 0, device_));
    }
    
    ~CUDAContext() {
        if (context_) {
            cuCtxDestroy(context_);
        }
    }
    
    CUcontext context_ = nullptr;
    CUdevice device_ = 0;
    int device_id_ = 0;
};

/**
 * @brief 计算 grid 和 block 维度的辅助函数
 */
struct LaunchConfig {
    dim3 grid;
    dim3 block;
    size_t shared_memory;
    cudaStream_t stream;
    
    LaunchConfig(dim3 g, dim3 b, size_t smem = 0, cudaStream_t s = nullptr)
        : grid(g), block(b), shared_memory(smem), stream(s) {}
};

/**
 * @brief 根据问题规模自动计算 launch 配置
 */
inline LaunchConfig compute_launch_config(
    size_t total_elements,
    int block_size = 256,
    size_t shared_memory = 0,
    cudaStream_t stream = nullptr
) {
    int num_blocks = static_cast<int>((total_elements + block_size - 1) / block_size);
    return LaunchConfig(dim3(num_blocks), dim3(block_size), shared_memory, stream);
}

/**
 * @brief 同步等待 CUDA 操作完成
 */
inline void synchronize(cudaStream_t stream = nullptr) {
    if (stream) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

} // namespace kernel_runtime

