#pragma once

#include <cuda.h>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <variant>
#include <fstream>
#include <sstream>

#include "cuda_utils.hpp"

namespace kernel_runtime {

/**
 * @brief Kernel 参数类型
 */
using KernelArg = std::variant<
    void*,          // 指针
    int,            // int32
    unsigned int,   // uint32
    long long,      // int64
    unsigned long long,  // uint64
    float,          // float32
    double          // float64
>;

/**
 * @brief Kernel 元数据，从 manifest.json 解析
 */
struct KernelMetadata {
    std::string name;
    std::string cubin_path;
    std::string ptx_path;
    
    // 参数信息
    struct ParamInfo {
        std::string name;
        std::string type;  // "ptr", "i32", "i64", "f32", "f64"
        size_t offset;
        size_t size;
    };
    std::vector<ParamInfo> params;
    
    // 默认 launch 配置
    int default_block_x = 256;
    int default_block_y = 1;
    int default_block_z = 1;
    size_t shared_memory = 0;
    
    // 特化键 (用于选择正确的 kernel 变体)
    std::string specialization_key;
    
    // Grid 计算函数类型
    enum class GridComputeType {
        FIXED,          // 固定 grid
        ELEMENTS_DIV,   // total_elements / block_size
        TILES_2D,       // (M / BLOCK_M) * (N / BLOCK_N)
        CUSTOM          // 自定义
    };
    GridComputeType grid_compute_type = GridComputeType::ELEMENTS_DIV;
    
    // 对于 TILES_2D
    int block_m = 128;
    int block_n = 128;
};

/**
 * @brief 加载后的 CUDA Kernel 句柄
 */
class LoadedKernel {
public:
    LoadedKernel(CUmodule module, CUfunction function, KernelMetadata metadata);
    ~LoadedKernel();
    
    // 禁用拷贝
    LoadedKernel(const LoadedKernel&) = delete;
    LoadedKernel& operator=(const LoadedKernel&) = delete;
    
    // 支持移动
    LoadedKernel(LoadedKernel&& other) noexcept;
    LoadedKernel& operator=(LoadedKernel&& other) noexcept;
    
    /**
     * @brief 设置 kernel 参数
     */
    void set_arg(const std::string& name, KernelArg value);
    void set_arg(size_t index, KernelArg value);
    
    /**
     * @brief 清除所有已设置的参数
     */
    void clear_args();
    
    /**
     * @brief 启动 kernel
     * @param grid Grid 维度
     * @param stream CUDA stream (nullptr 使用默认)
     */
    void launch(dim3 grid, cudaStream_t stream = nullptr);
    
    /**
     * @brief 使用自动计算的 grid 启动 kernel
     * @param problem_size 问题规模，用于计算 grid
     */
    void launch_auto(size_t problem_size, cudaStream_t stream = nullptr);
    void launch_auto_2d(size_t M, size_t N, cudaStream_t stream = nullptr);
    
    /**
     * @brief 获取元数据
     */
    const KernelMetadata& metadata() const { return metadata_; }
    
    /**
     * @brief 获取 kernel 名称
     */
    const std::string& name() const { return metadata_.name; }
    
private:
    CUmodule module_;
    CUfunction function_;
    KernelMetadata metadata_;
    
    // 参数缓冲区
    std::vector<char> param_buffer_;
    std::vector<void*> param_ptrs_;
    bool params_dirty_ = true;
    
    void prepare_params();
};

/**
 * @brief Kernel 加载器
 */
class KernelLoader {
public:
    /**
     * @brief 从 cubin 文件加载 kernel
     */
    static std::unique_ptr<LoadedKernel> load_cubin(
        const std::string& cubin_path,
        const std::string& kernel_name,
        const KernelMetadata& metadata = {}
    );
    
    /**
     * @brief 从 PTX 文件加载 kernel
     */
    static std::unique_ptr<LoadedKernel> load_ptx(
        const std::string& ptx_path,
        const std::string& kernel_name,
        const KernelMetadata& metadata = {}
    );
    
    /**
     * @brief 从 manifest.json 加载 kernel
     */
    static std::unique_ptr<LoadedKernel> load_from_manifest(
        const std::string& manifest_path
    );
    
    /**
     * @brief 解析 manifest.json
     */
    static KernelMetadata parse_manifest(const std::string& manifest_path);
    
private:
    static std::string read_file(const std::string& path);
};

} // namespace kernel_runtime

