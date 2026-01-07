#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <filesystem>
#include <mutex>

#include "kernel_loader.hpp"
#include "triton_kernel.hpp"
#include "cute_kernel.hpp"
#include "deepgemm_kernel.hpp"

namespace kernel_runtime {

/**
 * @brief Kernel 类型枚举
 */
enum class KernelType {
    TRITON,
    CUTE_DSL,
    DEEPGEMM,
    CUSTOM
};

/**
 * @brief Kernel 注册信息
 */
struct KernelInfo {
    std::string name;
    KernelType type;
    std::string path;        // cubin/manifest 路径
    std::string description;
    std::vector<std::string> tags;  // 用于搜索和分类
};

/**
 * @brief Kernel 注册表
 * 
 * 管理所有预编译的 kernels，提供统一的加载和访问接口。
 * 
 * 使用示例:
 * @code
 * KernelRegistry registry("compiled_kernels/");
 * auto matmul = registry.get<TritonKernel>("matmul");
 * matmul->set_matrices(A, B, C, M, N, K);
 * matmul->launch(stream);
 * @endcode
 */
class KernelRegistry {
public:
    /**
     * @brief 构造函数
     * @param kernel_dir 预编译 kernel 目录
     */
    explicit KernelRegistry(const std::string& kernel_dir);
    
    /**
     * @brief 扫描并注册目录中的所有 kernels
     */
    void scan_and_register();
    
    /**
     * @brief 手动注册 kernel
     */
    void register_kernel(const KernelInfo& info);
    
    /**
     * @brief 获取 Triton kernel
     */
    std::shared_ptr<TritonKernel> get_triton_kernel(const std::string& name);
    
    /**
     * @brief 获取 CuteDSL kernel
     */
    std::shared_ptr<CuteKernel> get_cute_kernel(const std::string& name);
    
    /**
     * @brief 获取 DeepGEMM kernel
     */
    std::shared_ptr<DeepGEMMKernel> get_deepgemm_kernel(const std::string& name);
    
    /**
     * @brief 获取原始 LoadedKernel
     */
    std::shared_ptr<LoadedKernel> get_raw_kernel(const std::string& name);
    
    /**
     * @brief 检查 kernel 是否存在
     */
    bool has_kernel(const std::string& name) const;
    
    /**
     * @brief 获取所有已注册的 kernel 信息
     */
    std::vector<KernelInfo> list_kernels() const;
    
    /**
     * @brief 按类型筛选 kernels
     */
    std::vector<KernelInfo> list_kernels_by_type(KernelType type) const;
    
    /**
     * @brief 按标签搜索 kernels
     */
    std::vector<KernelInfo> search_kernels(const std::string& tag) const;
    
    /**
     * @brief 预加载所有 kernels
     */
    void preload_all();
    
    /**
     * @brief 释放未使用的 kernels
     */
    void release_unused();
    
    /**
     * @brief 获取 kernel 目录路径
     */
    const std::string& kernel_dir() const { return kernel_dir_; }
    
private:
    std::string kernel_dir_;
    
    // 注册的 kernel 信息
    std::unordered_map<std::string, KernelInfo> registered_kernels_;
    
    // 已加载的 kernel 缓存
    mutable std::mutex cache_mutex_;
    std::unordered_map<std::string, std::shared_ptr<LoadedKernel>> kernel_cache_;
    
    // 类型化 wrapper 缓存
    std::unordered_map<std::string, std::shared_ptr<TritonKernel>> triton_cache_;
    std::unordered_map<std::string, std::shared_ptr<CuteKernel>> cute_cache_;
    std::unordered_map<std::string, std::shared_ptr<DeepGEMMKernel>> deepgemm_cache_;
    
    // 内部方法
    void scan_triton_kernels(const std::filesystem::path& dir);
    void scan_cute_kernels(const std::filesystem::path& dir);
    void scan_deepgemm_kernels(const std::filesystem::path& dir);
    
    std::shared_ptr<LoadedKernel> load_kernel_internal(const std::string& name);
};

/**
 * @brief 全局 kernel 注册表访问
 */
KernelRegistry& global_registry();

/**
 * @brief 初始化全局注册表
 */
void init_global_registry(const std::string& kernel_dir);

} // namespace kernel_runtime

