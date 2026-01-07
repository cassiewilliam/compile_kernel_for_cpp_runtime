#include "kernel_runtime/kernel_registry.hpp"

#include <algorithm>
#include <iostream>

namespace kernel_runtime {

// ============================================================================
// KernelRegistry 实现
// ============================================================================

KernelRegistry::KernelRegistry(const std::string& kernel_dir)
    : kernel_dir_(kernel_dir)
{
    // 确保目录以 / 结尾
    if (!kernel_dir_.empty() && kernel_dir_.back() != '/') {
        kernel_dir_ += '/';
    }
}

void KernelRegistry::scan_and_register() {
    namespace fs = std::filesystem;
    
    if (!fs::exists(kernel_dir_)) {
        std::cerr << "Warning: Kernel directory does not exist: " << kernel_dir_ << std::endl;
        return;
    }
    
    // 扫描 Triton kernels
    auto triton_dir = fs::path(kernel_dir_) / "triton";
    if (fs::exists(triton_dir)) {
        scan_triton_kernels(triton_dir);
    }
    
    // 扫描 CuteDSL kernels
    auto cute_dir = fs::path(kernel_dir_) / "cute_dsl";
    if (fs::exists(cute_dir)) {
        scan_cute_kernels(cute_dir);
    }
    
    // 扫描 DeepGEMM kernels
    auto deepgemm_dir = fs::path(kernel_dir_) / "deepgemm";
    if (fs::exists(deepgemm_dir)) {
        scan_deepgemm_kernels(deepgemm_dir);
    }
}

void KernelRegistry::scan_triton_kernels(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.path().filename() == "manifest.json") {
            try {
                auto meta = KernelLoader::parse_manifest(entry.path().string());
                
                KernelInfo info;
                info.name = meta.name;
                info.type = KernelType::TRITON;
                info.path = entry.path().parent_path().string();
                info.description = "Triton kernel: " + meta.name;
                info.tags = {"triton"};
                
                register_kernel(info);
            } catch (const std::exception& e) {
                std::cerr << "Warning: Failed to parse manifest: " 
                          << entry.path() << " - " << e.what() << std::endl;
            }
        }
    }
}

void KernelRegistry::scan_cute_kernels(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.path().filename() == "manifest.json") {
            try {
                auto meta = KernelLoader::parse_manifest(entry.path().string());
                
                KernelInfo info;
                info.name = meta.name;
                info.type = KernelType::CUTE_DSL;
                info.path = entry.path().parent_path().string();
                info.description = "CuteDSL kernel: " + meta.name;
                info.tags = {"cute", "cutlass"};
                
                register_kernel(info);
            } catch (const std::exception& e) {
                std::cerr << "Warning: Failed to parse manifest: " 
                          << entry.path() << " - " << e.what() << std::endl;
            }
        }
    }
}

void KernelRegistry::scan_deepgemm_kernels(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.path().extension() == ".cubin" || entry.path().extension() == ".so") {
            KernelInfo info;
            info.name = entry.path().stem().string();
            info.type = KernelType::DEEPGEMM;
            info.path = entry.path().string();
            info.description = "DeepGEMM kernel: " + info.name;
            info.tags = {"deepgemm", "gemm", "fp8"};
            
            register_kernel(info);
        }
    }
}

void KernelRegistry::register_kernel(const KernelInfo& info) {
    registered_kernels_[info.name] = info;
}

std::shared_ptr<TritonKernel> KernelRegistry::get_triton_kernel(const std::string& name) {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    
    // 检查缓存
    auto it = triton_cache_.find(name);
    if (it != triton_cache_.end()) {
        return it->second;
    }
    
    // 加载 kernel
    auto raw_kernel = load_kernel_internal(name);
    if (!raw_kernel) {
        throw std::runtime_error("Kernel not found: " + name);
    }
    
    auto wrapper = std::make_shared<TritonKernel>(raw_kernel);
    triton_cache_[name] = wrapper;
    
    return wrapper;
}

std::shared_ptr<CuteKernel> KernelRegistry::get_cute_kernel(const std::string& name) {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    
    auto it = cute_cache_.find(name);
    if (it != cute_cache_.end()) {
        return it->second;
    }
    
    auto raw_kernel = load_kernel_internal(name);
    if (!raw_kernel) {
        throw std::runtime_error("Kernel not found: " + name);
    }
    
    auto wrapper = std::make_shared<CuteKernel>(raw_kernel);
    cute_cache_[name] = wrapper;
    
    return wrapper;
}

std::shared_ptr<DeepGEMMKernel> KernelRegistry::get_deepgemm_kernel(const std::string& name) {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    
    auto it = deepgemm_cache_.find(name);
    if (it != deepgemm_cache_.end()) {
        return it->second;
    }
    
    auto raw_kernel = load_kernel_internal(name);
    if (!raw_kernel) {
        throw std::runtime_error("Kernel not found: " + name);
    }
    
    auto wrapper = std::make_shared<DeepGEMMKernel>(raw_kernel);
    deepgemm_cache_[name] = wrapper;
    
    return wrapper;
}

std::shared_ptr<LoadedKernel> KernelRegistry::get_raw_kernel(const std::string& name) {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    return load_kernel_internal(name);
}

std::shared_ptr<LoadedKernel> KernelRegistry::load_kernel_internal(const std::string& name) {
    // 检查缓存
    auto it = kernel_cache_.find(name);
    if (it != kernel_cache_.end()) {
        return it->second;
    }
    
    // 查找注册信息
    auto reg_it = registered_kernels_.find(name);
    if (reg_it == registered_kernels_.end()) {
        return nullptr;
    }
    
    const auto& info = reg_it->second;
    
    // 根据类型加载
    std::unique_ptr<LoadedKernel> kernel;
    
    std::string manifest_path = info.path + "/manifest.json";
    kernel = KernelLoader::load_from_manifest(manifest_path);
    
    // 转换为 shared_ptr 并缓存
    auto shared = std::shared_ptr<LoadedKernel>(std::move(kernel));
    kernel_cache_[name] = shared;
    
    return shared;
}

bool KernelRegistry::has_kernel(const std::string& name) const {
    return registered_kernels_.find(name) != registered_kernels_.end();
}

std::vector<KernelInfo> KernelRegistry::list_kernels() const {
    std::vector<KernelInfo> result;
    result.reserve(registered_kernels_.size());
    
    for (const auto& [_, info] : registered_kernels_) {
        result.push_back(info);
    }
    
    return result;
}

std::vector<KernelInfo> KernelRegistry::list_kernels_by_type(KernelType type) const {
    std::vector<KernelInfo> result;
    
    for (const auto& [_, info] : registered_kernels_) {
        if (info.type == type) {
            result.push_back(info);
        }
    }
    
    return result;
}

std::vector<KernelInfo> KernelRegistry::search_kernels(const std::string& tag) const {
    std::vector<KernelInfo> result;
    
    for (const auto& [_, info] : registered_kernels_) {
        if (std::find(info.tags.begin(), info.tags.end(), tag) != info.tags.end()) {
            result.push_back(info);
        }
    }
    
    return result;
}

void KernelRegistry::preload_all() {
    for (const auto& [name, _] : registered_kernels_) {
        try {
            load_kernel_internal(name);
        } catch (const std::exception& e) {
            std::cerr << "Warning: Failed to preload kernel " << name 
                      << ": " << e.what() << std::endl;
        }
    }
}

void KernelRegistry::release_unused() {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    
    // 释放只被缓存持有的 kernels
    for (auto it = kernel_cache_.begin(); it != kernel_cache_.end(); ) {
        if (it->second.use_count() == 1) {
            it = kernel_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

// ============================================================================
// 全局注册表
// ============================================================================

static std::unique_ptr<KernelRegistry> g_registry;

KernelRegistry& global_registry() {
    if (!g_registry) {
        throw std::runtime_error("Global registry not initialized. Call init_global_registry() first.");
    }
    return *g_registry;
}

void init_global_registry(const std::string& kernel_dir) {
    g_registry = std::make_unique<KernelRegistry>(kernel_dir);
    g_registry->scan_and_register();
}

} // namespace kernel_runtime

