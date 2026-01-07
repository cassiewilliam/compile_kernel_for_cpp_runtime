#include "kernel_runtime/kernel_loader.hpp"
#include "kernel_runtime/cuda_utils.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstring>
#include <regex>

namespace kernel_runtime {

// ============================================================================
// LoadedKernel 实现
// ============================================================================

LoadedKernel::LoadedKernel(CUmodule module, CUfunction function, KernelMetadata metadata)
    : module_(module)
    , function_(function)
    , metadata_(std::move(metadata))
{
    // 初始化参数缓冲区
    size_t total_size = 0;
    for (const auto& param : metadata_.params) {
        total_size += param.size;
    }
    param_buffer_.resize(total_size);
    param_ptrs_.resize(metadata_.params.size());
    
    // 设置参数指针
    size_t offset = 0;
    for (size_t i = 0; i < metadata_.params.size(); ++i) {
        param_ptrs_[i] = param_buffer_.data() + offset;
        offset += metadata_.params[i].size;
    }
}

LoadedKernel::~LoadedKernel() {
    if (module_) {
        cuModuleUnload(module_);
    }
}

LoadedKernel::LoadedKernel(LoadedKernel&& other) noexcept
    : module_(other.module_)
    , function_(other.function_)
    , metadata_(std::move(other.metadata_))
    , param_buffer_(std::move(other.param_buffer_))
    , param_ptrs_(std::move(other.param_ptrs_))
    , params_dirty_(other.params_dirty_)
{
    other.module_ = nullptr;
    other.function_ = nullptr;
}

LoadedKernel& LoadedKernel::operator=(LoadedKernel&& other) noexcept {
    if (this != &other) {
        if (module_) {
            cuModuleUnload(module_);
        }
        module_ = other.module_;
        function_ = other.function_;
        metadata_ = std::move(other.metadata_);
        param_buffer_ = std::move(other.param_buffer_);
        param_ptrs_ = std::move(other.param_ptrs_);
        params_dirty_ = other.params_dirty_;
        
        other.module_ = nullptr;
        other.function_ = nullptr;
    }
    return *this;
}

void LoadedKernel::set_arg(const std::string& name, KernelArg value) {
    // 查找参数索引
    for (size_t i = 0; i < metadata_.params.size(); ++i) {
        if (metadata_.params[i].name == name) {
            set_arg(i, value);
            return;
        }
    }
    throw std::runtime_error("Unknown parameter: " + name);
}

void LoadedKernel::set_arg(size_t index, KernelArg value) {
    if (index >= metadata_.params.size()) {
        throw std::out_of_range("Parameter index out of range");
    }
    
    const auto& param = metadata_.params[index];
    void* dst = param_buffer_.data() + param.offset;
    
    std::visit([dst, &param](auto&& arg) {
        using T = std::decay_t<decltype(arg)>;
        if (sizeof(T) != param.size) {
            throw std::runtime_error("Parameter size mismatch for " + param.name);
        }
        std::memcpy(dst, &arg, sizeof(T));
    }, value);
    
    params_dirty_ = true;
}

void LoadedKernel::clear_args() {
    std::memset(param_buffer_.data(), 0, param_buffer_.size());
    params_dirty_ = true;
}

void LoadedKernel::prepare_params() {
    if (params_dirty_) {
        // 更新参数指针
        size_t offset = 0;
        for (size_t i = 0; i < metadata_.params.size(); ++i) {
            param_ptrs_[i] = param_buffer_.data() + offset;
            offset += metadata_.params[i].size;
        }
        params_dirty_ = false;
    }
}

void LoadedKernel::launch(dim3 grid, cudaStream_t stream) {
    prepare_params();
    
    CUstream cu_stream = reinterpret_cast<CUstream>(stream);
    
    CU_CHECK(cuLaunchKernel(
        function_,
        grid.x, grid.y, grid.z,
        metadata_.default_block_x, metadata_.default_block_y, metadata_.default_block_z,
        static_cast<unsigned int>(metadata_.shared_memory),
        cu_stream,
        param_ptrs_.data(),
        nullptr
    ));
}

void LoadedKernel::launch_auto(size_t problem_size, cudaStream_t stream) {
    int block_size = metadata_.default_block_x * metadata_.default_block_y * metadata_.default_block_z;
    int grid_x = static_cast<int>((problem_size + block_size - 1) / block_size);
    launch(dim3(grid_x, 1, 1), stream);
}

void LoadedKernel::launch_auto_2d(size_t M, size_t N, cudaStream_t stream) {
    int grid_m = static_cast<int>((M + metadata_.block_m - 1) / metadata_.block_m);
    int grid_n = static_cast<int>((N + metadata_.block_n - 1) / metadata_.block_n);
    launch(dim3(grid_m * grid_n, 1, 1), stream);
}

// ============================================================================
// KernelLoader 实现
// ============================================================================

std::string KernelLoader::read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    std::ostringstream oss;
    oss << file.rdbuf();
    return oss.str();
}

std::unique_ptr<LoadedKernel> KernelLoader::load_cubin(
    const std::string& cubin_path,
    const std::string& kernel_name,
    const KernelMetadata& metadata
) {
    // 确保 CUDA 上下文已初始化
    CUDAContext::instance();
    
    // 加载 cubin 模块
    CUmodule module;
    CU_CHECK(cuModuleLoad(&module, cubin_path.c_str()));
    
    // 获取 kernel 函数
    CUfunction function;
    CU_CHECK(cuModuleGetFunction(&function, module, kernel_name.c_str()));
    
    // 创建元数据 (如果没有提供)
    KernelMetadata meta = metadata;
    if (meta.name.empty()) {
        meta.name = kernel_name;
    }
    meta.cubin_path = cubin_path;
    
    return std::make_unique<LoadedKernel>(module, function, std::move(meta));
}

std::unique_ptr<LoadedKernel> KernelLoader::load_ptx(
    const std::string& ptx_path,
    const std::string& kernel_name,
    const KernelMetadata& metadata
) {
    // 确保 CUDA 上下文已初始化
    CUDAContext::instance();
    
    // 读取 PTX 内容
    std::string ptx_content = read_file(ptx_path);
    
    // JIT 编译 PTX
    CUmodule module;
    CUjit_option options[] = {
        CU_JIT_OPTIMIZATION_LEVEL,
        CU_JIT_LOG_VERBOSE
    };
    void* option_values[] = {
        reinterpret_cast<void*>(4),  // 最高优化级别
        reinterpret_cast<void*>(1)   // 详细日志
    };
    
    CU_CHECK(cuModuleLoadDataEx(
        &module,
        ptx_content.c_str(),
        2,
        options,
        option_values
    ));
    
    // 获取 kernel 函数
    CUfunction function;
    CU_CHECK(cuModuleGetFunction(&function, module, kernel_name.c_str()));
    
    // 创建元数据
    KernelMetadata meta = metadata;
    if (meta.name.empty()) {
        meta.name = kernel_name;
    }
    meta.ptx_path = ptx_path;
    
    return std::make_unique<LoadedKernel>(module, function, std::move(meta));
}

KernelMetadata KernelLoader::parse_manifest(const std::string& manifest_path) {
    std::string content = read_file(manifest_path);
    KernelMetadata meta;
    
    // 简单的 JSON 解析 (实际项目应使用 nlohmann/json 等库)
    auto extract_string = [&content](const std::string& key) -> std::string {
        std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"");
        std::smatch match;
        if (std::regex_search(content, match, re)) {
            return match[1].str();
        }
        return "";
    };
    
    auto extract_int = [&content](const std::string& key) -> int {
        std::regex re("\"" + key + "\"\\s*:\\s*(\\d+)");
        std::smatch match;
        if (std::regex_search(content, match, re)) {
            return std::stoi(match[1].str());
        }
        return 0;
    };
    
    meta.name = extract_string("name");
    meta.cubin_path = extract_string("cubin_path");
    meta.ptx_path = extract_string("ptx_path");
    meta.default_block_x = extract_int("block_x");
    meta.default_block_y = extract_int("block_y");
    meta.default_block_z = extract_int("block_z");
    meta.shared_memory = static_cast<size_t>(extract_int("shared_memory"));
    meta.block_m = extract_int("BLOCK_M");
    meta.block_n = extract_int("BLOCK_N");
    
    if (meta.default_block_x == 0) meta.default_block_x = 256;
    if (meta.default_block_y == 0) meta.default_block_y = 1;
    if (meta.default_block_z == 0) meta.default_block_z = 1;
    if (meta.block_m == 0) meta.block_m = 128;
    if (meta.block_n == 0) meta.block_n = 128;
    
    // 解析参数列表
    std::regex param_re("\\{\\s*\"name\"\\s*:\\s*\"([^\"]+)\"\\s*,\\s*\"type\"\\s*:\\s*\"([^\"]+)\"\\s*,\\s*\"offset\"\\s*:\\s*(\\d+)\\s*,\\s*\"size\"\\s*:\\s*(\\d+)\\s*\\}");
    auto params_begin = std::sregex_iterator(content.begin(), content.end(), param_re);
    auto params_end = std::sregex_iterator();
    
    for (auto it = params_begin; it != params_end; ++it) {
        KernelMetadata::ParamInfo param;
        param.name = (*it)[1].str();
        param.type = (*it)[2].str();
        param.offset = static_cast<size_t>(std::stoi((*it)[3].str()));
        param.size = static_cast<size_t>(std::stoi((*it)[4].str()));
        meta.params.push_back(param);
    }
    
    return meta;
}

std::unique_ptr<LoadedKernel> KernelLoader::load_from_manifest(
    const std::string& manifest_path
) {
    KernelMetadata meta = parse_manifest(manifest_path);
    
    // 确定 manifest 文件所在目录
    std::string dir;
    size_t last_slash = manifest_path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        dir = manifest_path.substr(0, last_slash + 1);
    }
    
    // 优先使用 cubin
    if (!meta.cubin_path.empty()) {
        std::string full_path = dir + meta.cubin_path;
        return load_cubin(full_path, meta.name, meta);
    }
    
    // 否则使用 PTX
    if (!meta.ptx_path.empty()) {
        std::string full_path = dir + meta.ptx_path;
        return load_ptx(full_path, meta.name, meta);
    }
    
    throw std::runtime_error("Manifest does not contain cubin or PTX path");
}

} // namespace kernel_runtime

