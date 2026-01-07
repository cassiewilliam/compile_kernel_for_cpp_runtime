# 架构设计文档

## 概述

本项目提供了一个将 Python Triton/CuteDSL 编写的 CUDA Kernel 编译后在 C++ 层调用的完整解决方案。

## 架构设计

### 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              编译阶段 (Offline)                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐    │
│  │  Triton Kernels  │     │  CuteDSL Kernels │     │  DeepGEMM        │    │
│  │  (Python)        │     │  (Python)        │     │  (预编译库)       │    │
│  └────────┬─────────┘     └────────┬─────────┘     └────────┬─────────┘    │
│           │                        │                        │              │
│           ▼                        ▼                        ▼              │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                         Kernel Compiler                               │  │
│  │  - triton_compiler.py: Triton AOT 编译器                              │  │
│  │  - cute_compiler.py: CuteDSL/CUTLASS 编译器                           │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                        │
│                                    ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                    Compiled Artifacts                                 │  │
│  │  - *.cubin: GPU 二进制代码                                            │  │
│  │  - *.ptx: PTX 汇编 (调试用)                                           │  │
│  │  - manifest.json: Kernel 元数据                                       │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              运行阶段 (Online)                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                         C++ Application                              │  │
│  │                                                                      │  │
│  │   auto matmul = registry.get_triton_kernel("matmul");               │  │
│  │   matmul->set_matrices(A, B, C, M, N, K);                           │  │
│  │   matmul->run(stream);                                               │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
│                                    │                                        │
│                                    ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                    KernelRegistry (统一 API)                          │  │
│  │  ┌────────────────┐ ┌────────────────┐ ┌────────────────┐           │  │
│  │  │ TritonLoader   │ │ CuteDSLLoader  │ │ DeepGEMMLoader │           │  │
│  │  └───────┬────────┘ └───────┬────────┘ └───────┬────────┘           │  │
│  │          │                  │                  │                     │  │
│  └──────────┼──────────────────┼──────────────────┼─────────────────────┘  │
│             │                  │                  │                        │
│             ▼                  ▼                  ▼                        │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                    CUDA Driver API                                    │  │
│  │  - cuModuleLoad: 加载 cubin 模块                                      │  │
│  │  - cuModuleGetFunction: 获取 kernel 函数                              │  │
│  │  - cuLaunchKernel: 启动 kernel                                        │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 核心组件

#### 1. KernelLoader

负责加载编译好的 kernel 二进制文件 (cubin/PTX)。

```cpp
class KernelLoader {
    // 从 cubin 文件加载
    static std::unique_ptr<LoadedKernel> load_cubin(
        const std::string& cubin_path,
        const std::string& kernel_name,
        const KernelMetadata& metadata
    );
    
    // 从 PTX 文件加载 (JIT 编译)
    static std::unique_ptr<LoadedKernel> load_ptx(...);
    
    // 从 manifest.json 加载
    static std::unique_ptr<LoadedKernel> load_from_manifest(
        const std::string& manifest_path
    );
};
```

#### 2. LoadedKernel

表示已加载的 kernel，提供参数设置和启动接口。

```cpp
class LoadedKernel {
    // 设置参数
    void set_arg(const std::string& name, KernelArg value);
    
    // 启动 kernel
    void launch(dim3 grid, cudaStream_t stream = nullptr);
    
    // 自动计算 grid 大小并启动
    void launch_auto(size_t problem_size, cudaStream_t stream = nullptr);
};
```

#### 3. KernelRegistry

管理所有已编译的 kernels，提供统一的访问接口。

```cpp
class KernelRegistry {
    // 扫描并注册目录中的所有 kernels
    void scan_and_register();
    
    // 获取特定类型的 kernel
    std::shared_ptr<TritonKernel> get_triton_kernel(const std::string& name);
    std::shared_ptr<CuteKernel> get_cute_kernel(const std::string& name);
    std::shared_ptr<DeepGEMMKernel> get_deepgemm_kernel(const std::string& name);
};
```

#### 4. 类型化 Kernel Wrappers

为不同类型的 kernels 提供专用的高级 API。

```cpp
// Triton MatMul 专用接口
class TritonMatMulKernel : public TritonKernel {
    TritonMatMulKernel& set_matrices(
        void* A, void* B, void* C,
        int M, int N, int K
    );
    void run(cudaStream_t stream = nullptr);
};
```

### 数据流

1. **编译阶段**:
   - Python 脚本调用 Triton/CUTLASS 编译器
   - 生成 cubin 二进制和 manifest.json 元数据
   - 元数据包含参数类型、默认 block 大小、shared memory 需求等

2. **加载阶段**:
   - C++ 程序初始化 KernelRegistry
   - 扫描 compiled_kernels 目录
   - 按需加载 cubin 到 GPU

3. **执行阶段**:
   - 设置 kernel 参数
   - 计算 grid 和 block 大小
   - 通过 CUDA Driver API 启动 kernel

### Manifest 文件格式

```json
{
    "name": "matmul",
    "cubin_path": "matmul.cubin",
    "ptx_path": "matmul.ptx",
    "block_x": 256,
    "block_y": 1,
    "block_z": 1,
    "shared_memory": 49152,
    "BLOCK_M": 128,
    "BLOCK_N": 128,
    "BLOCK_K": 32,
    "params": [
        {"name": "a_ptr", "type": "ptr", "offset": 0, "size": 8},
        {"name": "b_ptr", "type": "ptr", "offset": 8, "size": 8},
        {"name": "c_ptr", "type": "ptr", "offset": 16, "size": 8},
        {"name": "M", "type": "i32", "offset": 24, "size": 4},
        {"name": "N", "type": "i32", "offset": 28, "size": 4},
        {"name": "K", "type": "i32", "offset": 32, "size": 4}
    ],
    "num_warps": 4,
    "num_stages": 3,
    "compute_capability": 80
}
```

## 设计决策

### 为什么使用 CUDA Driver API?

- 提供更底层的控制
- 支持动态加载 kernel 模块
- 与 Triton 编译输出的 cubin 格式兼容
- 避免 CUDA Runtime 的静态链接需求

### 为什么分离编译和运行?

- 编译需要 Python 环境 (Triton/CUTLASS)
- C++ 运行时只需要 CUDA
- 支持预编译分发
- 减少运行时开销

### 参数传递机制

使用 `std::variant` 存储参数值，支持多种类型:
- `void*`: 指针 (GPU 内存地址)
- `int/unsigned int`: 32 位整数
- `long long/unsigned long long`: 64 位整数
- `float/double`: 浮点数

参数通过 offset 定位在缓冲区中，然后传递给 `cuLaunchKernel`。

## 扩展指南

### 添加新的 Triton Kernel

1. 在 `python/kernels/triton/` 创建 kernel 文件
2. 实现 `@triton.jit` 装饰的 kernel 函数
3. 在 `triton_compiler.py` 添加编译配置
4. 可选: 在 C++ 层添加专用 wrapper 类

### 添加 CuteDSL Kernel

1. 在 `python/kernels/cute_dsl/` 创建 kernel 定义
2. 使用 CUTLASS Python API 定义操作
3. 在 `cute_compiler.py` 添加编译配置

### 添加 DeepGEMM 支持

DeepGEMM 通常是预编译的动态库:
1. 将 cubin/so 文件放入 `compiled_kernels/deepgemm/`
2. 创建对应的 manifest.json
3. 使用 `DeepGEMMKernel` wrapper 调用

## 性能优化

### Kernel 预热

首次调用可能有额外开销 (JIT 编译、内存分配等)，建议预热:

```cpp
// Warmup
for (int i = 0; i < 10; ++i) {
    kernel->run(stream);
}
cudaStreamSynchronize(stream);

// Benchmark
for (int i = 0; i < iterations; ++i) {
    kernel->run(stream);
}
```

### 多 Stream 并发

支持多 CUDA Stream 并发执行:

```cpp
for (int i = 0; i < num_streams; ++i) {
    kernels[i]->run(streams[i]);
}

for (int i = 0; i < num_streams; ++i) {
    cudaStreamSynchronize(streams[i]);
}
```

### 参数缓存

相同配置的 kernel 会被缓存复用，避免重复加载。

## 限制和注意事项

1. **架构依赖**: cubin 是架构特定的，需要为目标 GPU 重新编译
2. **参数对齐**: 参数 offset 需要正确对齐
3. **Shared Memory**: 大于默认限制的 shared memory 需要显式设置
4. **Grid 计算**: 非标准问题可能需要手动计算 grid 大小

