# Compile Kernel for C++ Runtime

将 Python Triton / CuteDSL 编写的 CUDA Kernel 编译后在 C++ 层调用的高性能计算框架。

## 架构设计

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              编译阶段 (Offline)                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   Triton     │    │   CuteDSL    │    │  DeepGEMM    │                   │
│  │  Kernel.py   │    │  Kernel.py   │    │  (预编译库)   │                   │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘                   │
│         │                   │                   │                           │
│         ▼                   ▼                   ▼                           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │ triton.compile│    │cute.compile  │    │ cubin/so     │                   │
│  └──────┬───────┘    └──────┬───────┘    └──────────────┘                   │
│         │                   │                                               │
│         ▼                   ▼                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    Kernel Artifacts (.cubin/.ptx/.json)             │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              运行阶段 (Online)                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                         C++ Application                             │    │
│  └───────────────────────────────┬─────────────────────────────────────┘    │
│                                  │                                          │
│                                  ▼                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    KernelRegistry (Unified API)                     │    │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                  │    │
│  │  │TritonLoader │  │CuteDSLLoader│  │DeepGEMMLoader│                 │    │
│  │  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘                  │    │
│  └─────────┼────────────────┼────────────────┼─────────────────────────┘    │
│            │                │                │                              │
│            ▼                ▼                ▼                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │              CUDA Driver API (cuModuleLoad, cuLaunchKernel)         │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 目录结构

```
compile_kernel_for_cpp_runtime/
├── CMakeLists.txt                    # 主构建文件
├── cmake/                            # CMake 模块
│   ├── FindCUDA.cmake
│   └── FindTriton.cmake
├── python/                           # Python 编译工具
│   ├── kernels/                      # Kernel 定义
│   │   ├── triton/                   # Triton kernels
│   │   │   ├── matmul.py
│   │   │   ├── softmax.py
│   │   │   └── flash_attention.py
│   │   └── cute_dsl/                 # CuteDSL kernels
│   │       └── gemm.py
│   ├── compiler/                     # 编译器
│   │   ├── triton_compiler.py
│   │   ├── cute_compiler.py
│   │   └── kernel_manifest.py
│   └── compile_all.py                # 统一编译入口
├── include/                          # C++ 头文件
│   ├── kernel_runtime/
│   │   ├── kernel_loader.hpp
│   │   ├── kernel_registry.hpp
│   │   ├── triton_kernel.hpp
│   │   ├── cute_kernel.hpp
│   │   ├── deepgemm_kernel.hpp
│   │   └── cuda_utils.hpp
│   └── kernel_runtime.hpp            # 统一头文件
├── src/                              # C++ 源文件
│   ├── kernel_loader.cpp
│   ├── kernel_registry.cpp
│   ├── triton_kernel.cpp
│   ├── cute_kernel.cpp
│   └── deepgemm_kernel.cpp
├── compiled_kernels/                 # 编译产物目录
│   ├── triton/
│   ├── cute_dsl/
│   └── deepgemm/
├── tests/                            # 测试
│   ├── cpp/                          # C++ 测试
│   │   ├── test_triton_loader.cpp
│   │   ├── test_matmul.cpp
│   │   ├── test_softmax.cpp
│   │   └── benchmark_all.cpp
│   └── python/                       # Python 测试
│       ├── test_compile.py
│       └── verify_output.py
├── benchmarks/                       # 性能测试
│   ├── benchmark_triton.cpp
│   ├── benchmark_cute.cpp
│   └── benchmark_deepgemm.cpp
└── examples/                         # 使用示例
    ├── simple_matmul.cpp
    └── flash_attention.cpp
```

## 快速开始

### 1. 环境要求

- CUDA >= 12.0
- Python >= 3.10
- Triton >= 2.1.0
- CMake >= 3.20
- GCC >= 11.0

### 2. 安装依赖

```bash
# 核心依赖
pip install triton torch numpy

# CuteDSL (NVIDIA CUTLASS 3.x)
pip install nvidia-cutlass

# 可选：DeepGEMM (from DeepSeek)
# git clone https://github.com/deepseek-ai/DeepGEMM
# pip install -e DeepGEMM
```

### 3. 编译 Kernels

```bash
# 编译所有 Triton kernels 为 cubin
python python/compile_all.py --output compiled_kernels/

# 仅编译特定 kernel
python python/compiler/triton_compiler.py \
    --kernel python/kernels/triton/matmul.py \
    --output compiled_kernels/triton/
```

### 4. 构建 C++ Runtime

```bash
mkdir build && cd build
cmake .. -DCUDA_ARCH=89  # 根据你的 GPU 架构设置
make -j$(nproc)
```

### 5. 运行测试

```bash
# 运行 C++ 测试
./build/tests/test_triton_loader
./build/tests/test_matmul

# 运行 benchmark
./build/benchmarks/benchmark_all
```

## 使用示例

### C++ 调用 Triton Kernel

```cpp
#include "kernel_runtime.hpp"

int main() {
    using namespace kernel_runtime;
    
    // 初始化 kernel 注册表
    KernelRegistry registry("compiled_kernels/");
    registry.scan_and_register();
    
    // 加载 Triton matmul kernel
    auto matmul = std::make_shared<TritonMatMulKernel>(
        registry.get_raw_kernel("matmul")
    );
    
    // 设置参数并运行
    matmul->set_matrices(d_A, d_B, d_C, M, N, K);
    matmul->run(stream);
    
    return 0;
}
```

### C++ 调用 CuteDSL Kernel

```cpp
#include "kernel_runtime.hpp"

int main() {
    using namespace kernel_runtime;
    
    KernelRegistry registry("compiled_kernels/");
    registry.scan_and_register();
    
    // 加载 CuteDSL GEMM kernel
    auto gemm = std::make_shared<CuteGEMMKernel>(
        registry.get_raw_kernel("cute_gemm")
    );
    
    // D = alpha * A @ B + beta * C
    gemm->set_problem_size(M, N, K)
        .set_matrices(d_A, d_B, d_C, d_D)
        .set_strides(K, N, N, N)  // Row-major
        .set_epilogue(1.0f, 0.0f);
    gemm->run(stream);
    
    // 加载 CuteDSL Attention kernel
    auto attention = std::make_shared<CuteAttentionKernel>(
        registry.get_raw_kernel("cute_attention")
    );
    
    attention->set_qkv(d_Q, d_K, d_V, d_O, batch, heads, seq_len, head_dim)
             .set_causal(true);
    attention->run(stream);
    
    return 0;
}
```

## 性能优化

1. **Kernel 预热**：首次调用会有编译开销，建议预热
2. **参数缓存**：相同参数配置会复用已编译的版本
3. **多 Stream 支持**：支持多 CUDA Stream 并发执行

## License

MIT License

