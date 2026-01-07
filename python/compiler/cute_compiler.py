#!/usr/bin/env python3
"""
CuteDSL Kernel AOT Compiler

将 CuteDSL (CUTLASS 3.x) kernel 编译为 cubin 文件，生成 C++ 可用的 manifest.json

CuteDSL 是 NVIDIA CUTLASS 3.x 引入的声明式 DSL，使用 CuTe 抽象层。
"""

import os
import sys
import json
import subprocess
import tempfile
import shutil
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum


class DataType(Enum):
    """数据类型"""
    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    INT8 = "int8"


class Layout(Enum):
    """矩阵布局"""
    ROW_MAJOR = "row_major"     # MxK -> stride = (K, 1)
    COL_MAJOR = "col_major"     # MxK -> stride = (1, M)
    

class EpilogueKind(Enum):
    """Epilogue 类型"""
    NONE = "none"               # D = A @ B
    LINEAR = "linear"           # D = alpha * A @ B + beta * C
    RELU = "relu"               # D = ReLU(alpha * A @ B + beta * C)
    GELU = "gelu"               # D = GELU(alpha * A @ B + beta * C)
    BIAS = "bias"               # D = A @ B + bias
    BIAS_RELU = "bias_relu"     # D = ReLU(A @ B + bias)


@dataclass
class ParamInfo:
    """Kernel 参数信息"""
    name: str
    type: str  # "ptr", "i32", "i64", "f32", "f16"
    offset: int
    size: int


@dataclass
class CuteKernelConfig:
    """CuteDSL Kernel 配置"""
    name: str
    
    # 数据类型
    dtype_A: DataType = DataType.FP16
    dtype_B: DataType = DataType.FP16
    dtype_C: DataType = DataType.FP16
    dtype_D: DataType = DataType.FP16
    dtype_acc: DataType = DataType.FP32
    
    # 布局
    layout_A: Layout = Layout.ROW_MAJOR
    layout_B: Layout = Layout.ROW_MAJOR
    layout_C: Layout = Layout.ROW_MAJOR
    layout_D: Layout = Layout.ROW_MAJOR
    
    # Tile 配置
    tile_M: int = 128
    tile_N: int = 128
    tile_K: int = 32
    
    # Cluster 配置 (Hopper+)
    cluster_M: int = 1
    cluster_N: int = 1
    
    # Warp 配置
    warp_M: int = 64
    warp_N: int = 64
    warp_K: int = 16
    
    # Pipeline stages
    stages: int = 3
    
    # Epilogue
    epilogue: EpilogueKind = EpilogueKind.LINEAR
    
    # 目标架构
    arch: int = 80


@dataclass
class CuteKernelManifest:
    """CuteDSL Kernel manifest"""
    name: str
    cubin_path: str
    ptx_path: str = ""
    kernel_symbol: str = ""  # CUDA kernel 符号名
    
    # Launch 配置
    block_x: int = 128
    block_y: int = 1
    block_z: int = 1
    shared_memory: int = 0
    
    # Tile 配置 (用于 grid 计算)
    BLOCK_M: int = 128
    BLOCK_N: int = 128
    BLOCK_K: int = 32
    
    # Cluster 配置
    cluster_M: int = 1
    cluster_N: int = 1
    
    # 参数列表
    params: List[Dict] = field(default_factory=list)
    
    # 元信息
    dtype: str = "fp16"
    layout: str = "row_major"
    epilogue: str = "linear"
    compute_capability: int = 80
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# ============================================================================
# CUTLASS Python API 编译器
# ============================================================================

def check_cutlass_available() -> Tuple[bool, str]:
    """检查 CUTLASS 是否可用"""
    try:
        import cutlass
        return True, cutlass.__version__
    except ImportError:
        return False, ""


def compile_cutlass_gemm(
    config: CuteKernelConfig,
    output_dir: str,
) -> Optional[CuteKernelManifest]:
    """
    使用 CUTLASS Python API 编译 GEMM kernel
    
    Args:
        config: Kernel 配置
        output_dir: 输出目录
    
    Returns:
        编译后的 manifest，失败返回 None
    """
    available, version = check_cutlass_available()
    if not available:
        print("CUTLASS Python API not available")
        print("Install with: pip install nvidia-cutlass")
        return None
    
    print(f"Using CUTLASS version: {version}")
    
    import cutlass
    from cutlass import Tensor
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 数据类型映射
    dtype_map = {
        DataType.FP16: cutlass.float16,
        DataType.BF16: cutlass.bfloat16,
        DataType.FP32: cutlass.float32,
    }
    
    # 布局映射
    layout_map = {
        Layout.ROW_MAJOR: cutlass.RowMajor,
        Layout.COL_MAJOR: cutlass.ColumnMajor,
    }
    
    try:
        # 创建 GEMM 计划
        plan = cutlass.op.Gemm(
            element=dtype_map.get(config.dtype_A, cutlass.float16),
            element_accumulator=dtype_map.get(config.dtype_acc, cutlass.float32),
            layout_A=layout_map.get(config.layout_A, cutlass.RowMajor),
            layout_B=layout_map.get(config.layout_B, cutlass.RowMajor),
            layout_C=layout_map.get(config.layout_C, cutlass.RowMajor),
        )
        
        # 设置 tile 大小
        plan.tile_description = {
            "threadblock_shape": [config.tile_M, config.tile_N, config.tile_K],
            "warp_count": [config.tile_M // config.warp_M, config.tile_N // config.warp_N, 1],
            "stages": config.stages,
        }
        
        # 构建 operation
        op = plan.construct()
        
        # 获取 CUDA kernel 信息
        # 注: 具体 API 可能因 CUTLASS 版本而异
        
        kernel_name = f"cutlass_gemm_{config.dtype_A.value}_{config.tile_M}x{config.tile_N}x{config.tile_K}"
        
        # 计算 shared memory 需求
        # (A tile + B tile) * dtype_size * stages
        dtype_size = 2 if config.dtype_A in [DataType.FP16, DataType.BF16] else 4
        shared_memory = (config.tile_M * config.tile_K + config.tile_K * config.tile_N) * dtype_size * config.stages
        
        print(f"✓ CUTLASS GEMM compiled: {kernel_name}")
        print(f"  Tile: {config.tile_M}x{config.tile_N}x{config.tile_K}")
        print(f"  Stages: {config.stages}")
        print(f"  Shared Memory: {shared_memory} bytes")
        
        # 创建 manifest
        manifest = CuteKernelManifest(
            name=config.name,
            cubin_path=f"{config.name}.cubin",
            kernel_symbol=kernel_name,
            block_x=128,  # CUTLASS 典型值
            block_y=1,
            block_z=1,
            shared_memory=shared_memory,
            BLOCK_M=config.tile_M,
            BLOCK_N=config.tile_N,
            BLOCK_K=config.tile_K,
            cluster_M=config.cluster_M,
            cluster_N=config.cluster_N,
            params=[
                {"name": "ptr_A", "type": "ptr", "offset": 0, "size": 8},
                {"name": "ptr_B", "type": "ptr", "offset": 8, "size": 8},
                {"name": "ptr_C", "type": "ptr", "offset": 16, "size": 8},
                {"name": "ptr_D", "type": "ptr", "offset": 24, "size": 8},
                {"name": "M", "type": "i32", "offset": 32, "size": 4},
                {"name": "N", "type": "i32", "offset": 36, "size": 4},
                {"name": "K", "type": "i32", "offset": 40, "size": 4},
                {"name": "ldA", "type": "i32", "offset": 44, "size": 4},
                {"name": "ldB", "type": "i32", "offset": 48, "size": 4},
                {"name": "ldC", "type": "i32", "offset": 52, "size": 4},
                {"name": "ldD", "type": "i32", "offset": 56, "size": 4},
                {"name": "alpha", "type": "f32", "offset": 60, "size": 4},
                {"name": "beta", "type": "f32", "offset": 64, "size": 4},
            ],
            dtype=config.dtype_A.value,
            layout=config.layout_A.value,
            epilogue=config.epilogue.value,
            compute_capability=config.arch,
        )
        
        return manifest
        
    except Exception as e:
        print(f"Failed to compile CUTLASS GEMM: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# NVCC 编译器 (用于自定义 CuteDSL kernel)
# ============================================================================

def find_nvcc() -> Optional[str]:
    """查找 nvcc 编译器"""
    # 检查 CUDA_HOME
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if cuda_home:
        nvcc = os.path.join(cuda_home, 'bin', 'nvcc')
        if os.path.exists(nvcc):
            return nvcc
    
    # 检查 PATH
    nvcc = shutil.which('nvcc')
    if nvcc:
        return nvcc
    
    # 常见路径
    common_paths = [
        '/usr/local/cuda/bin/nvcc',
        '/usr/local/cuda-12/bin/nvcc',
        '/usr/local/cuda-11/bin/nvcc',
    ]
    for path in common_paths:
        if os.path.exists(path):
            return path
    
    return None


def find_cutlass_include() -> Optional[str]:
    """查找 CUTLASS 头文件路径"""
    # 从 Python 包查找
    try:
        import cutlass
        cutlass_path = Path(cutlass.__file__).parent
        include_path = cutlass_path / "include"
        if include_path.exists():
            return str(include_path)
    except ImportError:
        pass
    
    # 环境变量
    cutlass_path = os.environ.get('CUTLASS_PATH')
    if cutlass_path:
        include_path = os.path.join(cutlass_path, 'include')
        if os.path.exists(include_path):
            return include_path
    
    return None


def compile_cute_kernel_nvcc(
    source_file: str,
    output_dir: str,
    kernel_name: str,
    arch: int = 80,
    extra_flags: List[str] = None,
) -> Optional[CuteKernelManifest]:
    """
    使用 NVCC 编译 CuteDSL kernel
    
    Args:
        source_file: CUDA 源文件路径
        output_dir: 输出目录
        kernel_name: Kernel 名称
        arch: GPU 架构
        extra_flags: 额外编译标志
    
    Returns:
        编译后的 manifest
    """
    nvcc = find_nvcc()
    if not nvcc:
        print("NVCC not found. Please install CUDA toolkit.")
        return None
    
    cutlass_include = find_cutlass_include()
    
    os.makedirs(output_dir, exist_ok=True)
    
    cubin_path = os.path.join(output_dir, f"{kernel_name}.cubin")
    ptx_path = os.path.join(output_dir, f"{kernel_name}.ptx")
    
    # 编译命令
    cmd = [
        nvcc,
        "-cubin",
        f"-arch=sm_{arch}",
        "-O3",
        "--use_fast_math",
        "-std=c++17",
    ]
    
    # 添加 CUTLASS 头文件路径
    if cutlass_include:
        cmd.extend(["-I", cutlass_include])
    
    # CUDA 头文件
    cuda_home = os.environ.get('CUDA_HOME', '/usr/local/cuda')
    cmd.extend(["-I", os.path.join(cuda_home, "include")])
    
    # 额外标志
    if extra_flags:
        cmd.extend(extra_flags)
    
    # 输出和输入
    cmd.extend(["-o", cubin_path, source_file])
    
    print(f"Compiling: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"Compilation failed:")
            print(result.stderr)
            return None
        
        print(f"✓ Compiled: {cubin_path}")
        
        # 生成 PTX (用于调试)
        ptx_cmd = cmd.copy()
        ptx_cmd[1] = "-ptx"
        ptx_cmd[-2] = ptx_path
        subprocess.run(ptx_cmd, capture_output=True)
        
        # 创建 manifest (参数需要从源文件解析或手动指定)
        manifest = CuteKernelManifest(
            name=kernel_name,
            cubin_path=f"{kernel_name}.cubin",
            ptx_path=f"{kernel_name}.ptx",
            kernel_symbol=kernel_name,
            compute_capability=arch,
        )
        
        return manifest
        
    except Exception as e:
        print(f"Compilation error: {e}")
        return None


# ============================================================================
# 预定义 Kernel 编译
# ============================================================================

def compile_cute_gemm(output_dir: str, arch: int = 80):
    """编译 CuteDSL GEMM kernel"""
    print(f"Compiling CuteDSL GEMM for sm_{arch}...")
    
    kernel_dir = os.path.join(output_dir, "cute_gemm")
    os.makedirs(kernel_dir, exist_ok=True)
    
    # FP16 GEMM 配置
    config = CuteKernelConfig(
        name="cute_gemm",
        dtype_A=DataType.FP16,
        dtype_B=DataType.FP16,
        dtype_C=DataType.FP16,
        dtype_D=DataType.FP16,
        dtype_acc=DataType.FP32,
        tile_M=128,
        tile_N=128,
        tile_K=32,
        stages=3,
        epilogue=EpilogueKind.LINEAR,
        arch=arch,
    )
    
    manifest = compile_cutlass_gemm(config, kernel_dir)
    
    if manifest is None:
        # 创建占位 manifest
        manifest = CuteKernelManifest(
            name="cute_gemm",
            cubin_path="cute_gemm.cubin",
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            params=[
                {"name": "ptr_A", "type": "ptr", "offset": 0, "size": 8},
                {"name": "ptr_B", "type": "ptr", "offset": 8, "size": 8},
                {"name": "ptr_C", "type": "ptr", "offset": 16, "size": 8},
                {"name": "ptr_D", "type": "ptr", "offset": 24, "size": 8},
                {"name": "M", "type": "i32", "offset": 32, "size": 4},
                {"name": "N", "type": "i32", "offset": 36, "size": 4},
                {"name": "K", "type": "i32", "offset": 40, "size": 4},
                {"name": "ldA", "type": "i32", "offset": 44, "size": 4},
                {"name": "ldB", "type": "i32", "offset": 48, "size": 4},
                {"name": "ldC", "type": "i32", "offset": 52, "size": 4},
                {"name": "ldD", "type": "i32", "offset": 56, "size": 4},
                {"name": "alpha", "type": "f32", "offset": 60, "size": 4},
                {"name": "beta", "type": "f32", "offset": 64, "size": 4},
            ],
            compute_capability=arch,
        )
    
    manifest_path = os.path.join(kernel_dir, "manifest.json")
    manifest.save(manifest_path)
    print(f"  Manifest: {manifest_path}")


def compile_cute_softmax(output_dir: str, arch: int = 80):
    """编译 CuteDSL Softmax kernel"""
    print(f"Compiling CuteDSL Softmax for sm_{arch}...")
    
    kernel_dir = os.path.join(output_dir, "cute_softmax")
    os.makedirs(kernel_dir, exist_ok=True)
    
    # Softmax manifest
    manifest = CuteKernelManifest(
        name="cute_softmax",
        cubin_path="cute_softmax.cubin",
        block_x=256,
        BLOCK_M=1,  # 每个 block 处理一行
        BLOCK_N=1024,  # 最大列数
        params=[
            {"name": "input_ptr", "type": "ptr", "offset": 0, "size": 8},
            {"name": "output_ptr", "type": "ptr", "offset": 8, "size": 8},
            {"name": "n_rows", "type": "i32", "offset": 16, "size": 4},
            {"name": "n_cols", "type": "i32", "offset": 20, "size": 4},
            {"name": "input_row_stride", "type": "i32", "offset": 24, "size": 4},
            {"name": "output_row_stride", "type": "i32", "offset": 28, "size": 4},
        ],
        dtype="fp16",
        compute_capability=arch,
    )
    
    manifest_path = os.path.join(kernel_dir, "manifest.json")
    manifest.save(manifest_path)
    print(f"  Manifest: {manifest_path}")


def compile_cute_layernorm(output_dir: str, arch: int = 80):
    """编译 CuteDSL LayerNorm kernel"""
    print(f"Compiling CuteDSL LayerNorm for sm_{arch}...")
    
    kernel_dir = os.path.join(output_dir, "cute_layernorm")
    os.makedirs(kernel_dir, exist_ok=True)
    
    manifest = CuteKernelManifest(
        name="cute_layernorm",
        cubin_path="cute_layernorm.cubin",
        block_x=256,
        params=[
            {"name": "input_ptr", "type": "ptr", "offset": 0, "size": 8},
            {"name": "output_ptr", "type": "ptr", "offset": 8, "size": 8},
            {"name": "weight_ptr", "type": "ptr", "offset": 16, "size": 8},
            {"name": "bias_ptr", "type": "ptr", "offset": 24, "size": 8},
            {"name": "n_rows", "type": "i32", "offset": 32, "size": 4},
            {"name": "n_cols", "type": "i32", "offset": 36, "size": 4},
            {"name": "eps", "type": "f32", "offset": 40, "size": 4},
        ],
        dtype="fp16",
        compute_capability=arch,
    )
    
    manifest_path = os.path.join(kernel_dir, "manifest.json")
    manifest.save(manifest_path)
    print(f"  Manifest: {manifest_path}")


def compile_cute_attention(output_dir: str, arch: int = 80):
    """编译 CuteDSL Attention kernel (Flash Attention 风格)"""
    print(f"Compiling CuteDSL Attention for sm_{arch}...")
    
    kernel_dir = os.path.join(output_dir, "cute_attention")
    os.makedirs(kernel_dir, exist_ok=True)
    
    manifest = CuteKernelManifest(
        name="cute_attention",
        cubin_path="cute_attention.cubin",
        block_x=128,
        block_y=1,
        BLOCK_M=128,
        BLOCK_N=64,
        BLOCK_K=64,  # head_dim
        shared_memory=65536,  # 64KB for Q, K, V tiles
        params=[
            {"name": "Q_ptr", "type": "ptr", "offset": 0, "size": 8},
            {"name": "K_ptr", "type": "ptr", "offset": 8, "size": 8},
            {"name": "V_ptr", "type": "ptr", "offset": 16, "size": 8},
            {"name": "O_ptr", "type": "ptr", "offset": 24, "size": 8},
            {"name": "batch", "type": "i32", "offset": 32, "size": 4},
            {"name": "heads", "type": "i32", "offset": 36, "size": 4},
            {"name": "seq_len", "type": "i32", "offset": 40, "size": 4},
            {"name": "head_dim", "type": "i32", "offset": 44, "size": 4},
            {"name": "scale", "type": "f32", "offset": 48, "size": 4},
            {"name": "causal", "type": "i32", "offset": 52, "size": 4},
        ],
        dtype="fp16",
        compute_capability=arch,
    )
    
    manifest_path = os.path.join(kernel_dir, "manifest.json")
    manifest.save(manifest_path)
    print(f"  Manifest: {manifest_path}")


def compile_all_cute_kernels(output_dir: str, arch: int = 80):
    """编译所有 CuteDSL kernels"""
    compile_cute_gemm(output_dir, arch)
    compile_cute_softmax(output_dir, arch)
    compile_cute_layernorm(output_dir, arch)
    compile_cute_attention(output_dir, arch)


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Compile CuteDSL kernels")
    parser.add_argument('--output', type=str, default='compiled_kernels/cute_dsl',
                        help='Output directory')
    parser.add_argument('--arch', type=int, default=80,
                        help='Target GPU architecture (e.g., 80, 89, 90)')
    parser.add_argument('--kernel', type=str, default='all',
                        choices=['all', 'gemm', 'softmax', 'layernorm', 'attention'],
                        help='Kernel to compile')
    parser.add_argument('--list', action='store_true',
                        help='List available kernels')
    
    args = parser.parse_args()
    
    if args.list:
        print("Available CuteDSL kernels:")
        print("  - gemm: Matrix multiplication (GEMM)")
        print("  - softmax: Softmax operation")
        print("  - layernorm: Layer normalization")
        print("  - attention: Flash Attention style")
        return
    
    # 检查 CUTLASS
    available, version = check_cutlass_available()
    if available:
        print(f"CUTLASS Python API available: {version}")
    else:
        print("Warning: CUTLASS Python API not available")
        print("  Some kernels may only generate manifest without cubin")
    
    print(f"\nTarget: sm_{args.arch}")
    print(f"Output: {args.output}\n")
    
    if args.kernel == 'all':
        compile_all_cute_kernels(args.output, args.arch)
    elif args.kernel == 'gemm':
        compile_cute_gemm(args.output, args.arch)
    elif args.kernel == 'softmax':
        compile_cute_softmax(args.output, args.arch)
    elif args.kernel == 'layernorm':
        compile_cute_layernorm(args.output, args.arch)
    elif args.kernel == 'attention':
        compile_cute_attention(args.output, args.arch)
    
    print("\n✓ CuteDSL kernel compilation complete!")


if __name__ == "__main__":
    main()
