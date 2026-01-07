#!/usr/bin/env python3
"""
Triton Kernel AOT Compiler

将 Triton kernel 编译为 cubin 文件，生成 C++ 可用的 manifest.json
"""

import os
import sys
import json
import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel, compile as triton_compile
from triton.runtime import driver


@dataclass
class ParamInfo:
    """Kernel 参数信息"""
    name: str
    type: str  # "ptr", "i32", "i64", "f32", "f64"
    offset: int
    size: int


@dataclass
class KernelManifest:
    """Kernel manifest 信息"""
    name: str
    cubin_path: str
    ptx_path: str = ""
    
    # Launch 配置
    block_x: int = 256
    block_y: int = 1
    block_z: int = 1
    shared_memory: int = 0
    
    # Tile 配置 (用于 grid 计算)
    BLOCK_M: int = 128
    BLOCK_N: int = 128
    BLOCK_K: int = 32
    
    # 参数列表
    params: List[ParamInfo] = None
    
    # 元信息
    num_warps: int = 4
    num_stages: int = 3
    compute_capability: int = 80
    
    def __post_init__(self):
        if self.params is None:
            self.params = []
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['params'] = [asdict(p) for p in self.params]
        return d
    
    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


def get_type_info(dtype) -> Tuple[str, int]:
    """获取类型名称和大小"""
    type_map = {
        'fp16': ('f16', 2),
        'fp32': ('f32', 4),
        'fp64': ('f64', 8),
        'int32': ('i32', 4),
        'int64': ('i64', 8),
        'uint32': ('u32', 4),
        'uint64': ('u64', 8),
        'pointer': ('ptr', 8),
    }
    
    dtype_str = str(dtype).lower()
    for key, (name, size) in type_map.items():
        if key in dtype_str:
            return name, size
    
    # 默认作为指针处理
    return 'ptr', 8


def extract_kernel_signature(kernel_fn) -> List[ParamInfo]:
    """从 kernel 函数提取参数签名"""
    import inspect
    
    sig = inspect.signature(kernel_fn.fn)
    params = []
    offset = 0
    
    for name, param in sig.parameters.items():
        # 跳过 constexpr 参数
        if hasattr(param.annotation, '__metadata__'):
            continue
        
        # 判断类型
        if 'ptr' in name.lower() or name.endswith('_ptr'):
            type_name = 'ptr'
            size = 8
        elif 'stride' in name.lower():
            type_name = 'i32'
            size = 4
        elif name in ['M', 'N', 'K', 'n_rows', 'n_cols']:
            type_name = 'i32'
            size = 4
        else:
            # 默认 int32
            type_name = 'i32'
            size = 4
        
        params.append(ParamInfo(
            name=name,
            type=type_name,
            offset=offset,
            size=size
        ))
        offset += size
    
    return params


def compile_triton_kernel(
    kernel_fn,
    kernel_name: str,
    output_dir: str,
    signature: Dict[str, Any],
    constants: Dict[str, Any] = None,
    num_warps: int = 4,
    num_stages: int = 3,
    target_arch: int = 80,
) -> KernelManifest:
    """
    编译单个 Triton kernel 到 cubin
    
    Args:
        kernel_fn: Triton kernel 函数
        kernel_name: Kernel 名称
        output_dir: 输出目录
        signature: 参数签名 (如 {'a_ptr': '*fp16', 'M': 'i32'})
        constants: constexpr 常量
        num_warps: warp 数量
        num_stages: pipeline stages
        target_arch: 目标 GPU 架构 (如 80 for sm_80)
    
    Returns:
        KernelManifest
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if constants is None:
        constants = {}
    
    # 编译
    src = triton.compiler.ASTSource(
        fn=kernel_fn,
        signature=signature,
        constants=constants,
    )
    
    compiled = triton_compile(
        src,
        target=triton.runtime.driver.active.get_current_target(),
        options=triton.compiler.AttrsDescriptor(
            num_warps=num_warps,
            num_stages=num_stages,
        ),
    )
    
    # 保存 cubin
    cubin_path = os.path.join(output_dir, f"{kernel_name}.cubin")
    with open(cubin_path, 'wb') as f:
        f.write(compiled.asm['cubin'])
    
    # 保存 PTX (可选，用于调试)
    ptx_path = os.path.join(output_dir, f"{kernel_name}.ptx")
    with open(ptx_path, 'w') as f:
        f.write(compiled.asm.get('ptx', ''))
    
    # 提取参数信息
    params = []
    offset = 0
    for name, dtype in signature.items():
        if dtype.startswith('*'):
            type_name = 'ptr'
            size = 8
        elif dtype == 'i32':
            type_name = 'i32'
            size = 4
        elif dtype == 'i64':
            type_name = 'i64'
            size = 8
        elif dtype == 'fp32':
            type_name = 'f32'
            size = 4
        elif dtype == 'fp16':
            type_name = 'f16'
            size = 2
        else:
            type_name = 'i32'
            size = 4
        
        params.append(ParamInfo(name=name, type=type_name, offset=offset, size=size))
        offset += size
    
    # 创建 manifest
    manifest = KernelManifest(
        name=kernel_name,
        cubin_path=f"{kernel_name}.cubin",
        ptx_path=f"{kernel_name}.ptx",
        block_x=num_warps * 32,  # 估算
        shared_memory=compiled.metadata.shared if hasattr(compiled.metadata, 'shared') else 0,
        BLOCK_M=constants.get('BLOCK_M', 128),
        BLOCK_N=constants.get('BLOCK_N', 128),
        BLOCK_K=constants.get('BLOCK_K', 32),
        params=params,
        num_warps=num_warps,
        num_stages=num_stages,
        compute_capability=target_arch,
    )
    
    # 保存 manifest
    manifest_path = os.path.join(output_dir, "manifest.json")
    manifest.save(manifest_path)
    
    print(f"✓ Compiled {kernel_name}")
    print(f"  - cubin: {cubin_path}")
    print(f"  - manifest: {manifest_path}")
    
    return manifest


def compile_matmul_kernel(output_dir: str, target_arch: int = 80):
    """编译 MatMul kernel"""
    from kernels.triton.matmul import matmul_kernel_fixed
    
    signature = {
        'a_ptr': '*fp16',
        'b_ptr': '*fp16', 
        'c_ptr': '*fp16',
        'M': 'i32',
        'N': 'i32',
        'K': 'i32',
        'stride_am': 'i32',
        'stride_ak': 'i32',
        'stride_bk': 'i32',
        'stride_bn': 'i32',
        'stride_cm': 'i32',
        'stride_cn': 'i32',
    }
    
    constants = {
        'BLOCK_M': 128,
        'BLOCK_N': 128,
        'BLOCK_K': 32,
        'GROUP_SIZE_M': 8,
    }
    
    return compile_triton_kernel(
        kernel_fn=matmul_kernel_fixed,
        kernel_name="matmul",
        output_dir=os.path.join(output_dir, "matmul"),
        signature=signature,
        constants=constants,
        num_warps=4,
        num_stages=4,
        target_arch=target_arch,
    )


def compile_softmax_kernel(output_dir: str, target_arch: int = 80):
    """编译 Softmax kernel"""
    from kernels.triton.softmax import softmax_kernel
    
    signature = {
        'output_ptr': '*fp32',
        'input_ptr': '*fp32',
        'input_row_stride': 'i32',
        'output_row_stride': 'i32',
        'n_rows': 'i32',
        'n_cols': 'i32',
    }
    
    constants = {
        'BLOCK_SIZE': 1024,
    }
    
    return compile_triton_kernel(
        kernel_fn=softmax_kernel,
        kernel_name="softmax",
        output_dir=os.path.join(output_dir, "softmax"),
        signature=signature,
        constants=constants,
        num_warps=4,
        num_stages=2,
        target_arch=target_arch,
    )


def main():
    parser = argparse.ArgumentParser(description="Compile Triton kernels to cubin")
    parser.add_argument('--kernel', type=str, help='Specific kernel to compile')
    parser.add_argument('--output', type=str, default='compiled_kernels/triton',
                        help='Output directory')
    parser.add_argument('--arch', type=int, default=80,
                        help='Target GPU architecture (e.g., 80 for sm_80)')
    parser.add_argument('--list', action='store_true', help='List available kernels')
    
    args = parser.parse_args()
    
    # 添加 python 目录到 path
    python_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(python_dir))
    
    available_kernels = {
        'matmul': compile_matmul_kernel,
        'softmax': compile_softmax_kernel,
    }
    
    if args.list:
        print("Available kernels:")
        for name in available_kernels:
            print(f"  - {name}")
        return
    
    if args.kernel:
        if args.kernel not in available_kernels:
            print(f"Unknown kernel: {args.kernel}")
            print(f"Available: {list(available_kernels.keys())}")
            sys.exit(1)
        
        available_kernels[args.kernel](args.output, args.arch)
    else:
        # 编译所有
        print(f"Compiling all kernels to {args.output}")
        for name, compile_fn in available_kernels.items():
            try:
                compile_fn(args.output, args.arch)
            except Exception as e:
                print(f"✗ Failed to compile {name}: {e}")


if __name__ == "__main__":
    main()

