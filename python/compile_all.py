#!/usr/bin/env python3
"""
统一编译入口

编译所有 Triton 和 CuteDSL kernels
"""

import os
import sys
import argparse
from pathlib import Path

# 添加当前目录到 path
sys.path.insert(0, str(Path(__file__).parent))


def get_gpu_arch():
    """获取当前 GPU 架构"""
    try:
        import torch
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return major * 10 + minor
    except:
        pass
    return 80  # 默认 sm_80


def compile_triton_kernels(output_dir: str, arch: int):
    """编译所有 Triton kernels"""
    print("=" * 60)
    print("Compiling Triton Kernels")
    print("=" * 60)
    
    triton_output = os.path.join(output_dir, "triton")
    os.makedirs(triton_output, exist_ok=True)
    
    try:
        from compiler.triton_compiler import compile_matmul_kernel, compile_softmax_kernel
        
        compile_matmul_kernel(triton_output, arch)
        compile_softmax_kernel(triton_output, arch)
        
        print("✓ Triton kernels compiled successfully")
        
    except ImportError as e:
        print(f"Warning: Triton not available: {e}")
        print("  Install with: pip install triton torch")
    except Exception as e:
        print(f"Error compiling Triton kernels: {e}")
        import traceback
        traceback.print_exc()


def compile_cute_kernels(output_dir: str, arch: int):
    """编译 CuteDSL kernels"""
    print("\n" + "=" * 60)
    print("Compiling CuteDSL Kernels")
    print("=" * 60)
    
    cute_output = os.path.join(output_dir, "cute_dsl")
    os.makedirs(cute_output, exist_ok=True)
    
    try:
        from compiler.cute_compiler import (
            compile_cute_gemm,
            compile_cute_softmax,
            compile_cute_layernorm,
            compile_cute_attention,
            check_cutlass_available,
        )
        
        available, version = check_cutlass_available()
        if available:
            print(f"CUTLASS Python API version: {version}")
        else:
            print("Note: CUTLASS Python API not available")
            print("  Generating manifest files only (without cubin)")
        
        # 编译各个 kernel
        compile_cute_gemm(cute_output, arch)
        compile_cute_softmax(cute_output, arch)
        compile_cute_layernorm(cute_output, arch)
        compile_cute_attention(cute_output, arch)
        
        print("✓ CuteDSL kernels processed successfully")
        
    except ImportError as e:
        print(f"Warning: CuteDSL compiler not available: {e}")
    except Exception as e:
        print(f"Error compiling CuteDSL kernels: {e}")
        import traceback
        traceback.print_exc()


def setup_deepgemm(output_dir: str):
    """设置 DeepGEMM"""
    print("\n" + "=" * 60)
    print("Setting up DeepGEMM")
    print("=" * 60)
    
    deepgemm_output = os.path.join(output_dir, "deepgemm")
    os.makedirs(deepgemm_output, exist_ok=True)
    
    try:
        import deep_gemm
        print(f"DeepGEMM is available")
        
        # DeepGEMM 通常是预编译的，创建一个 manifest
        manifest = {
            "name": "deepgemm",
            "type": "deepgemm",
            "available": True,
            "path": str(deepgemm_output),
            "kernels": [
                "gemm_fp16",
                "gemm_bf16",
                "gemm_fp8_e4m3",
                "grouped_gemm_fp16",
            ]
        }
        
        import json
        with open(os.path.join(deepgemm_output, "manifest.json"), 'w') as f:
            json.dump(manifest, f, indent=2)
        
        print("✓ DeepGEMM manifest created")
            
    except ImportError:
        print("DeepGEMM not available, skipping...")
        print("  Install from: https://github.com/deepseek-ai/DeepGEMM")


def verify_kernels(output_dir: str):
    """验证编译的 kernels"""
    print("\n" + "=" * 60)
    print("Verifying Compiled Kernels")
    print("=" * 60)
    
    # 检查 Triton kernels
    triton_dir = os.path.join(output_dir, "triton")
    if os.path.exists(triton_dir):
        for kernel_name in ["matmul", "softmax"]:
            manifest_path = os.path.join(triton_dir, kernel_name, "manifest.json")
            if os.path.exists(manifest_path):
                print(f"  ✓ triton/{kernel_name}")
            else:
                print(f"  ✗ triton/{kernel_name} (missing)")
    
    # 检查 CuteDSL kernels
    cute_dir = os.path.join(output_dir, "cute_dsl")
    if os.path.exists(cute_dir):
        for kernel_name in ["cute_gemm", "cute_softmax", "cute_layernorm", "cute_attention"]:
            manifest_path = os.path.join(cute_dir, kernel_name, "manifest.json")
            if os.path.exists(manifest_path):
                print(f"  ✓ cute_dsl/{kernel_name}")
            else:
                print(f"  ✗ cute_dsl/{kernel_name} (missing)")
    
    # 检查 DeepGEMM
    deepgemm_dir = os.path.join(output_dir, "deepgemm")
    if os.path.exists(os.path.join(deepgemm_dir, "manifest.json")):
        print(f"  ✓ deepgemm")


def main():
    parser = argparse.ArgumentParser(description="Compile all kernels")
    parser.add_argument('--output', type=str, default='compiled_kernels',
                        help='Output directory')
    parser.add_argument('--arch', type=int, default=None,
                        help='Target GPU architecture (auto-detect if not specified)')
    parser.add_argument('--triton-only', action='store_true',
                        help='Only compile Triton kernels')
    parser.add_argument('--cute-only', action='store_true',
                        help='Only compile CuteDSL kernels')
    parser.add_argument('--deepgemm-only', action='store_true',
                        help='Only setup DeepGEMM')
    parser.add_argument('--verify', action='store_true',
                        help='Verify compiled kernels')
    parser.add_argument('--list', action='store_true',
                        help='List available kernels')
    
    args = parser.parse_args()
    
    if args.list:
        print("Available kernels:")
        print()
        print("Triton kernels:")
        print("  - matmul: Matrix multiplication (GEMM)")
        print("  - softmax: Softmax operation")
        print("  - flash_attention: Flash Attention (WIP)")
        print()
        print("CuteDSL kernels:")
        print("  - cute_gemm: CUTLASS GEMM")
        print("  - cute_softmax: CUTLASS Softmax")
        print("  - cute_layernorm: Layer Normalization")
        print("  - cute_attention: Flash Attention style")
        print()
        print("DeepGEMM kernels:")
        print("  - gemm_fp16: FP16 GEMM")
        print("  - gemm_bf16: BF16 GEMM")
        print("  - gemm_fp8: FP8 GEMM (Hopper+)")
        print("  - grouped_gemm: Grouped GEMM for MoE")
        return
    
    arch = args.arch if args.arch else get_gpu_arch()
    print(f"Target GPU architecture: sm_{arch}")
    
    # 创建输出目录
    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)
    
    if args.triton_only:
        compile_triton_kernels(output_dir, arch)
    elif args.cute_only:
        compile_cute_kernels(output_dir, arch)
    elif args.deepgemm_only:
        setup_deepgemm(output_dir)
    else:
        # 编译所有
        compile_triton_kernels(output_dir, arch)
        compile_cute_kernels(output_dir, arch)
        setup_deepgemm(output_dir)
    
    if args.verify or not (args.triton_only or args.cute_only or args.deepgemm_only):
        verify_kernels(output_dir)
    
    print("\n" + "=" * 60)
    print("Compilation Complete!")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print()
    print("Next steps:")
    print("  1. Build C++ runtime: ./scripts/build.sh")
    print("  2. Run tests: ./scripts/run_tests.sh")
    print("  3. Run benchmarks: ./scripts/run_benchmarks.sh")


if __name__ == "__main__":
    main()
