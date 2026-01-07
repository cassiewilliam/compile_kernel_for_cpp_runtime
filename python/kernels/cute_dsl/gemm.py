"""
CuteDSL GEMM Kernel

使用 NVIDIA CUTLASS 3.x Python API 定义 GEMM kernel。
CuteDSL 是 CUTLASS 3.x 引入的声明式 DSL，基于 CuTe 张量抽象。

支持的特性:
- FP16/BF16/FP32/FP8 数据类型
- 多种矩阵布局
- 多种 Epilogue (Linear, GELU, Bias)
- Tensor Core 加速
"""

import os
import sys
from typing import Optional, Tuple
from enum import Enum

# CUTLASS 导入
try:
    import cutlass
    from cutlass import Tensor
    CUTLASS_AVAILABLE = True
    CUTLASS_VERSION = cutlass.__version__
except ImportError:
    CUTLASS_AVAILABLE = False
    CUTLASS_VERSION = None


class GEMMLayout(Enum):
    """GEMM 布局配置"""
    NN = "nn"  # A: RowMajor, B: RowMajor
    NT = "nt"  # A: RowMajor, B: ColMajor
    TN = "tn"  # A: ColMajor, B: RowMajor
    TT = "tt"  # A: ColMajor, B: ColMajor


class GEMMDataType(Enum):
    """GEMM 数据类型"""
    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"


def check_cutlass() -> bool:
    """检查 CUTLASS 是否可用"""
    if not CUTLASS_AVAILABLE:
        print("=" * 60)
        print("CUTLASS Python API not available!")
        print("=" * 60)
        print()
        print("To install CUTLASS:")
        print("  pip install nvidia-cutlass")
        print()
        print("Or build from source:")
        print("  git clone https://github.com/NVIDIA/cutlass.git")
        print("  cd cutlass")
        print("  pip install .")
        print()
        print("Requirements:")
        print("  - CUDA >= 12.0")
        print("  - Python >= 3.8")
        print("  - PyTorch (optional, for tensor utilities)")
        print("=" * 60)
        return False
    
    print(f"CUTLASS version: {CUTLASS_VERSION}")
    return True


def get_cutlass_dtype(dtype: GEMMDataType):
    """获取 CUTLASS 数据类型"""
    if not CUTLASS_AVAILABLE:
        raise RuntimeError("CUTLASS not available")
    
    dtype_map = {
        GEMMDataType.FP16: cutlass.float16,
        GEMMDataType.BF16: cutlass.bfloat16,
        GEMMDataType.FP32: cutlass.float32,
    }
    
    # FP8 需要 CUTLASS 3.x 和 Hopper
    if dtype in [GEMMDataType.FP8_E4M3, GEMMDataType.FP8_E5M2]:
        if hasattr(cutlass, 'float8_e4m3fn'):
            if dtype == GEMMDataType.FP8_E4M3:
                return cutlass.float8_e4m3fn
            else:
                return cutlass.float8_e5m2
        else:
            raise RuntimeError(f"FP8 not supported in CUTLASS {CUTLASS_VERSION}")
    
    return dtype_map.get(dtype, cutlass.float16)


def get_cutlass_layout(layout: GEMMLayout) -> Tuple:
    """获取 CUTLASS 布局"""
    if not CUTLASS_AVAILABLE:
        raise RuntimeError("CUTLASS not available")
    
    layout_map = {
        GEMMLayout.NN: (cutlass.RowMajor, cutlass.RowMajor),
        GEMMLayout.NT: (cutlass.RowMajor, cutlass.ColumnMajor),
        GEMMLayout.TN: (cutlass.ColumnMajor, cutlass.RowMajor),
        GEMMLayout.TT: (cutlass.ColumnMajor, cutlass.ColumnMajor),
    }
    
    return layout_map.get(layout, (cutlass.RowMajor, cutlass.RowMajor))


class CuteGEMM:
    """
    CuteDSL GEMM Wrapper
    
    使用 CUTLASS Python API 创建和执行 GEMM 操作。
    
    Example:
        gemm = CuteGEMM(dtype=GEMMDataType.FP16, layout=GEMMLayout.NN)
        D = gemm(A, B, C, alpha=1.0, beta=0.0)
    """
    
    def __init__(
        self,
        dtype: GEMMDataType = GEMMDataType.FP16,
        layout: GEMMLayout = GEMMLayout.NN,
        accumulator_dtype: GEMMDataType = GEMMDataType.FP32,
    ):
        if not check_cutlass():
            raise RuntimeError("CUTLASS not available")
        
        self.dtype = dtype
        self.layout = layout
        self.accumulator_dtype = accumulator_dtype
        
        self._plan = None
        self._op = None
    
    def _create_plan(self):
        """创建 GEMM 计划"""
        element = get_cutlass_dtype(self.dtype)
        acc_element = get_cutlass_dtype(self.accumulator_dtype)
        layout_A, layout_B = get_cutlass_layout(self.layout)
        
        self._plan = cutlass.op.Gemm(
            element=element,
            element_accumulator=acc_element,
            layout_A=layout_A,
            layout_B=layout_B,
            layout_C=cutlass.RowMajor,
        )
        
        return self._plan
    
    def _get_op(self):
        """获取或创建 GEMM operation"""
        if self._op is None:
            if self._plan is None:
                self._create_plan()
            self._op = self._plan.construct()
        return self._op
    
    def __call__(
        self,
        A,  # torch.Tensor (M, K)
        B,  # torch.Tensor (K, N)
        C = None,  # torch.Tensor (M, N), optional
        alpha: float = 1.0,
        beta: float = 0.0,
    ):
        """
        执行 GEMM: D = alpha * A @ B + beta * C
        
        Args:
            A: 输入矩阵 A (M x K)
            B: 输入矩阵 B (K x N)
            C: 输入矩阵 C (M x N), 如果 None 且 beta != 0，则使用零矩阵
            alpha: A @ B 的缩放因子
            beta: C 的缩放因子
        
        Returns:
            D: 输出矩阵 (M x N)
        """
        import torch
        
        M, K = A.shape
        K2, N = B.shape
        assert K == K2, f"Dimension mismatch: A is {M}x{K}, B is {K2}x{N}"
        
        # 创建 C 和 D
        if C is None:
            C = torch.zeros((M, N), device=A.device, dtype=A.dtype)
        D = torch.empty((M, N), device=A.device, dtype=A.dtype)
        
        # 执行 GEMM
        op = self._get_op()
        op.run(A, B, C, D, alpha=alpha, beta=beta)
        
        return D
    
    def benchmark(
        self,
        M: int, N: int, K: int,
        iterations: int = 100,
        warmup: int = 10,
    ) -> dict:
        """
        性能测试
        
        Returns:
            dict with keys: avg_ms, min_ms, max_ms, tflops
        """
        import torch
        import time
        
        # 创建测试数据
        A = torch.randn((M, K), device='cuda', dtype=torch.float16)
        B = torch.randn((K, N), device='cuda', dtype=torch.float16)
        C = torch.zeros((M, N), device='cuda', dtype=torch.float16)
        D = torch.empty((M, N), device='cuda', dtype=torch.float16)
        
        op = self._get_op()
        
        # Warmup
        for _ in range(warmup):
            op.run(A, B, C, D)
        torch.cuda.synchronize()
        
        # Benchmark
        times = []
        for _ in range(iterations):
            start = time.perf_counter()
            op.run(A, B, C, D)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms
        
        avg_ms = sum(times) / len(times)
        min_ms = min(times)
        max_ms = max(times)
        
        # TFLOPS
        flops = 2 * M * N * K
        tflops = flops / (avg_ms * 1e-3) / 1e12
        
        return {
            "avg_ms": avg_ms,
            "min_ms": min_ms,
            "max_ms": max_ms,
            "tflops": tflops,
        }


# ============================================================================
# 便捷函数
# ============================================================================

def gemm(
    A, B, C=None,
    alpha: float = 1.0,
    beta: float = 0.0,
    dtype: str = "fp16",
) -> "torch.Tensor":
    """
    CUTLASS GEMM 便捷函数
    
    Args:
        A: 输入矩阵 A (M x K)
        B: 输入矩阵 B (K x N)
        C: 输入矩阵 C (M x N), optional
        alpha: 缩放因子
        beta: 缩放因子
        dtype: 数据类型 ("fp16", "bf16", "fp32")
    
    Returns:
        D = alpha * A @ B + beta * C
    """
    dtype_map = {
        "fp16": GEMMDataType.FP16,
        "bf16": GEMMDataType.BF16,
        "fp32": GEMMDataType.FP32,
    }
    
    gemm_op = CuteGEMM(dtype=dtype_map.get(dtype, GEMMDataType.FP16))
    return gemm_op(A, B, C, alpha=alpha, beta=beta)


def verify_gemm(M: int = 1024, N: int = 1024, K: int = 1024) -> bool:
    """
    验证 CUTLASS GEMM 正确性
    """
    if not CUTLASS_AVAILABLE:
        print("CUTLASS not available, skipping verification")
        return False
    
    import torch
    
    print(f"Verifying CUTLASS GEMM ({M}x{N}x{K})...")
    
    # 创建测试数据
    A = torch.randn((M, K), device='cuda', dtype=torch.float16)
    B = torch.randn((K, N), device='cuda', dtype=torch.float16)
    
    # CUTLASS 结果
    gemm_op = CuteGEMM(dtype=GEMMDataType.FP16)
    cutlass_result = gemm_op(A, B)
    
    # PyTorch 参考
    torch_result = torch.matmul(A, B)
    
    # 比较
    max_diff = (cutlass_result - torch_result).abs().max().item()
    mean_diff = (cutlass_result - torch_result).abs().mean().item()
    
    print(f"  Max difference: {max_diff}")
    print(f"  Mean difference: {mean_diff}")
    
    passed = max_diff < 1e-2
    if passed:
        print("  ✓ Verification PASSED")
    else:
        print("  ✗ Verification FAILED")
    
    return passed


def benchmark_gemm(M: int = 4096, N: int = 4096, K: int = 4096):
    """
    CUTLASS GEMM 性能测试
    """
    if not CUTLASS_AVAILABLE:
        print("CUTLASS not available, skipping benchmark")
        return
    
    print(f"\nBenchmarking CUTLASS GEMM ({M}x{N}x{K})...")
    
    gemm_op = CuteGEMM(dtype=GEMMDataType.FP16)
    results = gemm_op.benchmark(M, N, K)
    
    print(f"  Average time: {results['avg_ms']:.3f} ms")
    print(f"  Min time: {results['min_ms']:.3f} ms")
    print(f"  Max time: {results['max_ms']:.3f} ms")
    print(f"  Performance: {results['tflops']:.2f} TFLOPS")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CuteDSL GEMM")
    parser.add_argument('--verify', action='store_true', help='Run verification')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmark')
    parser.add_argument('--M', type=int, default=4096)
    parser.add_argument('--N', type=int, default=4096)
    parser.add_argument('--K', type=int, default=4096)
    
    args = parser.parse_args()
    
    if not check_cutlass():
        sys.exit(1)
    
    if args.verify:
        verify_gemm(args.M, args.N, args.K)
    
    if args.benchmark:
        benchmark_gemm(args.M, args.N, args.K)
    
    if not args.verify and not args.benchmark:
        # 默认运行验证和基准测试
        verify_gemm(1024, 1024, 1024)
        benchmark_gemm(4096, 4096, 4096)
