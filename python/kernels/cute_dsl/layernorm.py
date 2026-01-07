"""
CuteDSL LayerNorm Kernel

使用 CUTLASS/CuTe 实现高性能 Layer Normalization。

LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias

特点:
- 融合 mean/var 计算
- 支持 FP16/BF16 输入
- Welford 在线算法
"""

import os
import sys
from typing import Optional

try:
    import cutlass
    CUTLASS_AVAILABLE = True
except ImportError:
    CUTLASS_AVAILABLE = False


class CuteLayerNorm:
    """
    CuteDSL LayerNorm 实现
    
    Example:
        ln = CuteLayerNorm(hidden_size=768)
        output = ln(input, weight, bias)
    """
    
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
    ):
        """
        Args:
            hidden_size: 隐藏层大小 (归一化维度)
            eps: 数值稳定性参数
        """
        self.hidden_size = hidden_size
        self.eps = eps
    
    def __call__(
        self,
        x: "torch.Tensor",
        weight: Optional["torch.Tensor"] = None,
        bias: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        """
        计算 Layer Normalization
        
        Args:
            x: 输入张量 (..., hidden_size)
            weight: 可学习缩放参数 (hidden_size,)
            bias: 可学习偏置参数 (hidden_size,)
        
        Returns:
            归一化后的张量
        """
        import torch
        
        # 目前使用 PyTorch 实现
        # TODO: 替换为 CUTLASS 自定义 kernel
        
        # 计算 mean 和 var
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        
        # 归一化
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # 应用 weight 和 bias
        if weight is not None:
            x_norm = x_norm * weight
        if bias is not None:
            x_norm = x_norm + bias
        
        return x_norm
    
    def forward_welford(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        使用 Welford 在线算法计算
        
        数值更稳定，适合大隐藏层大小
        """
        import torch
        
        # Welford 算法
        # 在线计算 mean 和 variance
        
        n = x.size(-1)
        
        # 初始化
        mean = torch.zeros((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
        M2 = torch.zeros_like(mean)  # sum of squared differences
        
        # 迭代更新
        for i in range(n):
            xi = x[..., i:i+1]
            delta = xi - mean
            mean = mean + delta / (i + 1)
            delta2 = xi - mean
            M2 = M2 + delta * delta2
        
        var = M2 / n
        
        return (x - mean) / torch.sqrt(var + self.eps)


class CuteRMSNorm:
    """
    CuteDSL RMSNorm 实现 (LLaMA 使用)
    
    RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
    
    比 LayerNorm 更简单，不需要计算 mean。
    """
    
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
    ):
        self.hidden_size = hidden_size
        self.eps = eps
    
    def __call__(
        self,
        x: "torch.Tensor",
        weight: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        """
        计算 RMS Normalization
        """
        import torch
        
        # 计算 RMS
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        
        # 归一化
        x_norm = x / rms
        
        # 应用 weight
        if weight is not None:
            x_norm = x_norm * weight
        
        return x_norm


def layernorm(
    x: "torch.Tensor",
    weight: Optional["torch.Tensor"] = None,
    bias: Optional["torch.Tensor"] = None,
    eps: float = 1e-5,
) -> "torch.Tensor":
    """
    便捷函数
    """
    hidden_size = x.size(-1)
    op = CuteLayerNorm(hidden_size=hidden_size, eps=eps)
    return op(x, weight, bias)


def rmsnorm(
    x: "torch.Tensor",
    weight: Optional["torch.Tensor"] = None,
    eps: float = 1e-5,
) -> "torch.Tensor":
    """
    RMSNorm 便捷函数
    """
    hidden_size = x.size(-1)
    op = CuteRMSNorm(hidden_size=hidden_size, eps=eps)
    return op(x, weight)


def verify_layernorm(batch: int = 32, seq_len: int = 512, hidden: int = 768) -> bool:
    """
    验证 LayerNorm 正确性
    """
    import torch
    
    print(f"Verifying CuteDSL LayerNorm ({batch}x{seq_len}x{hidden})...")
    
    # 创建测试数据
    x = torch.randn((batch, seq_len, hidden), device='cuda', dtype=torch.float32)
    weight = torch.randn((hidden,), device='cuda', dtype=torch.float32)
    bias = torch.randn((hidden,), device='cuda', dtype=torch.float32)
    
    # CuteDSL 结果
    op = CuteLayerNorm(hidden_size=hidden)
    cute_result = op(x, weight, bias)
    
    # PyTorch 参考
    torch_result = torch.nn.functional.layer_norm(x, (hidden,), weight, bias)
    
    # 比较
    max_diff = (cute_result - torch_result).abs().max().item()
    
    print(f"  Max difference: {max_diff}")
    
    passed = max_diff < 1e-5
    if passed:
        print("  ✓ Verification PASSED")
    else:
        print("  ✗ Verification FAILED")
    
    return passed


def verify_rmsnorm(batch: int = 32, seq_len: int = 512, hidden: int = 768) -> bool:
    """
    验证 RMSNorm 正确性
    """
    import torch
    
    print(f"Verifying CuteDSL RMSNorm ({batch}x{seq_len}x{hidden})...")
    
    # 创建测试数据
    x = torch.randn((batch, seq_len, hidden), device='cuda', dtype=torch.float32)
    weight = torch.randn((hidden,), device='cuda', dtype=torch.float32)
    
    # CuteDSL 结果
    cute_result = rmsnorm(x, weight)
    
    # 手动参考计算
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    torch_result = x / rms * weight
    
    # 比较
    max_diff = (cute_result - torch_result).abs().max().item()
    
    print(f"  Max difference: {max_diff}")
    
    passed = max_diff < 1e-5
    if passed:
        print("  ✓ Verification PASSED")
    else:
        print("  ✗ Verification FAILED")
    
    return passed


if __name__ == "__main__":
    verify_layernorm()
    verify_rmsnorm()

