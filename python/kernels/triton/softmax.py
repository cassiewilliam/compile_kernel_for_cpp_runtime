"""
Triton Softmax Kernel
高性能 Softmax 实现

Reference: https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""

import triton
import triton.language as tl
import torch


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Fused softmax kernel
    
    对每一行计算 softmax: output[i] = exp(input[i] - max) / sum(exp(input - max))
    """
    # 每个 program 处理一行
    row_idx = tl.program_id(0)
    
    if row_idx >= n_rows:
        return
    
    # 行起始指针
    row_start_ptr = input_ptr + row_idx * input_row_stride
    
    # 列偏移
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    
    # 加载一行数据 (带 mask)
    mask = col_offsets < n_cols
    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
    
    # 计算 max (数值稳定性)
    row_max = tl.max(row, axis=0)
    
    # 减去 max 并计算 exp
    numerator = tl.exp(row - row_max)
    
    # 计算 sum
    denominator = tl.sum(numerator, axis=0)
    
    # 计算 softmax
    softmax_output = numerator / denominator
    
    # 存储结果
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)


@triton.jit
def softmax_kernel_online(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Online softmax kernel (适用于更大的列数)
    
    使用 online 算法，可以处理超过 BLOCK_SIZE 的列
    """
    row_idx = tl.program_id(0)
    
    if row_idx >= n_rows:
        return
    
    row_start_ptr = input_ptr + row_idx * input_row_stride
    
    # Online max and sum computation
    m_i = -float('inf')  # running max
    l_i = 0.0  # running sum of exp
    
    # 第一遍: 计算 max 和 sum(exp)
    for block_start in range(0, n_cols, BLOCK_SIZE):
        col_offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        
        block = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float('inf'))
        
        # Online update
        m_ij = tl.max(block, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        
        # Update running sum
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(block - m_new), axis=0)
        m_i = m_new
    
    # 第二遍: 计算 softmax 并存储
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    
    for block_start in range(0, n_cols, BLOCK_SIZE):
        col_offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        
        block = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float('inf'))
        
        # Compute softmax
        softmax = tl.exp(block - m_i) / l_i
        
        # Store
        tl.store(output_row_start_ptr + col_offsets, softmax, mask=mask)


# ============================================================================
# Safe softmax (处理 -inf)
# ============================================================================

@triton.jit
def safe_softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Safe softmax 处理全 -inf 的情况
    """
    row_idx = tl.program_id(0)
    
    if row_idx >= n_rows:
        return
    
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    
    mask = col_offsets < n_cols
    row = tl.load(input_ptrs, mask=mask, other=-float('inf'))
    
    row_max = tl.max(row, axis=0)
    
    # Safe: 如果 max 是 -inf，设为 0 避免 nan
    safe_max = tl.where(row_max == -float('inf'), 0.0, row_max)
    
    numerator = tl.exp(row - safe_max)
    denominator = tl.sum(numerator, axis=0)
    
    # Safe: 避免除零
    safe_denom = tl.where(denominator == 0.0, 1.0, denominator)
    softmax_output = numerator / safe_denom
    
    # 如果整行都是 -inf，输出均匀分布
    uniform = 1.0 / n_cols
    softmax_output = tl.where(denominator == 0.0, uniform, softmax_output)
    
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=mask)


# ============================================================================
# Python wrapper
# ============================================================================

def softmax(x: torch.Tensor) -> torch.Tensor:
    """
    对最后一维计算 softmax
    """
    n_rows, n_cols = x.shape
    
    # 确保输入是连续的
    x = x.contiguous()
    
    # 分配输出
    y = torch.empty_like(x)
    
    # 选择 BLOCK_SIZE (必须是 2 的幂)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    
    # 限制 BLOCK_SIZE
    BLOCK_SIZE = min(BLOCK_SIZE, 4096)
    
    # 计算 grid
    num_warps = 4 if BLOCK_SIZE >= 2048 else 2
    
    softmax_kernel[(n_rows,)](
        y, x,
        x.stride(0), y.stride(0),
        n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    
    return y


def verify_softmax():
    """验证 softmax 正确性"""
    torch.manual_seed(0)
    
    x = torch.randn((1024, 768), device='cuda', dtype=torch.float32)
    
    # Triton result
    triton_output = softmax(x)
    
    # PyTorch reference
    torch_output = torch.softmax(x, dim=-1)
    
    # Compare
    max_diff = (triton_output - torch_output).abs().max().item()
    print(f"Max difference: {max_diff}")
    
    if max_diff < 1e-5:
        print("✓ Softmax verification passed!")
        return True
    else:
        print("✗ Softmax verification failed!")
        return False


if __name__ == "__main__":
    verify_softmax()

