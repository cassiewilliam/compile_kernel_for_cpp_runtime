"""
Triton Flash Attention Kernel
内存高效的注意力机制实现

Reference: https://arxiv.org/abs/2205.14135
"""

import triton
import triton.language as tl
import torch
import math


@triton.jit
def flash_attention_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    """
    Flash Attention Forward Pass
    
    Q, K, V: (batch, heads, seq_len, head_dim)
    Out: (batch, heads, seq_len, head_dim)
    """
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    off_z = off_hz // H
    off_h = off_hz % H
    
    # 偏移到当前 batch 和 head
    q_offset = off_z * stride_qz + off_h * stride_qh
    k_offset = off_z * stride_kz + off_h * stride_kh
    v_offset = off_z * stride_vz + off_h * stride_vh
    o_offset = off_z * stride_oz + off_h * stride_oh
    
    # Q block 指针
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    
    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    
    # K, V block 指针
    offs_n = tl.arange(0, BLOCK_N)
    k_ptrs = K + k_offset + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kk
    v_ptrs = V + v_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
    
    # 初始化 m 和 l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    
    # 加载 Q block
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)
    
    # 遍历 K, V blocks
    for start_n in range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        
        # 加载 K block
        k = tl.load(k_ptrs, mask=(start_n + offs_n[None, :]) < N_CTX, other=0.0)
        
        # 计算 QK^T
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, k)
        qk *= sm_scale
        
        # 因果 mask (可选)
        # qk = tl.where(offs_m[:, None] >= (start_n + offs_n[None, :]), qk, float("-inf"))
        
        # Online softmax update
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(m_ij - m_new)
        l_new = alpha * l_i + beta * tl.sum(tl.exp(qk - m_ij[:, None]), axis=1)
        
        # 更新 accumulator
        p = tl.exp(qk - m_new[:, None])
        acc = acc * alpha[:, None]
        
        # 加载 V block
        v = tl.load(v_ptrs, mask=(start_n + offs_n[:, None]) < N_CTX, other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        
        # 更新 m, l
        m_i = m_new
        l_i = l_new
        
        # 移动 K, V 指针
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn
    
    # 最终归一化
    acc = acc / l_i[:, None]
    
    # 存储输出
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


@triton.jit
def flash_attention_causal_kernel(
    Q, K, V, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    """
    Flash Attention with Causal Masking
    """
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    off_z = off_hz // H
    off_h = off_hz % H
    
    q_offset = off_z * stride_qz + off_h * stride_qh
    k_offset = off_z * stride_kz + off_h * stride_kh
    v_offset = off_z * stride_vz + off_h * stride_vh
    o_offset = off_z * stride_oz + off_h * stride_oh
    
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    
    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    
    offs_n = tl.arange(0, BLOCK_N)
    k_ptrs = K + k_offset + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kk
    v_ptrs = V + v_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
    
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)
    
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)
    
    # 只遍历到当前位置 (causal)
    end_n = min((start_m + 1) * BLOCK_M, N_CTX)
    
    for start_n in range(0, end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        
        k = tl.load(k_ptrs, mask=(start_n + offs_n[None, :]) < N_CTX, other=0.0)
        
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, k)
        qk *= sm_scale
        
        # 应用因果 mask
        qk = tl.where(offs_m[:, None] >= (start_n + offs_n[None, :]), qk, float("-inf"))
        
        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(m_ij - m_new)
        l_new = alpha * l_i + beta * tl.sum(tl.exp(qk - m_ij[:, None]), axis=1)
        
        p = tl.exp(qk - m_new[:, None])
        acc = acc * alpha[:, None]
        
        v = tl.load(v_ptrs, mask=(start_n + offs_n[:, None]) < N_CTX, other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        
        m_i = m_new
        l_i = l_new
        
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn
    
    acc = acc / l_i[:, None]
    
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


# ============================================================================
# Python wrapper
# ============================================================================

def flash_attention(q, k, v, causal=False, sm_scale=None):
    """
    Flash Attention forward pass
    
    Args:
        q, k, v: (batch, heads, seq_len, head_dim)
        causal: whether to apply causal masking
        sm_scale: softmax scale, default to 1/sqrt(head_dim)
    
    Returns:
        out: (batch, heads, seq_len, head_dim)
    """
    assert q.shape == k.shape == v.shape
    assert q.is_cuda
    
    batch, heads, seq_len, head_dim = q.shape
    
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    
    o = torch.empty_like(q)
    
    BLOCK_M = 128
    BLOCK_N = 64
    
    grid = (triton.cdiv(seq_len, BLOCK_M), batch * heads)
    
    kernel = flash_attention_causal_kernel if causal else flash_attention_kernel
    
    kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        batch, heads, seq_len,
        sm_scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=head_dim,
        num_warps=4, num_stages=2,
    )
    
    return o


def verify_flash_attention():
    """验证 Flash Attention 正确性"""
    torch.manual_seed(0)
    
    batch, heads, seq_len, head_dim = 2, 8, 256, 64
    
    q = torch.randn((batch, heads, seq_len, head_dim), device='cuda', dtype=torch.float16)
    k = torch.randn((batch, heads, seq_len, head_dim), device='cuda', dtype=torch.float16)
    v = torch.randn((batch, heads, seq_len, head_dim), device='cuda', dtype=torch.float16)
    
    sm_scale = 1.0 / math.sqrt(head_dim)
    
    # Triton result
    triton_output = flash_attention(q, k, v, causal=False, sm_scale=sm_scale)
    
    # PyTorch reference (scaled dot-product attention)
    attn_weights = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
    attn_weights = torch.softmax(attn_weights, dim=-1)
    torch_output = torch.matmul(attn_weights, v)
    
    # Compare
    max_diff = (triton_output - torch_output).abs().max().item()
    print(f"Max difference: {max_diff}")
    
    if max_diff < 1e-2:
        print("✓ Flash Attention verification passed!")
        return True
    else:
        print("✗ Flash Attention verification failed!")
        return False


if __name__ == "__main__":
    verify_flash_attention()

