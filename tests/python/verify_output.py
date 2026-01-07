#!/usr/bin/env python3
"""
验证 C++ 运行时输出与 Python 参考实现的一致性
"""

import os
import sys
import json
import argparse
import numpy as np

# 添加 python 目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))


def verify_matmul_output(cpp_output_file: str, tolerance: float = 1e-2):
    """
    验证 MatMul 输出
    
    Args:
        cpp_output_file: C++ 程序输出的二进制文件
        tolerance: 容差
    """
    import torch
    
    # 加载 C++ 输出
    cpp_output = np.fromfile(cpp_output_file, dtype=np.float16)
    
    # 获取维度信息 (从文件名或 meta 文件)
    meta_file = cpp_output_file.replace('.bin', '.json')
    if os.path.exists(meta_file):
        with open(meta_file, 'r') as f:
            meta = json.load(f)
        M, N, K = meta['M'], meta['N'], meta['K']
    else:
        # 假设是方阵
        size = int(np.sqrt(len(cpp_output)))
        M = N = K = size
    
    cpp_output = cpp_output.reshape(M, N)
    
    # 生成相同的输入 (使用固定种子)
    np.random.seed(42)
    A = np.random.randn(M, K).astype(np.float16)
    B = np.random.randn(K, N).astype(np.float16)
    
    # Python 参考计算
    A_torch = torch.from_numpy(A).cuda()
    B_torch = torch.from_numpy(B).cuda()
    C_ref = torch.matmul(A_torch.float(), B_torch.float()).half().cpu().numpy()
    
    # 比较
    max_diff = np.abs(cpp_output - C_ref).max()
    mean_diff = np.abs(cpp_output - C_ref).mean()
    
    print(f"MatMul Verification:")
    print(f"  Matrix size: {M} x {N} x {K}")
    print(f"  Max difference: {max_diff}")
    print(f"  Mean difference: {mean_diff}")
    
    if max_diff < tolerance:
        print("  ✓ PASSED")
        return True
    else:
        print("  ✗ FAILED")
        return False


def verify_softmax_output(cpp_output_file: str, tolerance: float = 1e-5):
    """
    验证 Softmax 输出
    """
    import torch
    
    cpp_output = np.fromfile(cpp_output_file, dtype=np.float32)
    
    meta_file = cpp_output_file.replace('.bin', '.json')
    if os.path.exists(meta_file):
        with open(meta_file, 'r') as f:
            meta = json.load(f)
        n_rows, n_cols = meta['n_rows'], meta['n_cols']
    else:
        # 假设是方阵
        size = int(np.sqrt(len(cpp_output)))
        n_rows = n_cols = size
    
    cpp_output = cpp_output.reshape(n_rows, n_cols)
    
    # 生成相同的输入
    np.random.seed(42)
    input_data = np.random.randn(n_rows, n_cols).astype(np.float32) * 10
    
    # Python 参考计算
    input_torch = torch.from_numpy(input_data).cuda()
    ref_output = torch.softmax(input_torch, dim=-1).cpu().numpy()
    
    # 比较
    max_diff = np.abs(cpp_output - ref_output).max()
    
    # 检查 softmax 属性
    row_sums = cpp_output.sum(axis=1)
    sum_error = np.abs(row_sums - 1.0).max()
    
    print(f"Softmax Verification:")
    print(f"  Shape: {n_rows} x {n_cols}")
    print(f"  Max difference: {max_diff}")
    print(f"  Max row sum error: {sum_error}")
    
    if max_diff < tolerance and sum_error < 1e-4:
        print("  ✓ PASSED")
        return True
    else:
        print("  ✗ FAILED")
        return False


def main():
    parser = argparse.ArgumentParser(description="Verify C++ outputs")
    parser.add_argument('--type', choices=['matmul', 'softmax'], required=True)
    parser.add_argument('--file', required=True, help='C++ output binary file')
    parser.add_argument('--tolerance', type=float, default=1e-2)
    
    args = parser.parse_args()
    
    if args.type == 'matmul':
        success = verify_matmul_output(args.file, args.tolerance)
    elif args.type == 'softmax':
        success = verify_softmax_output(args.file, args.tolerance)
    else:
        print(f"Unknown type: {args.type}")
        success = False
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

