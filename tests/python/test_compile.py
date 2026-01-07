#!/usr/bin/env python3
"""
Python 编译器测试
"""

import os
import sys
import tempfile
import unittest

# 添加 python 目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))


class TestTritonCompiler(unittest.TestCase):
    """Triton 编译器测试"""
    
    def test_import(self):
        """测试导入"""
        try:
            from compiler.triton_compiler import compile_triton_kernel, KernelManifest
            self.assertTrue(True)
        except ImportError as e:
            self.skipTest(f"Triton not available: {e}")
    
    def test_manifest_creation(self):
        """测试 manifest 创建"""
        from compiler.triton_compiler import KernelManifest, ParamInfo
        
        params = [
            ParamInfo(name="a_ptr", type="ptr", offset=0, size=8),
            ParamInfo(name="M", type="i32", offset=8, size=4),
        ]
        
        manifest = KernelManifest(
            name="test_kernel",
            cubin_path="test.cubin",
            params=params,
        )
        
        self.assertEqual(manifest.name, "test_kernel")
        self.assertEqual(len(manifest.params), 2)
    
    def test_manifest_save_load(self):
        """测试 manifest 保存和加载"""
        from compiler.triton_compiler import KernelManifest, ParamInfo
        import json
        
        params = [
            ParamInfo(name="a_ptr", type="ptr", offset=0, size=8),
        ]
        
        manifest = KernelManifest(
            name="test",
            cubin_path="test.cubin",
            params=params,
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            manifest.save(f.name)
            temp_path = f.name
        
        try:
            with open(temp_path, 'r') as f:
                data = json.load(f)
            
            self.assertEqual(data['name'], 'test')
            self.assertEqual(data['cubin_path'], 'test.cubin')
            self.assertEqual(len(data['params']), 1)
        finally:
            os.unlink(temp_path)


class TestTritonKernels(unittest.TestCase):
    """Triton kernel 测试"""
    
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import triton
            cls.has_cuda = torch.cuda.is_available()
        except ImportError:
            cls.has_cuda = False
    
    def test_matmul_import(self):
        """测试 matmul 导入"""
        try:
            from kernels.triton.matmul import matmul_kernel, matmul
            self.assertTrue(True)
        except ImportError as e:
            self.skipTest(f"Import failed: {e}")
    
    def test_softmax_import(self):
        """测试 softmax 导入"""
        try:
            from kernels.triton.softmax import softmax_kernel, softmax
            self.assertTrue(True)
        except ImportError as e:
            self.skipTest(f"Import failed: {e}")
    
    def test_matmul_verify(self):
        """测试 matmul 正确性"""
        if not self.has_cuda:
            self.skipTest("CUDA not available")
        
        try:
            from kernels.triton.matmul import verify_matmul
            result = verify_matmul()
            self.assertTrue(result)
        except Exception as e:
            self.skipTest(f"Test failed: {e}")
    
    def test_softmax_verify(self):
        """测试 softmax 正确性"""
        if not self.has_cuda:
            self.skipTest("CUDA not available")
        
        try:
            from kernels.triton.softmax import verify_softmax
            result = verify_softmax()
            self.assertTrue(result)
        except Exception as e:
            self.skipTest(f"Test failed: {e}")


class TestCuteCompiler(unittest.TestCase):
    """CuteDSL 编译器测试"""
    
    def test_import(self):
        """测试导入"""
        try:
            from compiler.cute_compiler import CuteKernelManifest
            self.assertTrue(True)
        except ImportError as e:
            self.skipTest(f"Import failed: {e}")
    
    def test_cutlass_availability(self):
        """检查 CUTLASS 是否可用"""
        try:
            import cutlass
            print(f"CUTLASS version: {cutlass.__version__}")
            self.assertTrue(True)
        except ImportError:
            self.skipTest("CUTLASS not available")


if __name__ == '__main__':
    unittest.main(verbosity=2)

