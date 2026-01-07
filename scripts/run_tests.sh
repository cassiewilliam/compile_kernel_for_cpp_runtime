#!/bin/bash
# Run all tests

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_DIR/build"

echo "=========================================="
echo "Running Tests"
echo "=========================================="

# 检查构建目录
if [ ! -d "$BUILD_DIR" ]; then
    echo "Build directory not found. Please run build.sh first."
    exit 1
fi

# 运行 Python 测试
echo ""
echo "--- Python Tests ---"
cd "$PROJECT_DIR"
python3 -m pytest tests/python/ -v || true

# 运行 C++ 测试
echo ""
echo "--- C++ Tests ---"
cd "$BUILD_DIR"

if [ -f "test_kernel_loader" ]; then
    echo "Running test_kernel_loader..."
    ./test_kernel_loader || true
fi

if [ -f "test_matmul" ]; then
    echo "Running test_matmul..."
    ./test_matmul || true
fi

if [ -f "test_softmax" ]; then
    echo "Running test_softmax..."
    ./test_softmax || true
fi

if [ -f "test_integration" ]; then
    echo "Running test_integration..."
    ./test_integration || true
fi

echo ""
echo "=========================================="
echo "Tests complete!"
echo "=========================================="

