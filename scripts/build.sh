#!/bin/bash
# Build script for Kernel Runtime

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# 默认值
BUILD_TYPE="Release"
CUDA_ARCH="80"
BUILD_TESTS="ON"
BUILD_BENCHMARKS="ON"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --no-tests)
            BUILD_TESTS="OFF"
            shift
            ;;
        --no-benchmarks)
            BUILD_BENCHMARKS="OFF"
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --debug          Build in debug mode"
            echo "  --arch <arch>    CUDA architecture (default: 80)"
            echo "  --no-tests       Don't build tests"
            echo "  --no-benchmarks  Don't build benchmarks"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "Building Kernel Runtime"
echo "=========================================="
echo "Build type: $BUILD_TYPE"
echo "CUDA arch: $CUDA_ARCH"
echo "Build tests: $BUILD_TESTS"
echo "Build benchmarks: $BUILD_BENCHMARKS"
echo ""

# 创建构建目录
BUILD_DIR="$PROJECT_DIR/build"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# 运行 CMake
cmake "$PROJECT_DIR" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCUDA_ARCH="$CUDA_ARCH" \
    -DBUILD_TESTS="$BUILD_TESTS" \
    -DBUILD_BENCHMARKS="$BUILD_BENCHMARKS"

# 构建
cmake --build . -j$(nproc)

echo ""
echo "=========================================="
echo "Build complete!"
echo "=========================================="
echo "Binaries are in: $BUILD_DIR"

