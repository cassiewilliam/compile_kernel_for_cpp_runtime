#!/bin/bash
# Run benchmarks

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_DIR/build"

echo "=========================================="
echo "Running Benchmarks"
echo "=========================================="

# 检查构建目录
if [ ! -d "$BUILD_DIR" ]; then
    echo "Build directory not found. Please run build.sh first."
    exit 1
fi

cd "$BUILD_DIR"

# 选择要运行的 benchmark
BENCHMARK=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --all)
            BENCHMARK="all"
            shift
            ;;
        --triton)
            BENCHMARK="triton"
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --all     Run all benchmarks"
            echo "  --triton  Run Triton-specific benchmarks"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# 默认运行所有
if [ -z "$BENCHMARK" ]; then
    BENCHMARK="all"
fi

case $BENCHMARK in
    all)
        if [ -f "benchmark_all" ]; then
            ./benchmark_all
        else
            echo "benchmark_all not found"
        fi
        ;;
    triton)
        if [ -f "benchmark_triton" ]; then
            ./benchmark_triton
        else
            echo "benchmark_triton not found"
        fi
        ;;
esac

echo ""
echo "=========================================="
echo "Benchmarks complete!"
echo "=========================================="

