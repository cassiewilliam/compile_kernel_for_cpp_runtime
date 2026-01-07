#!/bin/bash
# Compile all kernels

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# 默认值
OUTPUT_DIR="$PROJECT_DIR/compiled_kernels"
ARCH=""

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --arch)
            ARCH="$2"
            shift 2
            ;;
        --triton-only)
            TRITON_ONLY="1"
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --output <dir>   Output directory (default: compiled_kernels/)"
            echo "  --arch <arch>    Target GPU architecture (auto-detect if not specified)"
            echo "  --triton-only    Only compile Triton kernels"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "Compiling Kernels"
echo "=========================================="
echo "Output: $OUTPUT_DIR"
if [ -n "$ARCH" ]; then
    echo "Target arch: sm_$ARCH"
else
    echo "Target arch: auto-detect"
fi
echo ""

# 切换到 python 目录
cd "$PROJECT_DIR/python"

# 构建命令
CMD="python3 compile_all.py --output $OUTPUT_DIR"
if [ -n "$ARCH" ]; then
    CMD="$CMD --arch $ARCH"
fi
if [ -n "$TRITON_ONLY" ]; then
    CMD="$CMD --triton-only"
fi

# 运行编译
$CMD

echo ""
echo "=========================================="
echo "Kernel compilation complete!"
echo "=========================================="

