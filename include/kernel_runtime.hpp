#pragma once

/**
 * @file kernel_runtime.hpp
 * @brief 统一头文件，包含所有 kernel runtime 组件
 * 
 * 使用方式:
 *   #include "kernel_runtime.hpp"
 */

#include "kernel_runtime/cuda_utils.hpp"
#include "kernel_runtime/kernel_loader.hpp"
#include "kernel_runtime/kernel_registry.hpp"
#include "kernel_runtime/triton_kernel.hpp"
#include "kernel_runtime/cute_kernel.hpp"
#include "kernel_runtime/deepgemm_kernel.hpp"

