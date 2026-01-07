/**
 * @file test_kernel_loader.cpp
 * @brief Kernel Loader 单元测试
 */

#include <gtest/gtest.h>
#include "kernel_runtime.hpp"

using namespace kernel_runtime;

class KernelLoaderTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化 CUDA
        CUDA_CHECK(cudaSetDevice(0));
    }
    
    void TearDown() override {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

// 测试 CUDA 上下文初始化
TEST_F(KernelLoaderTest, CUDAContextInit) {
    auto& ctx = CUDAContext::instance();
    EXPECT_NE(ctx.get_context(), nullptr);
    EXPECT_GE(ctx.get_device_id(), 0);
}

// 测试设备信息获取
TEST_F(KernelLoaderTest, DeviceInfo) {
    auto info = get_device_info(0);
    
    EXPECT_FALSE(info.name.empty());
    EXPECT_GE(info.compute_capability_major, 5);  // 至少 Maxwell
    EXPECT_GT(info.total_memory, 0);
    EXPECT_GT(info.multiprocessor_count, 0);
    EXPECT_EQ(info.warp_size, 32);
    
    std::cout << "Device: " << info.name << std::endl;
    std::cout << "Compute Capability: " << info.compute_capability_major 
              << "." << info.compute_capability_minor << std::endl;
    std::cout << "Memory: " << (info.total_memory / 1024 / 1024) << " MB" << std::endl;
}

// 测试 SM 版本字符串
TEST_F(KernelLoaderTest, SMVersion) {
    auto sm = get_sm_version(0);
    EXPECT_TRUE(sm.find("sm_") == 0);
    std::cout << "SM Version: " << sm << std::endl;
}

// 测试 manifest 解析
TEST_F(KernelLoaderTest, ParseManifest) {
    // 创建临时 manifest
    const char* test_manifest = R"({
        "name": "test_kernel",
        "cubin_path": "test.cubin",
        "block_x": 128,
        "block_y": 1,
        "block_z": 1,
        "shared_memory": 0,
        "BLOCK_M": 64,
        "BLOCK_N": 64,
        "params": [
            {"name": "a_ptr", "type": "ptr", "offset": 0, "size": 8},
            {"name": "b_ptr", "type": "ptr", "offset": 8, "size": 8},
            {"name": "M", "type": "i32", "offset": 16, "size": 4}
        ]
    })";
    
    // 写入临时文件
    std::string temp_path = "/tmp/test_manifest.json";
    std::ofstream out(temp_path);
    out << test_manifest;
    out.close();
    
    // 解析
    auto meta = KernelLoader::parse_manifest(temp_path);
    
    EXPECT_EQ(meta.name, "test_kernel");
    EXPECT_EQ(meta.cubin_path, "test.cubin");
    EXPECT_EQ(meta.default_block_x, 128);
    EXPECT_EQ(meta.block_m, 64);
    EXPECT_EQ(meta.block_n, 64);
    EXPECT_EQ(meta.params.size(), 3);
    
    if (!meta.params.empty()) {
        EXPECT_EQ(meta.params[0].name, "a_ptr");
        EXPECT_EQ(meta.params[0].type, "ptr");
        EXPECT_EQ(meta.params[0].size, 8);
    }
    
    // 清理
    std::remove(temp_path.c_str());
}

// 测试 KernelArg variant
TEST_F(KernelLoaderTest, KernelArgVariant) {
    // 测试不同类型
    KernelArg ptr_arg = static_cast<void*>(nullptr);
    KernelArg int_arg = 42;
    KernelArg float_arg = 3.14f;
    KernelArg double_arg = 2.718;
    KernelArg ll_arg = 1234567890LL;
    
    EXPECT_TRUE(std::holds_alternative<void*>(ptr_arg));
    EXPECT_TRUE(std::holds_alternative<int>(int_arg));
    EXPECT_TRUE(std::holds_alternative<float>(float_arg));
    EXPECT_TRUE(std::holds_alternative<double>(double_arg));
    EXPECT_TRUE(std::holds_alternative<long long>(ll_arg));
    
    EXPECT_EQ(std::get<int>(int_arg), 42);
    EXPECT_FLOAT_EQ(std::get<float>(float_arg), 3.14f);
}

// 测试 LaunchConfig
TEST_F(KernelLoaderTest, LaunchConfig) {
    auto config = compute_launch_config(1000000, 256, 1024);
    
    EXPECT_EQ(config.block.x, 256);
    EXPECT_EQ(config.shared_memory, 1024);
    EXPECT_GT(config.grid.x, 0);
    
    // 验证 grid 大小计算
    int expected_blocks = (1000000 + 255) / 256;
    EXPECT_EQ(config.grid.x, static_cast<unsigned int>(expected_blocks));
}

// 测试 KernelMetadata 默认值
TEST_F(KernelLoaderTest, KernelMetadataDefaults) {
    KernelMetadata meta;
    
    EXPECT_EQ(meta.default_block_x, 256);
    EXPECT_EQ(meta.default_block_y, 1);
    EXPECT_EQ(meta.default_block_z, 1);
    EXPECT_EQ(meta.shared_memory, 0);
    EXPECT_EQ(meta.block_m, 128);
    EXPECT_EQ(meta.block_n, 128);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

