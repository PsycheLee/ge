/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */
#include <cmath>
#include <fstream>
#include "graph/custom_op.h"
#include "acl/acl_rt.h"

using namespace ge;

// 从npubin文件加载二进制数据
std::vector<char> LoadNpubin(const std::string &filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    std::cerr << "[ERROR] Load npubin failed: " << filePath << std::endl;
    return {};
  }
  file.seekg(0, std::ios::end);
  const size_t size = file.tellg();
  file.seekg(0, std::ios::beg);

  if (size == 0) {
    std::cerr << "[ERROR] Npubin file is empty: " << filePath << std::endl;
    return {};
  }

  std::vector<char> buffer(size);
  file.read(buffer.data(), size);

  if (!file && !file.eof()) {
    std::cerr << "[ERROR] Read npubin failed: " << filePath << std::endl;
    return {};
  }
  return buffer;
}

// AscendC Kernel直调的Eager算子实现
class AddAscendC : public EagerExecuteOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    // 1. 加载AscendC编译后的npubin（需提前编译AddKernel为npubin）
    const char *bin_path = "./ascendc_kernel/add_kernel.npubin"; // 替换为实际npubin路径
    std::vector<char> bin_data = LoadNpubin(bin_path);
    if (bin_data.empty()) {
      return GRAPH_FAILED;
    }

    // 2. 加载二进制文件获取Kernel句柄
    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption load_opt;
    aclrtBinaryLoadOptions load_opts;

    load_opt.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    load_opt.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    load_opts.numOpt = 1;
    load_opts.options = &load_opt;

    aclError ret = aclrtBinaryLoadFromData(bin_data.data(), bin_data.size(), &load_opts, &bin_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] aclrtBinaryLoadFromData failed, ret=" << ret << std::endl;
      return GRAPH_FAILED;
    }

    ret = aclrtBinaryGetFunction(bin_handle, "AddKernel", &func_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] aclrtBinaryGetFunction failed, ret=" << ret << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 3. 获取输入/输出Tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    if (input_x == nullptr || input_y == nullptr) {
      std::cerr << "[ERROR] Get input tensor failed" << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 4. 申请输出Tensor内存
    const gert::StorageShape &output_shape = input_x->GetShape();
    size_t tensor_size = input_x->GetSize();
    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type, tensor_size);
    if (output_z == nullptr) {
      std::cerr << "[ERROR] Malloc output tensor failed" << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 5. 计算Grid/Block维度
    const int32_t BLOCK_SIZE = 1024;
    int64_t n_elements = input_x->GetShapeSize();
    int32_t grid_x = std::ceil(static_cast<double>(n_elements) / BLOCK_SIZE);
    int32_t grid_y = 1;
    int32_t grid_z = 1;
    uint32_t block_num = grid_x * grid_y * grid_z;

    // 6. 构造Kernel入参（严格匹配AscendC Kernel签名）
    struct __attribute__((packed)) KernelArgs {
        void *sync_block_lock __attribute__((aligned(8)));
        void *workspace_addr __attribute__((aligned(8)));
        const void *x_ptr __attribute__((aligned(8)));   // 自定义入参1: x指针
        const void *y_ptr __attribute__((aligned(8)));   // 自定义入参2: y指针
        void *z_ptr __attribute__((aligned(8)));         // 自定义入参3: z指针
        uint32_t n_elements __attribute__((aligned(4))); // 自定义入参4: 元素总数
        uint32_t block_size __attribute__((aligned(4))); // 自定义入参5: 单block大小
        int32_t grid_x __attribute__((aligned(4)));      // grid维度
        int32_t grid_y __attribute__((aligned(4)));
        int32_t grid_z __attribute__((aligned(4)));
    } args = {
        nullptr, nullptr,
        input_x->GetAddr(), input_y->GetAddr(), output_z->GetAddr(),
        static_cast<uint32_t>(n_elements), BLOCK_SIZE,
        grid_x, grid_y, grid_z
    };

    // 7. 获取Stream并启动Kernel
    void *stream = ctx->GetStream();
    ret = aclrtLaunchKernelWithHostArgs(
        func_handle, block_num, stream, nullptr,
        &args, sizeof(args), nullptr, 0
    );
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] Launch kernel failed, ret=" << ret << std::endl;
      aclrtBinaryUnLoad(bin_handle);
      return GRAPH_FAILED;
    }

    // 8. 卸载二进制文件
    ret = aclrtBinaryUnLoad(bin_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << "[ERROR] aclrtBinaryUnLoad failed, ret=" << ret << std::endl;
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }
};

// 注册GE Eager算子（Key需与TF算子名一致）
REG_AUTO_MAPPING_OP(AddAscendC);
