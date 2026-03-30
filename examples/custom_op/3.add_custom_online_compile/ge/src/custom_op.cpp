/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <fstream>
#include <iostream>
#include "graph/custom_op.h"
#include "acl/acl_rt.h"
// 使用aclrtc接口需要包含的头文件
#include "acl/acl_rt_compile.h"

using namespace ge;

#define CHECK_ACL(x)                                                                  \
  do {                                                                                \
    aclError __ret = x;                                                               \
    if (__ret != ACL_ERROR_NONE) {                                                    \
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
    }                                                                                 \
  } while (0);

/*
 *
 * @brief 从二进制文件（npubin）中读取数据
 * @param [in] filePath: file path
 * @return 装有二进制文件数据的 buffer
 */
std::vector<char> LoadFromFile(const std::string &filePath) {
  std::ifstream file(filePath, std::ios::binary);
  if (!file) {
    return {};
  }
  file.seekg(0, std::ios::end);
  const size_t size = file.tellg();
  file.seekg(0, std::ios::beg);

  if (size == 0) {
    return {};
  }

  std::vector<char> buffer(size);
  file.read(buffer.data(), size);

  if (!file && !file.eof()) {
    return {};
  }
  return buffer;
}
/*
AddCustom:用户的自定义 Triton 算子的实现类，重点实现 Execute 函数
主要流程：
1. 从 npubin 中获取 kernel 句柄
2. 构造 kernel args
  2.1 获取 input Tensor 相关
  2.2 申请 output 内存
  2.3 拼接 args 参数
3. 调用 acl 接口 launch kernel
*/
class AddCustom : public EagerExecuteOp, public CompilableOp, public PortableOp {
 public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Execute started, deviceELF_ size: " << deviceELF_.size() << std::endl;
    if (deviceELF_.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " deviceELF_ is empty " << std::endl;
      return GRAPH_FAILED;
    }
    // 从二进制数据中获取 Kernel 句柄
    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    aclrtBinaryLoadOption binary_load_option;
    aclrtBinaryLoadOptions binary_load_options;

    binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;

    binary_load_options.numOpt = 1;
    binary_load_options.options = &binary_load_option;

    aclError ret = ACL_ERROR_NONE;
    ret = aclrtBinaryLoadFromData(deviceELF_.data(), deviceELF_.size(), &binary_load_options, &bin_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError: " << ret << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " binary loaded successfully, size: " << deviceELF_.size() << std::endl;

    ret = aclrtBinaryGetFunction(bin_handle, "add_kernel", &func_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError: " << ret << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " function add_kernel obtained successfully" << std::endl;

    // 获取算子输入 Tensor
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    std::cout << __FILE__ << ":" << __LINE__ << " input tensors obtained, input_x addr: " << input_x->GetAddr()
              << ", input_y addr: " << input_y->GetAddr() << std::endl;

    // 申请输出内存
    const gert::StorageShape &output_shape = input_x->GetShape();
    size_t tensor_size = input_x->GetSize();
    DataType data_type = input_x->GetDataType();
    const gert::StorageFormat &format = input_x->GetFormat();
    gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);
    void *z_addr = output_z->GetAddr();
    std::cout << __FILE__ << ":" << __LINE__ << " output tensor allocated, addr: " << z_addr
              << ", tensor_size: " << tensor_size << std::endl;

    // 获取需处理的元素个数和 grid
    int64_t n_elements = input_x->GetShapeSize();
    std::cout << __FILE__ << ":" << __LINE__ << " n_elements: " << n_elements << std::endl;
    // 核函数实现中指定的一次性处理的数据块大小
    const int32_t BLOCK_SIZE_VALUE = 1024;
    // 向量加法按照1维网格的方式分块处理，因此需要计算grid_x的值，grid_y/grid_z默认为1
    int32_t grid_x = std::ceil(static_cast<double>(n_elements) / (BLOCK_SIZE_VALUE));
    int32_t grid_y = 1;
    int32_t grid_z = 1;
    int32_t block_num = grid_x * grid_y * grid_z;
    std::cout << __FILE__ << ":" << __LINE__ << " grid configuration: grid_x=" << grid_x
              << ", grid_y=" << grid_y << ", grid_z=" << grid_z << ", block_num=" << block_num << std::endl;

    // 拼装 args
    // args 的前3个参数和后3个参数是固定的，中间的是用户自定义的，要求是和核函数的签名里的变量顺序以及类型严格一致
    // 按照当前的样例中的 Kernel 实现，要求 AddCustom 的两个输入的shape必须相同，不支持BroadCast的方式，例如 Shape1 =
    // [2,3,4],Shape2=[4],这种就不支持
    struct __attribute__((packed)) {
      // void *ffts_addr __attribute__((aligned(8)));  // 注意：如果设备是A3，则需要加上这个参数
      void *sync_block_lock __attribute__((aligned(8)));
      void *workspace_addr __attribute__((aligned(8)));
      const void *arg0 __attribute__((aligned(8)));
      const void *arg1 __attribute__((aligned(8)));
      void *arg2 __attribute__((aligned(8)));
      int32_t arg3 __attribute__((aligned(4)));
      int32_t grid_x __attribute__((aligned(4)));
      int32_t grid_y __attribute__((aligned(4)));
      int32_t grid_z __attribute__((aligned(4)));
    } args = {
        // nullptr, // 如果设备是 A3 则需要传递这个参数
        nullptr, nullptr, input_x->GetAddr(), input_y->GetAddr(), z_addr, static_cast<int32_t>(n_elements), grid_x,
        grid_y,  grid_z,
    };
    // 获取 stream
    void *stream = ctx->GetStream();
    // launch Kernel
    // 函数原型：
    // aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle func_handle,
    //                                      uint32_t block_num,
    //                                      aclrtStream stream,
    //                                      aclrtLaunchKernelCfg *cfg,
    //                                      void *hostArgs,
    //                                      size_t size,
    //                                      aclrtPlaceHolderInfo *placeHolderArray,
    //                                      size_t placeHolderNum);
    // func_handle[in]:核函数句柄
    // block_num  [in]:指定核函数在几个核上运行
    // stream     [in]:任务 stream
    // cfg        [in]:任务下发的配置信息，不需要可填 nullptr
    // hostArgs   [in]:核函数参数地址
    // size       [in]:参数所占字节数大小
    // placeHolderArray[in]:占位数组
    // placeHolderNum[in]:占位数组的个数
    ret = aclrtLaunchKernelWithHostArgs(func_handle, static_cast<uint32_t>(block_num), stream, nullptr,
                                        static_cast<void *>(&args), sizeof(args), nullptr, 0);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError: " << ret << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " kernel launched successfully with block_num: " << block_num << std::endl;
    ret = aclrtBinaryUnLoad(bin_handle);
    if (ret != ACL_ERROR_NONE) {
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError: " << ret << std::endl;
      return GRAPH_FAILED;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " binary unloaded successfully" << std::endl;
    return GRAPH_SUCCESS;
  }
  graphStatus Compile(gert::OpCompileContext *ctx) override {
    (void)ctx;
    std::cout << __FILE__ << ":" << __LINE__ << " Compile started" << std::endl;
    aclrtcProg prog;
    const std::string src_file_path = "../add_custom.asc";
    const auto src_vec = LoadFromFile(src_file_path);
    if (src_vec.empty()) {
      std::cerr << __FILE__ << ":" << __LINE__ << " fail to load from " << src_file_path << std::endl;
    }
    std::cout << __FILE__ << ":" << __LINE__ << " source file loaded, size: " << src_vec.size() << std::endl;
    CHECK_ACL(aclrtcCreateProg(&prog, src_vec.data(), "add_custom", 0, nullptr, nullptr));
    std::cout << __FILE__ << ":" << __LINE__ << " aclrtcCreateProg succeeded" << std::endl;

    // aclrtc流程，传入毕昇编译器的编译选项，调用aclrtcCompileProg进行编译
    const char *options[] = {
        "--npu-arch=dav-2201",
    };
    int numOptions = sizeof(options) / sizeof(options[0]);
    CHECK_ACL(aclrtcCompileProg(prog, numOptions, options));
    std::cout << __FILE__ << ":" << __LINE__ << " aclrtcCompileProg succeeded" << std::endl;

    // aclrtc流程，获取Device侧二进制内容和大小
    size_t binDataSizeRet;
    CHECK_ACL(aclrtcGetBinDataSize(prog, &binDataSizeRet));
    std::cout << __FILE__ << ":" << __LINE__ << " binary data size: " << binDataSizeRet << std::endl;
    std::vector<uint8_t> deviceELF(binDataSizeRet);
    CHECK_ACL(aclrtcGetBinData(prog, reinterpret_cast<char *>(deviceELF.data())));
    deviceELF_ = std::move(deviceELF);
    std::cout << __FILE__ << ":" << __LINE__ << " deviceELF_ size: " << deviceELF_.size() << std::endl;
    aclrtcDestroyProg(&prog);
    std::cout << __FILE__ << ":" << __LINE__ << " Compile completed successfully" << std::endl;
    return GRAPH_SUCCESS;
  };

  graphStatus Serialize(std::vector<uint8_t> &buffer) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Serialize started, deviceELF_ size: " << deviceELF_.size() << std::endl;
    buffer = std::move(deviceELF_);
    std::cout << __FILE__ << ":" << __LINE__ << " Serialize completed, buffer size: " << buffer.size() << std::endl;
    return GRAPH_SUCCESS;
  }

  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override {
    std::cout << __FILE__ << ":" << __LINE__ << " Deserialize started, buffer size: " << buffer.size() << std::endl;
    deviceELF_ = std::move(buffer);
    std::cout << __FILE__ << ":" << __LINE__ << " Deserialize completed, deviceELF_ size: " << deviceELF_.size() << std::endl;
    return GRAPH_SUCCESS;
  }

 private:
  std::vector<uint8_t> deviceELF_;
};

REG_AUTO_MAPPING_OP(AddCustom);
