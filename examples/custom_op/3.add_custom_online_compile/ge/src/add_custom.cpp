/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include "acl/acl.h"
// 使用aclrtc接口需要包含的头文件
#include "acl/acl_rt_compile.h"

#define CHECK_ACL(x)                                                                  \
  do {                                                                                \
    aclError __ret = x;                                                               \
    if (__ret != ACL_ERROR_NONE) {                                                    \
      std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << __ret << std::endl; \
    }                                                                                 \
  } while (0);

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
int main(int argc, char *argv[]) {
  // ----------------------------------------------------- aclrtc part
  // -----------------------------------------------------
  const std::string src_file_path = "../add_custom.asc";
  const auto src_vec = LoadFromFile(src_file_path);
  if (src_vec.empty()) {
    std::cerr << __FILE__ << ":" << __LINE__ << " fail to load from " << src_file_path << std::endl;
  }
  std::cout << __FILE__ << ":" << __LINE__ << " source file loaded, size: " << src_vec.size() << std::endl;
  // aclrtc流程，src为用户Device侧源码，通过aclrtcCreateProg来创建编译程序
  aclrtcProg prog;
  CHECK_ACL(aclrtcCreateProg(&prog, src_vec.data(), "add_custom", 0, nullptr, nullptr));

  // aclrtc流程，传入毕昇编译器的编译选项，调用aclrtcCompileProg进行编译
  const char *options[] = {
      "--npu-arch=dav-2201",
  };
  int numOptions = sizeof(options) / sizeof(options[0]);
  CHECK_ACL(aclrtcCompileProg(prog, numOptions, options));

  // aclrtc流程，获取Device侧二进制内容和大小
  size_t binDataSizeRet;
  CHECK_ACL(aclrtcGetBinDataSize(prog, &binDataSizeRet));
  std::vector<char> deviceELF(binDataSizeRet);
  CHECK_ACL(aclrtcGetBinData(prog, deviceELF.data()));

  const char *funcName = "add_custom";
  // ----------------------------------------------------- aclrt part
  // -----------------------------------------------------
  uint32_t blockDim = 8;
  size_t inputByteSize = 8 * 1024 * sizeof(uint32_t);
  size_t outputByteSize = 8 * 1024 * sizeof(uint32_t);
  CHECK_ACL(aclInit(nullptr));
  int32_t deviceId = 0;
  CHECK_ACL(aclrtSetDevice(deviceId));
  aclrtStream stream = nullptr;
  CHECK_ACL(aclrtCreateStream(&stream));

  uint8_t *xHost, *yHost, *zHost;
  uint8_t *xDevice, *yDevice, *zDevice;
  CHECK_ACL(aclrtMallocHost((void **)(&xHost), inputByteSize));
  CHECK_ACL(aclrtMallocHost((void **)(&yHost), inputByteSize));
  CHECK_ACL(aclrtMallocHost((void **)(&zHost), outputByteSize));
  CHECK_ACL(aclrtMalloc((void **)&xDevice, inputByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void **)&yDevice, inputByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMalloc((void **)&zDevice, outputByteSize, ACL_MEM_MALLOC_HUGE_FIRST));
  CHECK_ACL(aclrtMemcpy(xDevice, inputByteSize, xHost, inputByteSize, ACL_MEMCPY_HOST_TO_DEVICE));
  CHECK_ACL(aclrtMemcpy(yDevice, inputByteSize, yHost, inputByteSize, ACL_MEMCPY_HOST_TO_DEVICE));

  aclrtBinHandle binHandle = nullptr;
  aclrtBinaryLoadOptions loadOption;
  loadOption.numOpt = 1;
  aclrtBinaryLoadOption option;
  option.type = ACL_RT_BINARY_LOAD_OPT_LAZY_MAGIC;
  option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;  // 设置magic值，表示算子在Vector Core上执行
  loadOption.options = &option;
  CHECK_ACL(aclrtBinaryLoadFromData(deviceELF.data(), binDataSizeRet, &loadOption, &binHandle));
  aclrtFuncHandle funcHandle = nullptr;

  CHECK_ACL(aclrtBinaryGetFunction(binHandle, funcName, &funcHandle));

  aclrtArgsHandle argsHandle = nullptr;
  aclrtParamHandle paramHandle = nullptr;
  CHECK_ACL(aclrtKernelArgsInit(funcHandle, &argsHandle));
  CHECK_ACL(aclrtKernelArgsAppend(argsHandle, (void **)&xDevice, sizeof(uintptr_t), &paramHandle));
  CHECK_ACL(aclrtKernelArgsAppend(argsHandle, (void **)&yDevice, sizeof(uintptr_t), &paramHandle));
  CHECK_ACL(aclrtKernelArgsAppend(argsHandle, (void **)&zDevice, sizeof(uintptr_t), &paramHandle));
  CHECK_ACL(aclrtKernelArgsFinalize(argsHandle));
  // 核函数入口
  CHECK_ACL(aclrtLaunchKernelWithConfig(funcHandle, blockDim, stream, nullptr, argsHandle, nullptr));

  CHECK_ACL(aclrtSynchronizeStream(stream));
  CHECK_ACL(aclrtMemcpy(zHost, outputByteSize, zDevice, outputByteSize, ACL_MEMCPY_DEVICE_TO_HOST));

  // 获取日志大小并得到日志字符串
  size_t logSize;
  CHECK_ACL(aclrtcGetCompileLogSize(prog, &logSize));
  char *log = (char *)malloc(logSize);
  CHECK_ACL(aclrtcGetCompileLog(prog, log));
  // 将日志字符串存到文件中

  std::cout << log << std::endl;
  std::cout << "already write to compile.log!" << std::endl;

  CHECK_ACL(aclrtBinaryUnLoad(binHandle));
  CHECK_ACL(aclrtFree(xDevice));
  CHECK_ACL(aclrtFree(yDevice));
  CHECK_ACL(aclrtFree(zDevice));
  CHECK_ACL(aclrtFreeHost(xHost));
  CHECK_ACL(aclrtFreeHost(yHost));
  CHECK_ACL(aclrtFreeHost(zHost));
  CHECK_ACL(aclrtDestroyStream(stream));
  CHECK_ACL(aclrtResetDevice(deviceId));
  CHECK_ACL(aclFinalize());

  // 编译和运行均已结束，销毁程序
  CHECK_ACL(aclrtcDestroyProg(&prog));

  return 0;
}
