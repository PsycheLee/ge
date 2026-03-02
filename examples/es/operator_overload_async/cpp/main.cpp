/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "src/es_showcase.h" // es构图方式
#include <iostream>
#include <map>
#include <functional>
#include <string>
#include "acl/acl.h"
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "utils.h"

int main(int argc, char **argv) {
  if (argc < 2) {
    es_showcase::MakeAddSubMulDivGraphByEsAndDump();
    return 0;
  }
  std::string command = argv[1];
  if (command == "run") {
    std::string io_mode = "nocopy";
    if (argc >= 3) {
      io_mode = argv[2];
    }
    if (io_mode == "copy") {
      es_showcase::SetRunIOMemcpyMode(es_showcase::IOMemcpyMode::kCopy);
    } else if (io_mode == "nocopy") {
      es_showcase::SetRunIOMemcpyMode(es_showcase::IOMemcpyMode::kNoCopy);
    } else {
      std::cerr << "错误: 未知运行模式 '" << io_mode << "'，可选: copy | nocopy\n";
      return -1;
    }
    std::cout << "运行模式: " << io_mode << std::endl;
    constexpr int32_t kDeviceId = 0;
    const std::string device_id = std::to_string(kDeviceId);
    std::map<ge::AscendString, ge::AscendString> config = {
      {"ge.exec.deviceId", ge::AscendString(device_id.c_str())},
      {"ge.graphRunMode", "0"}
    };
    auto ret = ge::GEInitialize(config);
    if (ret != ge::SUCCESS) {
      std::cerr << "GE 初始化失败\n";
      return -1;
    }
    const aclError acl_init_ret = aclInit(nullptr);
    if (acl_init_ret != ACL_SUCCESS) {
      std::cerr << "ACL 初始化失败, error=" << acl_init_ret << std::endl;
      (void)ge::GEFinalize();
      return -1;
    }
    const aclError set_device_ret = aclrtSetDevice(kDeviceId);
    if (set_device_ret != ACL_SUCCESS) {
      std::cerr << "aclrtSetDevice 失败, error=" << set_device_ret << std::endl;
      (void)aclFinalize();
      (void)ge::GEFinalize();
      return -1;
    }
    aclrtContext run_ctx = nullptr;
    const aclError get_ctx_ret = aclrtGetCurrentContext(&run_ctx);
    if (get_ctx_ret != ACL_SUCCESS || run_ctx == nullptr) {
      std::cerr << "aclrtGetCurrentContext 失败, error=" << get_ctx_ret << std::endl;
      (void)aclrtResetDevice(kDeviceId);
      (void)aclFinalize();
      (void)ge::GEFinalize();
      return -1;
    }
    es_showcase::SetRunAclContext(static_cast<void *>(run_ctx));
    int result = -1;
    if (es_showcase::MakeAddGraphByEsAndRun() == 0 && es_showcase::MakeAddSubMulDivGraphByEsAndRun() == 0 ) {
      result = 0;
    }
    if (ge::GEFinalize() != ge::SUCCESS) {
      std::cerr << "GE 反初始化失败\n";
      result = -1;
    }
    es_showcase::SetRunAclContext(nullptr);
    (void)aclrtResetDevice(kDeviceId);
    (void)aclFinalize();
    std::cout << "执行结束" << std::endl;
    return result;
  } else if (command == "dump") {
    es_showcase::MakeAddSubMulDivGraphByEsAndDump();
    return 0;
  } else {
    std::cout << "错误: 未知命令 '" << command << "'" << std::endl;
    return -1;
  }
}
