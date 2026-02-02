/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stub_utils.h"
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <string>

namespace att {

namespace {

// 获取stub源文件的完整路径
std::string GetStubSrcPath(const std::string& src_name) {
#ifdef TOP_DIR
  return std::string(TOP_DIR) + "/tests/autofuse/ut/att/utils/stub/" + src_name;
#else
  // 如果TOP_DIR宏未定义，尝试相对路径
  return "../../../ut/att/utils/stub/" + src_name;
#endif
}

}  // namespace

bool StubUtils::CreateSecureCStub() {
  std::string src_path = GetStubSrcPath("securec.h.src");
  std::string cmd = "cp " + src_path + " ./securec.h -f";
  return std::system(cmd.c_str()) == 0;
}

bool StubUtils::CreateDlogPubStub() {
  std::string src_path = GetStubSrcPath("dlog_pub.h.src");
  std::string cmd = "cp " + src_path + " ./dlog_pub.h -f";
  return std::system(cmd.c_str()) == 0;
}

bool StubUtils::CreateErrMgrStub() {
  std::string src_path = GetStubSrcPath("err_mgr.h.src");
  std::string cmd = "cp " + src_path + " ./err_mgr.h -f";
  return std::system(cmd.c_str()) == 0;
}

bool StubUtils::CreateGeErrorCodesStub() {
  std::string src_path = GetStubSrcPath("ge_error_codes.h.src");
  std::string cmd = "cp " + src_path + " ./ge_error_codes.h -f";
  return std::system(cmd.c_str()) == 0;
}

bool StubUtils::CreateCANNStubHeaders() {
  bool success = true;
  success &= CreateSecureCStub();
  success &= CreateDlogPubStub();
  success &= CreateErrMgrStub();
  success &= CreateGeErrorCodesStub();

  if (!success) {
    std::cerr << "Failed to create one or more CANN stub headers" << std::endl;
  }

  return success;
}

}  // namespace att
