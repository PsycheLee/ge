/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_TEST_ENGINES_TEFUSION_UT_STUB_MMPA_MOCK_H_
#define AIR_TEST_ENGINES_TEFUSION_UT_STUB_MMPA_MOCK_H_

#include "../../depends/mmpa/src/mmpa_stub.h"
#include "../../depends/te_fusion/src/te_fusion_api.h"
#include <map>
#include <string>
#include <dlfcn.h>
#include <cstring>

namespace te {
namespace test {

class MockMmpa : public fe::MmpaStubApi {
 public:
  MockMmpa() = default;
  virtual ~MockMmpa() = default;

  void *DlSym(void *handle, const char *func_name) override {
    std::string key = func_name;
    auto iter = kDlsymFuncLibWsl.find(key);

    if (iter == kDlsymFuncLibWsl.end()) {
      return dlsym(handle, func_name);
    } else {
      if (strcmp(func_name, "TbeInitialize") == 0) {
        TeStub::GetInstance().tbe_initialize_ = dlsym(handle, func_name);
      }
      if (strcmp(func_name, "WaitAllFinished") == 0) {
        TeStub::GetInstance().wait_all_finished_ = dlsym(handle, func_name);
      }
      if (strcmp(func_name, "PreBuildTbeOp") == 0) {
        TeStub::GetInstance().real_prebuild_func_ = dlsym(handle, func_name);
      }
      if (strcmp(func_name, "TeFusion") == 0) {
        TeStub::GetInstance().te_fusion_ = dlsym(handle, func_name);
      }
      if (strcmp(func_name, "TeFusionV") == 0) {
        TeStub::GetInstance().te_fusion_v_ = dlsym(handle, func_name);
      }
      return iter->second;
    }
  }

 private:
  static const std::map<std::string, void*> kDlsymFuncLibWsl;
};

const std::map<std::string, void*> MockMmpa::kDlsymFuncLibWsl = {
    {"TbeFinalize", (void*)te::TbeFinalize},
    {"TbeInitialize", (void*)te::TbeInitialize},
    {"TeFusion", (void*)te::TeFusion},
    {"TeFusionV", (void*)te::TeFusionV},
    {"WaitAllFinished", (void*)te::WaitAllFinished},
};

}
}

#endif  // AIR_TEST_ENGINES_TEFUSION_UT_STUB_MMPA_MOCK_H_
