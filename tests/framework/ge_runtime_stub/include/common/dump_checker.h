/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_INCLUDE_COMMON_DUMP_CHECKER_H_
#define AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_INCLUDE_COMMON_DUMP_CHECKER_H_
#include <string>
#include <set>
#include <sstream>
#include <iostream>
#include <cstdlib>
#include "proto/op_mapping.pb.h"
#include "inc/framework/common/debug/ge_log.h"
#include "common/checker.h"

using namespace std;

namespace ge {

class DumpChecker {
 public:
  static DumpChecker *GetInstance() {
    static DumpChecker global_dump_checker;
    return &global_dump_checker;
  }
  /**
   * 解析、校验、保存OpMappingInfo
   * @param dump_info
   * @return
   */
  ge::Status LoadOpMappingInfo(const void *dump_info, uint32_t length) {
    GE_ASSERT_NOTNULL(dump_info);
    const char_t * opMappingInfoStr = static_cast<const char_t *>(dump_info);
    const std::string protoInfo(opMappingInfoStr, static_cast<uint64_t>(length));
    GE_ASSERT_TRUE(opMappingInfo_.ParseFromString(protoInfo));

    GELOGI("LoadOpMappingInfo success.");
    return ge::SUCCESS;
  }

  uint32_t GetOpMappingInfoTaskSize() {
    return opMappingInfo_.task_size();
  }

 private:
  toolkit::aicpu::dump::OpMappingInfo opMappingInfo_;
};

}  // namespace gert
#endif  // AIR_CXX_TESTS_FRAMEWORK_GE_RUNTIME_STUB_INCLUDE_COMMON_DUMP_CHECKER_H_
