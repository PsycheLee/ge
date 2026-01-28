/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATT_STUB_UTILS_H
#define ATT_STUB_UTILS_H

#include <string>

namespace att {

class StubUtils {
 public:
  /**
   * @brief 创建必要的CANN stub头文件
   *
   * 某些场景下生成的tiling代码会包含CANN头文件（如securec.h, dlog_pub.h等），
   * 但这些头文件在测试环境中不可用。此函数创建stub版本的这些头文件，
   * 使得生成的tiling代码可以正常编译。
   *
   * @return true 如果所有stub文件创建成功，false 否则
   */
  static bool CreateCANNStubHeaders();

  /**
   * @brief 创建 securec.h stub文件
   * @return true 如果创建成功，false 否则
   */
  static bool CreateSecureCStub();

  /**
   * @brief 创建 dlog_pub.h stub文件
   * @return true 如果创建成功，false 否则
   */
  static bool CreateDlogPubStub();

  /**
   * @brief 创建 err_mgr.h stub文件
   * @return true 如果创建成功，false 否则
   */
  static bool CreateErrMgrStub();

  /**
   * @brief 创建 ge_error_codes.h stub文件
   * @return true 如果创建成功，false 否则
   */
  static bool CreateGeErrorCodesStub();
};

}  // namespace att

#endif  // ATT_STUB_UTILS_H
