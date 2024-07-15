/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef DVPP_ENGINE_ASCEND310P_DVPP_INFO_STORE_310P_H_
#define DVPP_ENGINE_ASCEND310P_DVPP_INFO_STORE_310P_H_

#include "common/dvpp_info_store.h"

namespace dvpp {
class DvppInfoStore310P : public DvppInfoStore {
 public:
  /**
   * @brief current is do nothing
   * @param task task info
   * @return status whether success
   */
  DvppErrorCode LoadTask(ge::GETaskInfo& task) override;

  /**
   * @brief current is do nothing
   * @param task task info
   * @return status whether success
   */
  DvppErrorCode UnloadTask(ge::GETaskInfo& task) override;
}; // class DvppInfoStore310P
} // namespace dvpp

#endif // DVPP_ENGINE_ASCEND310P_DVPP_INFO_STORE_310P_H_