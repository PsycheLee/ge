/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/


#ifndef AUTOFUSE_AUTOFUSER_H
#define AUTOFUSE_AUTOFUSER_H

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "ascir.h"
#include "common/autofuse_base_type.h"
#include "autofuse_frame/autofuse_frames.h"

namespace ge {
struct AutofuserOptions {
  AutoFuseFwkType fwk_type = AutoFuseFwkType::kGe;
};

class Autofuser {
 public:
  // 调用侧是非const类型
  explicit Autofuser(AutofuserOptions &options, CounterPtr counter = nullptr);
  explicit Autofuser(const AutofuserOptions &options) = delete;
  Autofuser() = delete;
  ge::Status Fuse(const ge::ComputeGraphPtr &graph) const;
  ge::Status FuseLite(const ge::ComputeGraphPtr &graph) const;

 private:
  AutofuserOptions options_;
  CounterPtr counter_ = nullptr;
};

class DefaultCounter : public Counter {
public:
  DefaultCounter() = default;
  ~DefaultCounter() override = default;
  int64_t NextId() override { return id_++;};
private:
  int64_t id_ = 0;
};
}  // namespace ge

#endif  // AUTOFUSE_AUTOFUSER_H
