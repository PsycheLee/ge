/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bg_rt_session.h"
#include "common/checker.h"
#include "exe_graph/lowering/frame_selector.h"
#include "framework/runtime/gert_const_types.h"

namespace gert {
namespace bg {
ValueHolderPtr GetRtSession(LoweringGlobalData &global_data) {
  return global_data.GetUniqueValueHolder(GetConstDataTypeStr(ConstDataType::kRtSession));
}

ValueHolderPtr GetSessionId(LoweringGlobalData &global_data) {
  auto outputs = FrameSelector::OnInitRoot([&global_data]() -> std::vector<ValueHolderPtr> {
    auto rt_session = bg::HolderOnInit(bg::GetRtSession(global_data));
    return {ValueHolder::CreateSingleDataOutput("GetSessionId", {rt_session})};
  });
  return outputs[0];
}
}  // namespace bg
}  // namespace gert

// 增量覆盖率测试代码 - 测试目标: rt
// 添加时间: 2026-03-13
// 说明: 此代码用于测试增量覆盖率脚本,位于未被已有测试覆盖的分支
// 注意: 此代码在正常情况下不会被执行,仅用于验证增量覆盖率检测
namespace incremental_coverage_untested {
    // rt 模块未覆盖测试函数 - 此函数不会被任何代码调用
    __attribute__((unused)) static void Unused_Rt_TestFunction() {
        // 此条件永假,确保代码不被执行
        volatile uint32_t marker = 0;
        if (marker == 0xDEADBEEFU && marker > 0xFFFFFFFFU) {
            marker++;
        }
    }

    // rt 模块未覆盖的变量 - 仅用于标记
    static volatile int g_untested_rt_var = 0;
}
