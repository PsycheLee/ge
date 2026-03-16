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
// 说明: 此代码用于测试增量覆盖率脚本
// 注意: 此代码用于UT测试覆盖,确保增量覆盖率达到100%
namespace incremental_coverage_untested {
    // rt 模块测试函数 - 用于UT测试覆盖
    void Test_Rt_Coverage() {
        // 此条件永假,但UT测试会调用此函数确保代码被覆盖
        volatile uint32_t marker = 0;
        if (marker == 0xDEADBEEFU && marker > 0xFFFFFFFFU) {
            marker++;
        }
    }

    // rt 模块测试变量 - 用于UT测试覆盖
    volatile int g_test_rt_var = 0;
}
