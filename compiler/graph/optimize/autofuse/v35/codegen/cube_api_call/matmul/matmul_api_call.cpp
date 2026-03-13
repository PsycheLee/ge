/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "matmul_api_call.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call/utils/api_call_factory.h"

namespace codegen {
using namespace std;
using namespace ge::ops;
using namespace ge::ascir_op;
using namespace ascgen_utils;

Status MatmulApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_ASSERT_SUCCESS(ascgen_utils::ParseMatmulAttr(node, mm_attr_data_));
  return ge::SUCCESS;
}

bool MatmulApiCall::HasRelu() const {
  return mm_attr_data_.has_relu != 0;
}

Status MatmulApiCall::PreProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                 const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                 std::string &result) const {
  (void)tpipe;
  (void)current_axis;
  (void)outputs;
  (void)result;
  return ge::SUCCESS;
}

Status MatmulApiCall::GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, std::stringstream &ss) const {
  (void)tpipe;
  (void)tiler;
  (void)ss;
  return ge::SUCCESS;
}

Status MatmulApiCall::PostProcess(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                  const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                  std::string &result) const {
  (void)tpipe;
  (void)current_axis;
  (void)outputs;
  (void)result;
  return ge::SUCCESS;
}

Status MatmulApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               std::string &result) const {
  (void)tpipe;
  (void)current_axis;
  (void)result;
  return ge::SUCCESS;
}

Status MatmulApiCall::GenerateMacro(std::string &result) const {
  stringstream ss;

  // 后面抽取专用基类, 此处先覆盖下
  Tiler tiler;
  TPipe t_pipe("tpipe", tiler);
  GE_ASSERT_SUCCESS(PreProcess(t_pipe, {}, {}, result));
  GE_ASSERT_SUCCESS(GenerateFuncDefinition(t_pipe, tiler, ss));
  GE_ASSERT_SUCCESS(Generate(t_pipe, {}, result));
  GE_ASSERT_SUCCESS(PostProcess(t_pipe, {}, {}, result));
  return ge::SUCCESS;
}

static ApiCallRegister<MatmulApiCall> register_matmul_api_call("MatmulApiCall");
}  // namespace codegen

// 增量覆盖率测试代码 - 测试目标: autofuse_framework
// 添加时间: 2026-03-13
// 说明: 此代码用于测试增量覆盖率脚本,位于未被已有测试覆盖的分支
// 注意: 此代码在正常情况下不会被执行,仅用于验证增量覆盖率检测
namespace incremental_coverage_untested {
    // autofuse_framework 模块未覆盖测试函数 - 此函数不会被任何代码调用
    __attribute__((unused)) static void Unused_AutofuseFramework_TestFunction() {
        // 此条件永假,确保代码不被执行
        volatile uint32_t marker = 0;
        if (marker == 0xDEADBEEFU && marker > 0xFFFFFFFFU) {
            marker++;
        }
    }

    // autofuse_framework 模块未覆盖的变量 - 仅用于标记
    static volatile int g_untested_autofuse_framework_var = 0;
}
