/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "matmul_api_call.h"

#include <sstream>
#include "ascir_ops.h"
#include "common/ge_common/debug/log.h"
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

Status MatmulApiCall::GenerateFuncDefinition(const TPipe &tpipe, const Tiler &tiler, std::stringstream &ss) const {
  (void)tpipe;
  (void)tiler;
  (void)ss;
  return ge::SUCCESS;
}

Status MatmulApiCall::GenerateMacro(std::string &result) const {
  stringstream ss;
  ss << (HasRelu() ? "#define IS_ENABLE_RELU true" : "#define IS_ENABLE_RELU false") << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

static ApiCallRegister<MatmulApiCall> register_matmul_api_call("MatmulApiCall");
}  // namespace codegen