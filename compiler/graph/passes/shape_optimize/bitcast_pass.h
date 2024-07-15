/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_BITCAST_PASS_H_
#define GE_GRAPH_PASSES_BITCAST_PASS_H_

#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/types.h"
#include "external/graph/graph.h"
#include "graph/op_desc.h"
#include "graph/passes/base_pass.h"
#include "graph/passes/pass_utils.h"

namespace ge {
class BitcastPass : public BaseNodePass {
 public:
  Status Run(ge::NodePtr &node) override;
  typedef std::vector<int64_t> kVecInt64;

 private:
  Status CheckDstDataType(const OpDescPtr op_desc, ge::DataType &dst_data_type) const;
  Status CheckOutputShape(const OpDescPtr op_desc, const ge::DataType dst_data_type);
  Status CalcAndUpdateShape(BitcastPass::kVecInt64 &dim_vec, ge::DataType ori_data_type,
                            ge::DataType dst_data_type) const;
};
}  // namespace ge

#endif  // GE_GRAPH_PASSES_BITCAST_PASS_H_
