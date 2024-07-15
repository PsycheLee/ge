/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_AICPU_BG_MEMCPY_H_
#define AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_AICPU_BG_MEMCPY_H_
#include "exe_graph/lowering/dev_mem_value_holder.h"
#include "exe_graph/lowering/value_holder.h"

namespace gert {
namespace bg {
std::vector<ValueHolderPtr> GetHostSummary(const std::vector<ValueHolderPtr> &device_summary);
std::vector<ValueHolderPtr> GetSummaryDataSizes(const std::vector<ValueHolderPtr> &summary);
std::vector<ValueHolderPtr> GetSummaryShapeSizes(const std::vector<ValueHolderPtr> &summary);
std::vector<ValueHolderPtr> GetOutputShapeFromHbmBuffer(const std::vector<ValueHolderPtr> &summary,
                                                        const std::vector<DevMemValueHolderPtr> &shape_buffer);
}  // namespace bg
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_GRAPH_BUILDER_AICPU_BG_MEMCPY_H_
