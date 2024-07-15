/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef SLICE_DATASLICE_DATA_SLICE_INFER_BASE_H_
#define SLICE_DATASLICE_DATA_SLICE_INFER_BASE_H_

#include <vector>
#include "external/graph/ge_error_codes.h"
#include "external/graph/operator.h"
#include "external/graph/types.h"
#include "external/ge/ge_api_types.h"
#include "graph/axis_type_info.h"
namespace ge {
using DataSliceType = std::vector<std::vector<std::vector<int64_t>>>;
class DataSliceInferBase {
 public:
  DataSliceInferBase() = default;
  virtual ~DataSliceInferBase() = default;
  virtual Status InferAxisSlice(ge::Operator &op, const AxisTypeInfo &slice_info,
    const DataSliceType &out_data_slice, DataSliceType &in_data_slice) = 0;
};
}
#endif // SLICE_DATASLICE_DATA_SLICE_INFER_BASE_H_
