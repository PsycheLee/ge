/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SLICE_BY_AXIS_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SLICE_BY_AXIS_RESHARD_TASK_HANDLER_H_

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"

namespace ge {
namespace tp {
class SliceByAxisReshardTaskHandler : public DefaultReshardTaskHandler {
 public:
  static std::unique_ptr<SliceByAxisReshardTaskHandler> Create(const ReshardTaskContext &ctx);
 protected:
  Status CreateReshardOp(OpDescPtr &op_desc) override {
    return UNSUPPORTED;
  };
  Status AddConstantNodes(vector<NodePtr> &nodes) override;
  virtual void SetSlicedTensorDims(const std::vector<int64_t> &tensor_shape){};
  virtual Status GetSliceAxisId(const int64_t axis, int64_t &slice_axis_id) {
    return SUCCESS;
  };
  void SetSliceSizes(const std::vector<int64_t> &slice_sizes) {
    slice_sizes_ = slice_sizes;
  }
  const std::vector<int64_t> &GetSliceSizes() const {
    return slice_sizes_;
  }

 private:
  Status ParseTensorSlices();
  Status AddNodeForGetOffsets(NodePtr &out_node);
  Status GetOrCreateDeviceIdNode(NodePtr &out_node) const;
  static bool CanSliceOpBeUsed(const ReshardTaskContext &ctx);
  std::vector<std::vector<int32_t>> slice_indices_per_device_;
  std::vector<int64_t> slice_sizes_;
};

class SliceByAxisDynamicShapeReshardTaskHandler : public SliceByAxisReshardTaskHandler {
 protected:
  Status CreateReshardOp(OpDescPtr &op_desc) override;
  void SetSlicedTensorDims(const std::vector<int64_t> &tensor_shape) override;
  Status GetSliceAxisId(const int64_t axis, int64_t &slice_axis_id) override;

 private:
  bool IsSliceDim(const int64_t axis) const;
  std::vector<int64_t> GetSliceAxisShape(const std::vector<int64_t> &dims) const;
  std::vector<int64_t> slice_axes_;
};

class SliceByAxisStaticShapeReshardTaskHandler : public SliceByAxisReshardTaskHandler {
 protected:
  Status CreateReshardOp(OpDescPtr &op_desc) override;
  void SetSlicedTensorDims(const std::vector<int64_t> &tensor_shape) override;
  Status GetSliceAxisId(const int64_t axis, int64_t &slice_axis_id) override;
};
}  // namespace tp
}  // namespace ge

#endif // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SLICE_BY_AXIS_RESHARD_TASK_HANDLER_H_
