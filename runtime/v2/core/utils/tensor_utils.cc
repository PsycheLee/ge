/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "core/utils/tensor_utils.h"
#include "common/checker.h"
#include "graph/types.h"
#include "kernel/memory/block_alloc_type.h"
#include "kernel/memory/ti_block_allocator.h"

namespace gert {
ge::Status TensorUtils::CheckShapeByShapeRange(const Shape &shape, const ShapeRange &shape_range) {
  if (shape.IsScalar() || shape_range.GetMax().IsScalar() || shape_range.GetMin().IsScalar()) {
    GELOGD("Shape or shape range is empty, no need to check.");
    return ge::SUCCESS;
  }

  GE_ASSERT_TRUE((shape.GetDimNum() == shape_range.GetMax().GetDimNum()) &&
                     (shape.GetDimNum() == shape_range.GetMin().GetDimNum()),
                 "Shape size %zu is different from min shape size %zu or max shape size %zu", shape.GetDimNum(),
                 shape_range.GetMin().GetDimNum(), shape_range.GetMax().GetDimNum());
  for (size_t idx = 0UL; idx < shape.GetDimNum(); idx++) {
    const auto cur_dim = shape.GetDim(idx);
    if (cur_dim == ge::UNKNOWN_DIM) {
      GELOGD("[Check][InputShape]cur shape dim idx [%zu] is -1, no need to check.", idx);
      continue;
    }
    const auto lower_bound = shape_range.GetMin()[idx];
    const auto upper_bound =
        shape_range.GetMax()[idx] == ge::UNKNOWN_DIM ? std::numeric_limits<int64_t>::max() : shape_range.GetMax()[idx];
    if ((lower_bound == 1) && (upper_bound == std::numeric_limits<int64_t>::max())) {
      GELOGD("[Check][InputShape]All range does not check");
      continue;
    }
    GE_ASSERT_TRUE(lower_bound >= 0, "Lower bound is %ld", lower_bound);
    GE_ASSERT_TRUE(lower_bound <= upper_bound, "lower bound is %ld, upper bound is %ld", lower_bound, upper_bound);
    GE_ASSERT_TRUE((cur_dim <= upper_bound) && (cur_dim >= lower_bound),
                   "Cur dim is %ld, lower bound is %ld, upper bound is %ld", cur_dim, lower_bound, upper_bound);
  }
  return ge::SUCCESS;
}

GertTensorData TensorUtils::ToGertTensorData(memory::MultiStreamMemBlock *block, TensorPlacement placement,
                                             int64_t stream_id) {
  return GertTensorData{block->GetSize(), placement, stream_id, block};
}

ge::graphStatus HbmManager(void *block, TensorOperateType operate_type, void **out) {
  GE_ASSERT_NOTNULL(block);
  auto mem_block = reinterpret_cast<ge::MemBlock *>(block);
  if (operate_type == kGetTensorAddress) {
    GE_ASSERT_NOTNULL(out);
    *out = mem_block->GetAddr();
    return ge::GRAPH_SUCCESS;
  }
  if (operate_type == kFreeTensor) {
    mem_block->Free();
    return ge::GRAPH_SUCCESS;
  }
  if (operate_type == kPlusShareCount) {
    mem_block->AddCount();
    return ge::GRAPH_SUCCESS;
  }
  GELOGE(ge::PARAM_INVALID, "Unexpected operate type %d", static_cast<int32_t>(operate_type));
  return ge::PARAM_INVALID;
}

ge::graphStatus HostAddrManager(void *block, TensorOperateType operate_type, void **out) {
  if (block == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto host_mem = reinterpret_cast<memory::HostMem *>(block);
  if (operate_type == kGetTensorAddress) {
    GE_ASSERT_NOTNULL(out);
    *out = host_mem->GetAddr();
    return ge::GRAPH_SUCCESS;
  }
  if (operate_type == kFreeTensor) {
    if (host_mem->SubCount() == 0) {
      delete host_mem;
    }
    return ge::GRAPH_SUCCESS;
  }
  if (operate_type == kPlusShareCount) {
    host_mem->AddCount();
    return ge::GRAPH_SUCCESS;
  }

  return ge::GRAPH_FAILED;
}

TensorData TensorUtils::ToTensorData(ge::MemBlock *block, size_t tensor_size, TensorPlacement placement) {
  if (TensorPlacementUtils::IsOnDevice(placement)) {
    return TensorData{block, HbmManager, tensor_size, placement};
  }
  return TensorData{block, HostAddrManager, tensor_size, kOnHost};
}

void TensorUtils::ShareGtdToTd(GertTensorData &gtd, TensorData &td) {
  auto msb = reinterpret_cast<memory::MultiStreamMemBlock *>(gtd.GetGertMemBlock());
  if (msb == nullptr) {
    RefGtdToTd(gtd, td);
  } else {
    if (msb->GetAllocType().GetType() == memory::BlockAllocType::kOut) {
      auto mb = reinterpret_cast<memory::TiBlock *>(msb->GetMemBlock());
      td.ShareFrom(mb->GetTd());
    } else {
      msb->GetMemBlock()->AddCount();
      td = TensorUtils::ToTensorData(msb->GetMemBlock(), gtd.GetSize(), gtd.GetPlacement());
    }
  }
}
ge::graphStatus TensorUtils::ShareTdToGtd(const TensorData &td, GertAllocator &l2_allocator, GertTensorData &gtd) {
  if (td.manager_ == nullptr) {
    GE_ASSERT_SUCCESS(RefTdToGtd(td, l2_allocator.GetStreamId(), gtd));
    return ge::GRAPH_SUCCESS;
  }
  return l2_allocator.ShareFromTensorData(td, gtd);
}
}  // namespace gert
