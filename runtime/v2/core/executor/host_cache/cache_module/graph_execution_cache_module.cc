/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_execution_cache_module.h"
#include "exe_graph/runtime/kernel_context.h"
#include "exe_graph/runtime/tensor.h"
#include "common/checker.h"
#include "graph/def_types.h"
#include "framework/runtime/subscriber/global_tracer.h"
#include "framework/runtime/model_v2_executor.h"
namespace gert {
namespace {
constexpr size_t kArgCount = static_cast<size_t>(ExecuteArgIndex::kNum);
constexpr size_t kFreeExecutionDataCount = 1U;
std::string SerialShapesToString(const std::vector<Shape> &shapes) {
  std::stringstream iss;
  iss << '[';
  for (size_t shape_idx = 0U; shape_idx < shapes.size(); ++shape_idx) {
    iss << '[';
    auto shape = shapes[shape_idx];
    for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
      iss << shape.GetDim(i);
      if (i != shape.GetDimNum() - 1U) {
        iss << ',';
      }
    }
    iss << ']';
    if (shape_idx != shapes.size() - 1U) {
      iss << ',';
    }
  }
  iss << ']';
  return iss.str();
}
} // namespace

void GraphExecutionCacheModule::Initialize(CachedExecutionData **eds, size_t ed_num) {
  if (rcp_ == nullptr) {
    size_t cached_aging_depth = ed_num - kFreeExecutionDataCount;
    rcp_ = ge::CachePolicy::Create(ge::MatchPolicyType::MATCH_POLICY_FOR_EXACTLY_THE_SAME,
                                   ge::AgingPolicyType::AGING_POLICY_LRU_K, cached_aging_depth);
    GELOGD("Initialize GraphExecutionCacheModule.");
  }
  for (size_t i = 0U; i < ed_num; ++i) {
    free_eds_.push(eds[i]);
  }
}

void GraphExecutionCacheModule::Finalize() {
  rcp_.reset(nullptr);
  id_2_eds_.clear();
  while (!free_eds_.empty()) {
    free_eds_.pop();
  }
  GELOGD("Finalize GraphExecutionCacheModule.");
}
CachedExecutionData *GraphExecutionCacheModule::FindCache(const CachedExecutionData *ed) {
  auto cache_desc = std::make_shared<ge::RuntimeCacheDesc>();
  GE_ASSERT_NOTNULL(cache_desc);
  GE_ASSERT_SUCCESS(GetCurCacheDescFromExecutionData(ed, cache_desc));
  auto cache_item_id = rcp_->FindCache(cache_desc);
  LogCacheInfo(ed, cache_item_id);
  if (cache_item_id == ge::KInvalidCacheItemId) {
    return nullptr;
  }
  return (id_2_eds_.count(cache_item_id) > 0U) ? (id_2_eds_[cache_item_id]) : nullptr;
}
ge::Status GraphExecutionCacheModule::AddCache(CachedExecutionData *ed) {
  auto cache_desc = std::make_shared<ge::RuntimeCacheDesc>();
  GE_ASSERT_SUCCESS(GetCurCacheDescFromExecutionData(ed, cache_desc));
  auto cache_item_id = rcp_->AddCache(cache_desc);
  if (cache_item_id == ge::KInvalidCacheItemId) {
    free_eds_.front()->DoAging();
    return ge::FAILED;
  } else {
    if (id_2_eds_.emplace(cache_item_id, ed).second) {
      ed->cache_id = cache_item_id;
      free_eds_.pop();
      GE_ASSERT_SUCCESS(DoAging());
    }
    return ge::SUCCESS;
  }
}
ge::Status GraphExecutionCacheModule::DoAging() {
  auto cache_item_ids = rcp_->DoAging();
  GELOGD("[CACHE][AGING]aging id num = %zu.", cache_item_ids.size());
  for (const auto &cache_item_id : cache_item_ids) {
    GELOGD("[CACHE][AGING]aging id is [%lu].", cache_item_id);
    GE_ASSERT_TRUE(id_2_eds_.find(cache_item_id) != id_2_eds_.cend(), "[CACHE][AGING]aging id[%lu] is not cached.",
                   cache_item_id);
    id_2_eds_[cache_item_id]->DoAging();
    free_eds_.push(id_2_eds_[cache_item_id]);
    id_2_eds_.erase(cache_item_id);
  }
  return ge::SUCCESS;
}

ge::Status GraphExecutionCacheModule::GetShapesFromExecutionData(const CachedExecutionData *ed,
                                                                 std::vector<gert::Shape> &shapes) const {
  GE_ASSERT_NOTNULL(ed);
  auto input_values = ed->topo_ed.base_ed.input_values;
  GE_ASSERT_TRUE(ed->topo_ed.base_ed.input_num >= kArgCount);
  auto input_num = ed->topo_ed.base_ed.input_num - kArgCount;
  for (size_t input_idx = 0U; input_idx < input_num; ++input_idx) {
    auto tensor = reinterpret_cast<gert::Chain *>(input_values[input_idx])->GetPointer<gert::Tensor>();
    GE_ASSERT_NOTNULL(tensor);
    shapes.push_back(tensor->GetStorageShape());
  }
  return ge::SUCCESS;
}

ge::Status GraphExecutionCacheModule::GetCurCacheDescFromExecutionData(const CachedExecutionData *ed,
                                                                       RuntimeCacheDescPtr &cache_desc) const {
  std::vector<gert::Shape> shapes;
  GE_ASSERT_SUCCESS(GetShapesFromExecutionData(ed, shapes));
  cache_desc->SetShapes(shapes);
  return ge::SUCCESS;
}

CachedExecutionData *GraphExecutionCacheModule::GetFreeCachedExecutionData() {
  GE_ASSERT_TRUE(!free_eds_.empty(), "No free execution data left!");
  return free_eds_.front();
}

void GraphExecutionCacheModule::LogCacheInfo(const CachedExecutionData *ed, ge::CacheItemId cache_item_id) const {
  if (GlobalTracer::GetInstance()->GetEnableFlags() > 0U) {
    std::vector<gert::Shape> find_shapes;
    (void)GetShapesFromExecutionData(ed, find_shapes);
    auto shapes_str = SerialShapesToString(find_shapes);
    if (cache_item_id == ge::KInvalidCacheItemId) {
      GELOGI("[CACHE] not find cache item id is [-1], input shape is {%s}.", shapes_str.c_str());
    } else {
      GELOGI("[CACHE] find cache item id is [%lu], input shape is {%s}.", cache_item_id, shapes_str.c_str());
    }
  }
}
}  // namespace gert
