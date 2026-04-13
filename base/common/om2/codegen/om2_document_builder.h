/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_DOCUMENT_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_DOCUMENT_BUILDER_H_

#include <map>
#include <unordered_map>

#include "common/model/ge_model.h"
#include "common/om2/codegen/handler/task_code_handler_factory.h"
#include "common/om2/codegen/om2_codegen_types.h"

namespace ge {
class Om2DocumentBuilder {
 public:
  static Status CreateTaskCodeHandlers(const GeModelPtr &model, AstBuildContext &ast,
                                       std::vector<TaskCodeHandlerPtr> &task_generators, Om2Document &doc);
  Status Build(const GeModelPtr &model, const std::vector<TaskCodeHandlerPtr> &task_generators, Om2Document &doc,
               Om2ConstMetas &const_metas);

 private:
  Status BuildOpDescLookup(const GeModelPtr &model);
  Status BuildOpInputEdges(const GeModelPtr &model);
  Status BuildModelInfo(const GeModelPtr &model, Om2Document &doc);
  Status BuildRuntimeResource(const GeModelPtr &model, Om2Document &doc);
  Status BuildModelIo(const GeModelPtr &model, Om2Document &doc);
  Status BuildConstInputs(const GeModelPtr &model, const std::vector<TaskCodeHandlerPtr> &task_generators,
                          Om2Document &doc, Om2ConstMetas &const_metas);
  Status BuildFileConstInputs(const GeModelPtr &model, Om2Document &doc, Om2ConstMetas &const_metas);
  Status BuildKernelRegistry(const GeModelPtr &model, const std::vector<TaskCodeHandlerPtr> &task_generators,
                             Om2Document &doc);
  Status BuildTaskSemantics(const GeModelPtr &model, const std::vector<TaskCodeHandlerPtr> &task_generators,
                            Om2Document &doc);
  Status AggregateArgsTable(const std::vector<TaskCodeHandlerPtr> &task_generators, Om2Document &doc);
  Status BuildHostArgsOffsets(const std::multimap<uint64_t, uint64_t> &io_addr_offset_map, Om2Document &doc) const;
  Status CollectConstInputsFromOp(const OpDescPtr &op_desc, Om2Document &doc, Om2ConstMetas &const_metas);
  Status UpdateStreamFlag(const GeModelPtr &model, Om2Document &doc);
  Status InitStreamActive(const OpDescPtr &op_desc, std::set<uint32_t> &active_stream_indication);
  Status InitStreamSwitch(const OpDescPtr &op_desc, std::set<uint32_t> &active_stream_indication);

  std::unordered_map<int64_t, OpDescPtr> op_desc_by_index_;
  std::unordered_map<int64_t, OpInputEdges> op_id_to_input_edges_;
  std::unordered_map<int64_t, std::string> weight_offset_to_varname_;
  std::unordered_map<int64_t, std::string> fileconst_output_offset_to_varname_;
  std::unordered_map<uint32_t, uint32_t> op_index_to_count_map_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_DOCUMENT_BUILDER_H_
