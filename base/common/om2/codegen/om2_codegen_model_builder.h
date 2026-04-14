/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_MODEL_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_MODEL_BUILDER_H_

#include <map>
#include <unordered_map>

#include "common/model/ge_model.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_codegen_types.h"

namespace ge {
class Om2CodegenModelBuilder {
 public:
<<<<<<< HEAD:base/common/om2/codegen/om2_codegen_model_builder.h
  static Status CreateTaskCodeBuilders(const GeModelPtr &model, AstBuildContext &ast,
                                       std::vector<TaskCodeBuilderPtr> &task_builders, Om2CodegenModel &codegen_model);
  Status Build(const GeModelPtr &model, const std::vector<TaskCodeBuilderPtr> &task_builders,
               Om2CodegenModel &codegen_model, Om2ConstMetas &const_metas);
=======
  static Status CreateTaskCodeHandlers(const GeModelPtr &model, AstBuildContext &ast,
                                       std::vector<TaskCodeHandlerPtr> &task_generators);
  Status Build(const GeModelPtr &model, const std::vector<TaskCodeHandlerPtr> &task_generators, Om2Document &doc,
               Om2ConstMetas &const_metas);
>>>>>>> parent of 05e81af2c... add control task for om2:base/common/om2/codegen/om2_document_builder.h

 private:
  Status BuildOpDescLookup(const GeModelPtr &model);
  Status BuildOpInputEdges(const GeModelPtr &model);
<<<<<<< HEAD:base/common/om2/codegen/om2_codegen_model_builder.h
  Status BuildModelInfo(const GeModelPtr &model, Om2CodegenModel &codegen_model);
  Status BuildRuntimeResource(const GeModelPtr &model, Om2CodegenModel &codegen_model);
  Status BuildModelIo(const GeModelPtr &model, Om2CodegenModel &codegen_model);
  Status BuildConstInputs(const GeModelPtr &model, const std::vector<TaskCodeBuilderPtr> &task_builders,
                          Om2CodegenModel &codegen_model, Om2ConstMetas &const_metas);
  Status BuildFileConstInputs(const GeModelPtr &model, Om2CodegenModel &codegen_model, Om2ConstMetas &const_metas);
  Status BuildKernelRegistry(const GeModelPtr &model, const std::vector<TaskCodeBuilderPtr> &task_builders,
                             Om2CodegenModel &codegen_model);
  Status BuildTaskSemantics(const GeModelPtr &model, const std::vector<TaskCodeBuilderPtr> &task_builders,
                            Om2CodegenModel &codegen_model);
  Status AggregateArgsTable(const std::vector<TaskCodeBuilderPtr> &task_builders, Om2CodegenModel &codegen_model);
  Status BuildHostArgsOffsets(const std::multimap<uint64_t, uint64_t> &io_addr_offset_map,
                              Om2CodegenModel &codegen_model) const;
  Status CollectConstInputsFromOp(const OpDescPtr &op_desc, Om2CodegenModel &codegen_model,
                                  Om2ConstMetas &const_metas);
  Status UpdateStreamFlag(const GeModelPtr &model, Om2CodegenModel &codegen_model);
  Status InitStreamActive(const OpDescPtr &op_desc, std::set<uint32_t> &active_stream_indication);
  Status InitStreamSwitch(const OpDescPtr &op_desc, std::set<uint32_t> &active_stream_indication);
=======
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
>>>>>>> parent of 05e81af2c... add control task for om2:base/common/om2/codegen/om2_document_builder.h

  std::unordered_map<int64_t, OpDescPtr> op_desc_by_index_;
  std::unordered_map<int64_t, OpInputEdges> op_id_to_input_edges_;
  std::unordered_map<int64_t, std::string> weight_offset_to_varname_;
  std::unordered_map<int64_t, std::string> fileconst_output_offset_to_varname_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_MODEL_BUILDER_H_
