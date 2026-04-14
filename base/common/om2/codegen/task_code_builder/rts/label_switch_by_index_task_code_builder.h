/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

<<<<<<< HEAD:base/common/om2/codegen/task_code_builder/rts/label_switch_by_index_task_code_builder.h
#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_RTS_LABEL_SWITCH_BY_INDEX_TASK_CODE_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_RTS_LABEL_SWITCH_BY_INDEX_TASK_CODE_BUILDER_H_
=======
#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_LABEL_SWITCH_BY_INDEX_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_LABEL_SWITCH_BY_INDEX_TASK_CODE_GENERATOR_H_
>>>>>>> parent of 05e81af2c... add control task for om2:base/common/om2/codegen/handler/task_code_handler/rts/label_switch_by_index_task_code_handler.h

#include "common/om2/codegen/task_code_builder/task_code_builder.h"

namespace ge {
class LabelSwitchByIndexTaskCodeBuilder : public TaskCodeBuilder {
 public:
<<<<<<< HEAD:base/common/om2/codegen/task_code_builder/rts/label_switch_by_index_task_code_builder.h
  using TaskCodeBuilder::TaskCodeBuilder;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderInitResource(std::vector<BodyItem> &items) override;
=======
  using TaskCodeHandler::TaskCodeHandler;
>>>>>>> parent of 05e81af2c... add control task for om2:base/common/om2/codegen/handler/task_code_handler/rts/label_switch_by_index_task_code_handler.h
  Status RenderDistribution(std::vector<BodyItem> &items) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
};
}  // namespace ge

<<<<<<< HEAD:base/common/om2/codegen/task_code_builder/rts/label_switch_by_index_task_code_builder.h
#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_RTS_LABEL_SWITCH_BY_INDEX_TASK_CODE_BUILDER_H_
=======
#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_LABEL_SWITCH_BY_INDEX_TASK_CODE_GENERATOR_H_
>>>>>>> parent of 05e81af2c... add control task for om2:base/common/om2/codegen/handler/task_code_handler/rts/label_switch_by_index_task_code_handler.h
