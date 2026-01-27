/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/
#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_GENERATOR_H_

#include "common/om2/codegen/om2_code_printer.h"
#include "common/model/ge_model.h"
#include "common/helper/om2/om2_utils.h"
#include "common/om2/codegen/task_code_generator/task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "graph/op_desc.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/tensor_utils.h"
#include "proto/task.pb.h"


namespace ge {
struct Om2RuntimeParam {
  uint32_t stream_num = 0U;
  uint32_t notify_num = 0U;
  uint32_t event_num = 0U;
  uint32_t label_num = 0U;
  uint32_t kernel_bin_num = 0U;
};
struct Om2CodegenContext {
  ge::GeModelPtr ge_model;
  Om2RuntimeParam runtime_param;
  std::string runtime_ws_dir;
  std::vector<TaskCodeGeneratorPtr> task_code_generator_list;
  std::unordered_map<std::string, uint32_t> func_handle_indices;
};
class FileGenerator {
 public:
  void Init(Om2CodegenContext &context, Om2CodePrinter &code_printer) {
    context_ = &context;
    code_printer_ = &code_printer;
  }
  virtual ~FileGenerator() = default;
  Status Generate() {
    GE_ASSERT_SUCCESS(GenTaskCode());
    GenHeader();
    GE_ASSERT_SUCCESS(GenBody());
    return SUCCESS;
  }

 protected:
  virtual void AddLine(const std::string &content) = 0;
  virtual void GenHeader() {}
  virtual Status GenBody() {
    return SUCCESS;
  }
  virtual Status GenTaskCode() {
    return SUCCESS;
  }
 protected:
  Om2CodegenContext *context_;
  Om2CodePrinter *code_printer_;
};
} // namspace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_GENERATOR_H_