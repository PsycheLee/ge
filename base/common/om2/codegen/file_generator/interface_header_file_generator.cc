/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "interface_header_file_generator.h"


namespace ge {
namespace {
Status GetModelInputNumber(const GeModelPtr &ge_model, size_t &input_num) {
  auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  uint32_t input_count = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (OpTypeUtils::IsDataNode(op_desc->GetType())) {
      input_count++;
    }
  }
  input_num = input_count;
  return ge::GRAPH_SUCCESS;
}

Status GetModelOutputNumber(const GeModelPtr &ge_model, size_t &output_num) {
  auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  uint32_t output_count = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (OpTypeUtils::IsGraphOutputNode(op_desc->GetType())) { // 当前考虑静态，模型中只有一个NETOUTPUT
      output_count += op_desc->GetAllInputsSize();
    }
  }
  output_num = output_count;
  return ge::GRAPH_SUCCESS;
}
}
void InterfaceHeaderFileGenerator::AddLine(const std::string &content) {
  code_printer_->AddLine(GeneratedFileIndex::kInterfaceHeaderFile, content);
}

void InterfaceHeaderFileGenerator::GenHeader() {
  std::string content = R"(#include <iostream>
#include <cstddef>
#include <ctime>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "securec.h"
#include "acl/acl.h"
#include "acl/acl_base.h"
#include "ge/ge_api.h"
)";
  AddLine(content);
}

Status InterfaceHeaderFileGenerator::GenBody() {
  GenMacros();
  AddLine("namespace om2 {");
  GE_ASSERT_SUCCESS(GenOm2CommonPart());
  GenOm2ModelClass();
  AddLine("} // namespace om2");
  GenCTypeApi();
  return SUCCESS;
}

void InterfaceHeaderFileGenerator::GenMacros() {
  std::string macros = R"(#define OM2_CHK_STATUS(expr, ...)            \
do {                                       \
  const aclError _chk_status = (expr);     \
  if (_chk_status != ACL_SUCCESS) {        \
    return _chk_status;                    \
  }                                        \
} while (false)

#define OM2_CHK_NOTNULL(ptr, ...)            \
do {                                       \
  if ((ptr) == nullptr) {                  \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define OM2_CHK_TRUE(expr, ...)              \
do {                                       \
  if (!(expr)) {                           \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define GET_TENSOR_ADDR(mem_ptr, offset)   \
(reinterpret_cast<void *>(                 \
  reinterpret_cast<uintptr_t>(mem_ptr) +   \
  static_cast<uintptr_t>(offset)))

#define OM2_MAKE_GUARD(var, callback) const ::om2::ScopeGuard const_guard_##var(callback)
)";
  AddLine(macros);
}

Status InterfaceHeaderFileGenerator::GenOm2CommonPart() {
  size_t input_num = 0U;
  GE_ASSERT_SUCCESS(GetModelInputNumber(context_->ge_model, input_num));
  size_t output_num = 0U;
  GE_ASSERT_SUCCESS(GetModelOutputNumber(context_->ge_model, output_num));
  std::string content = R"(constexpr int32_t INPUT_NUM = )" + std::to_string(input_num) + R"(;
constexpr int32_t OUTPUT_NUM = )" + std::to_string(output_num) + R"(;
typedef void *Om2ModelHandle;
typedef void *GeTensorHandle;

struct BinDataInfo {
  const void *data;
  size_t size;
};

class ScopeGuard {
 public:
  // Noncopyable
  ScopeGuard(const ScopeGuard &) = delete;
  ScopeGuard &operator=(const ScopeGuard &) = delete;

  explicit ScopeGuard(const std::function<void()> &on_exit_scope)
      : on_exit_scope_(on_exit_scope) {}

  ~ScopeGuard() {
    if (on_exit_scope_) {
      try {
        on_exit_scope_();
      } catch (std::bad_function_call &) {
      } catch (...) {
      }
    }
  }

 private:
  std::function<void()> on_exit_scope_;
};)";
  AddLine(content);
  return SUCCESS;
}

void InterfaceHeaderFileGenerator::GenOm2ModelClass() {
  AddLine(R"(
class Om2Model {
 public:
  Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void *host_weight_mem_ptr);
  ~Om2Model();
  aclError InitResources();
  aclError RegisterKernels();
  aclError Load();
  aclError Run(size_t input_count, void **input_data, size_t output_count, void **output_data);
  aclError RunAsync(aclrtStream &exe_stream, size_t input_count, void **input_data, size_t output_count, void **output_data);
  aclError ReleaseResources();
 private:
  void *host_weight_mem_ptr_;
  aclmdlRI model_handle_;)");
  if (context_->runtime_param.kernel_bin_num > 0U) {
    AddLine("  std::vector<aclrtBinHandle> bin_handles_;");
    AddLine("  std::vector<aclrtFuncHandle> func_handles_;");
  }
  if (context_->runtime_param.stream_num > 0U) {
    AddLine("  std::vector<aclrtStream> stream_list_;");
  }
  if (context_->runtime_param.notify_num > 0U) {
    AddLine("  std::vector<aclrtNotify> notify_list_;");
  }
  if (context_->runtime_param.event_num > 0U) {
    AddLine("  std::vector<aclrtEvent> event_list_;");
  }
  if (context_->runtime_param.label_num > 0U) {
    AddLine("  std::vector<aclrtLabel> label_list_;");
    AddLine("  aclrtLabelList aclrt_label_list_;");
  }
  AddLine(R"(void *total_dev_mem_ptr_;
  void *total_weight_mem_ptr_;
  bool is_stream_list_bind_;
  std::unordered_map<std::string, BinDataInfo> bin_info_map_;
};)");
}

void InterfaceHeaderFileGenerator::GenCTypeApi() {
  std::string ctype_api = R"(#ifdef __cplusplus
extern "C" {
#endif

aclError Om2ModelCreate(om2::Om2ModelHandle* model_handle, const char** bin_files, const void ** bin_data, size_t *bin_size, int bin_num, void *host_weight_mem_ptr);
aclError Om2ModelRunAsync(om2::Om2ModelHandle* h, aclrtStream stream, int input_count, om2::GeTensorHandle *input_data, int output_count, om2::GeTensorHandle *output_data);
aclError Om2ModelRun(om2::Om2ModelHandle* h, int input_count, om2::GeTensorHandle *input_data, int output_count, om2::GeTensorHandle *output_data);
aclError Om2ModelDestroy(om2::Om2ModelHandle* h);

#ifdef __cplusplus
}
#endif
)";
  AddLine(ctype_api);
}

REGISTER_FILE_CODE_GENERATOR(kInterfaceHeaderFile, InterfaceHeaderFileGenerator);
} // namespace ge