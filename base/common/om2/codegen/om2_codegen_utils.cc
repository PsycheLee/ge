/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <regex>
#include "om2_codegen_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/om2/codegen/om2_codegen_types.h"
#include "graph/utils/op_type_utils.h"
#include "graph/op_desc.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/taskdown_common.h"
#include "graph/debug/ge_op_types.h"


namespace ge {
namespace {
const std::regex kOpNameInvalidRegex("[./]");
}
std::string Om2CodegenUtils::GetKernelNameWithExtension(const std::string &kernel_name) {
  const auto pos = kernel_name.find("__kernel");
  if (pos != std::string::npos) {
    return kernel_name.substr(0, pos) + ".o";
  }
  return kernel_name + ".o";
}

std::string Om2CodegenUtils::GetOpName(const OpDescPtr &op_desc) {
  std::string origin_op_name = op_desc->GetName();
  return std::regex_replace(origin_op_name, kOpNameInvalidRegex, "_");
}

ge::Status Om2CodegenUtils::GetMagic(const OpDescPtr &op_desc, std::string &magic) {
  std::string json_string;
  GE_IF_BOOL_EXEC(AttrUtils::GetStr(op_desc, TVM_ATTR_NAME_MAGIC, json_string),
                  GELOGI("Get json_string of tvm_magic from op_desc."));
  static const std::unordered_map<std::string, std::string> rt_to_acl_magic = {
      {"RT_DEV_BINARY_MAGIC_ELF", "ACL_RT_BINARY_MAGIC_ELF_AICORE"},
      {"RT_DEV_BINARY_MAGIC_ELF_AIVEC", "ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE"},
      {"RT_DEV_BINARY_MAGIC_ELF_AICUBE", "ACL_RT_BINARY_MAGIC_ELF_CUBE_CORE"},
  };
  if (json_string == "RT_DEV_BINARY_MAGIC_ELF_AICPU" || json_string == "RT_DEV_BINARY_MAGIC_ELF" ||
      json_string == "RT_DEV_BINARY_MAGIC_ELF_AIVEC" || json_string == "RT_DEV_BINARY_MAGIC_ELF_AICUBE") {
    magic =
        (rt_to_acl_magic.find(json_string) == rt_to_acl_magic.end()) ? json_string : rt_to_acl_magic.at(json_string);
  } else {
    GELOGE(PARAM_INVALID, "[Check][JsonStr]Attr:%s in op:%s(%s), value:%s check invalid", TVM_ATTR_NAME_MAGIC.c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str(), json_string.c_str());
    REPORT_INNER_ERR_MSG("E19999", "Attr:%s in op:%s(%s), value:%s check invalid", TVM_ATTR_NAME_MAGIC.c_str(),
                         op_desc->GetName().c_str(), op_desc->GetType().c_str(), json_string.c_str());
    return PARAM_INVALID;
  }

  return SUCCESS;
}

bool Om2CodegenUtils::IsSupportedTask(ModelTaskType model_task_type) {
  return model_task_type == ModelTaskType::MODEL_TASK_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_END_GRAPH ||
         model_task_type == ModelTaskType::MODEL_TASK_FUSION_START ||
         model_task_type == ModelTaskType::MODEL_TASK_FUSION_END;
}

bool Om2CodegenUtils::RequireBinaryKernel(ModelTaskType model_task_type) {
  return model_task_type == ModelTaskType::MODEL_TASK_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL;
}

bool Om2CodegenUtils::RequireArgsTable(ModelTaskType model_task_type) {
  return model_task_type == ModelTaskType::MODEL_TASK_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL;
}

bool Om2CodegenUtils::IsAllKernel(const ModelTaskType task_type) {
  return (task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL) ||
         (task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL);
}

bool Om2CodegenUtils::IsAICoreKernel(const ge::ccKernelType kernel_type) {
  static std::set<ge::ccKernelType> aicore_kernel_type{ge::ccKernelType::TE, ge::ccKernelType::MIX_AICORE,
                                                       ge::ccKernelType::MIX_VECTOR_CORE};
  return aicore_kernel_type.count(kernel_type) > 0UL;
}

bool Om2CodegenUtils::IsSuppoprtAddrRefreshable(const uint64_t mem_type) {
  return (mem_type == static_cast<uint64_t>(MemoryAppType::kMemoryTypeFeatureMap)) ||
         (mem_type == static_cast<uint64_t>(MemoryAppType::kMemoryTypeModelIo));
}

bool Om2CodegenUtils::IsUnsupportedNodeType(const std::string &type) {
  return ((type == VARIABLE) || (type == CONSTANTOP) || (type == CONSTPLACEHOLDER) || (type == QUEUE_DATA));
}
}