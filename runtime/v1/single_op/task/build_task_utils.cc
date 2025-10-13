/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "single_op/task/build_task_utils.h"

#include "runtime/rt.h"
#include "graph/load/model_manager/model_utils.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/utils/type_utils.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/types.h"
#include "graph/utils/op_type_utils.h"
#include "lib_qos_manager.h"

namespace ge {
std::vector<std::vector<void *>> BuildTaskUtils::GetAddresses(const OpDescPtr &op_desc,
                                                              const SingleOpModelParam &param,
                                                              const bool keep_workspace) {
  std::vector<std::vector<void *>> ret;
  ret.emplace_back(ModelUtils::GetInputDataAddrs(param.runtime_param, op_desc));
  ret.emplace_back(ModelUtils::GetOutputDataAddrs(param.runtime_param, op_desc));
  if (keep_workspace) {
    ret.emplace_back(ModelUtils::GetWorkspaceDataAddrs(param.runtime_param, op_desc));
  }
  return ret;
}

std::vector<void *> BuildTaskUtils::JoinAddresses(const std::vector<std::vector<void *>> &addresses) {
  std::vector<void *> ret;
  for (auto &address : addresses) {
    (void)ret.insert(ret.cend(), address.cbegin(), address.cend());
  }
  return ret;
}

std::vector<void *> BuildTaskUtils::GetKernelArgs(const OpDescPtr &op_desc,
                                                  const SingleOpModelParam &param) {
  const auto addresses = GetAddresses(op_desc, param);
  return JoinAddresses(addresses);
}

std::string BuildTaskUtils::InnerGetTaskInfo(const OpDescPtr &op_desc,
                                             const std::vector<const void *> &input_addrs,
                                             const std::vector<const void *> &output_addrs) {
  std::stringstream ss;
  if (op_desc != nullptr) {
    const auto op_type = op_desc->GetType();
    if ((op_type == ge::NETOUTPUT) || OpTypeUtils::IsDataNode(op_type)) {
      return ss.str();
    }
    // Conv2D IN[DT_FLOAT16 NC1HWC0[256, 128, 7, 7, 16],DT_FLOAT16 FRACTAL_Z[128, 32, 16, 16]]
    // OUT[DT_FLOAT16 NC1HWC0[256, 32, 7, 7, 16]]
    ss << op_type << " IN[";
    for (size_t idx = 0U; idx < op_desc->GetAllInputsSize(); idx++) {
      const GeTensorDescPtr &input = op_desc->MutableInputDesc(static_cast<uint32_t>(idx));
      if (input == nullptr) {
        continue;
      }
      ss << TypeUtils::DataTypeToSerialString(input->GetDataType()) << " ";
      ss << TypeUtils::FormatToSerialString(input->GetFormat());
      ss << VectorToString(input->GetShape().GetDims()) << " ";
      if (idx < input_addrs.size()) {
        ss << input_addrs[idx];
      }
      if (idx < (op_desc->GetInputsSize() - 1U)) {
        ss << ",";
      }
    }
    ss << "] OUT[";

    for (size_t idx = 0U; idx < op_desc->GetOutputsSize(); idx++) {
      const GeTensorDescPtr &output = op_desc->MutableOutputDesc(static_cast<uint32_t>(idx));
      ss << TypeUtils::DataTypeToSerialString(output->GetDataType()) << " ";
      const Format out_format = output->GetFormat();
      const GeShape &out_shape = output->GetShape();
      const auto &dims = out_shape.GetDims();
      ss << TypeUtils::FormatToSerialString(out_format);
      ss << VectorToString(dims) << " ";
      if (idx < output_addrs.size()) {
        ss << output_addrs[idx];
      }
      if (idx < (op_desc->GetOutputsSize() - 1U)) {
        ss << ",";
      }
    }
    ss << "]\n";
  }
  return ss.str();
}

std::string BuildTaskUtils::GetTaskInfo(const OpDescPtr &op_desc) {
  const std::vector<const void *> input_addrs;
  const std::vector<const void *> output_addrs;
  return InnerGetTaskInfo(op_desc, input_addrs, output_addrs);
}

std::string BuildTaskUtils::GetTaskInfo(const OpDescPtr &op_desc,
                                        const std::vector<DataBuffer> &inputs,
                                        const std::vector<DataBuffer> &outputs) {
  std::vector<const void *> input_addrs;
  std::vector<const void *> output_addrs;
  GE_CHECK_NOTNULL_EXEC(op_desc, return "");
  if (op_desc->GetAllInputsSize() == inputs.size()) {
    for (size_t i = 0U; i < inputs.size(); ++i) {
      input_addrs.push_back(inputs[i].data);
    }
  }
  if (op_desc->GetOutputsSize() == outputs.size()) {
    for (size_t i = 0U; i < outputs.size(); ++i) {
      output_addrs.push_back(outputs[i].data);
    }
  }
  return InnerGetTaskInfo(op_desc, input_addrs, output_addrs);
}

std::string BuildTaskUtils::GetTaskInfo(const hybrid::TaskContext &task_context) {
  auto &node_item = task_context.GetNodeItem();
  const auto op_desc = node_item.GetOpDesc();
  GE_CHECK_NOTNULL_EXEC(op_desc, return "");
  std::vector<const void *> input_addrs;
  std::vector<const void *> output_addrs;
  if (op_desc->GetAllInputsSize() == static_cast<uint32_t>(task_context.NumInputs())) {
    for (size_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
      input_addrs.push_back(task_context.GetInput(static_cast<int32_t>(i))->GetData());
    }
  }
  if (op_desc->GetOutputsSize() == static_cast<uint32_t>(task_context.NumOutputs())) {
    for (size_t i = 0U; i < op_desc->GetOutputsSize(); ++i) {
      output_addrs.push_back(task_context.GetOutput(static_cast<int32_t>(i))->GetData());
    }
  }
  return InnerGetTaskInfo(op_desc, input_addrs, output_addrs);
}

Status BuildTaskUtils::SetQosCfg(const OpDescPtr &op_desc, rtTaskCfgInfo_t &cfg) {
  GE_CHECK_NOTNULL(op_desc);
  bool qos_is_enable = false;
  QosErrorCode qos_ret = RT_GET_QOS_ENABLE_STATUS(&qos_is_enable);
  if ((qos_ret == QosErrorCode::QOS_SUCCESS) && qos_is_enable) {
    QosConfig info = {};
    int32_t device_id = 0;
    GE_CHK_RT_RET(rtGetDevice(&device_id));
    uint32_t parallel_group_id = static_cast<uint32_t>(QosStreamGroupId::STREAM_DEFAULT_GROUP_ID);
    (void)AttrUtils::GetInt(op_desc, ATTR_NAME_PARALLEL_GROUP_ID, parallel_group_id);
    bool reserved = false;
    qos_ret = RT_IS_PAR_GID_RESERVED(parallel_group_id, &reserved);
    GE_ASSERT_TRUE(((qos_ret == QosErrorCode::QOS_SUCCESS) || (qos_ret == QosErrorCode::QOS_NULL_FUNC)),
                   "Single op task parse gid reserved failed, ret=%d", static_cast<int32_t>(qos_ret));
    if (reserved) {
      const std::string reason = "Single op task parallel group id must not be reserved, opname:" + op_desc->GetName() +
                                 ", group id=" + std::to_string(parallel_group_id);
      REPORT_PREDEFINED_ERR_MSG("E14002", std::vector<const char_t *>({"attribute", "reason"}),
                                std::vector<const char_t *>({ATTR_NAME_PARALLEL_GROUP_ID.c_str(), reason.c_str()}));
      GELOGE(INTERNAL_ERROR,
             "Single op task parallel group id must not be reserved, group id:0x%x, deviceid:%d, opname:%s",
             parallel_group_id, device_id, op_desc->GetName().c_str());
      return FAILED;
    }
    qos_ret = RT_GET_QOS_CONFIG(parallel_group_id, device_id, &info);
    if ((qos_ret != QosErrorCode::QOS_SUCCESS) && (qos_ret != QosErrorCode::QOS_NULL_FUNC)) {
      REPORT_INNER_ERR_MSG("E19999", "Call rtGetQosConfig fail, group id:0x%x, deviceid:%d, ret:%d", parallel_group_id,
                         device_id, static_cast<int32_t>(qos_ret));
      GELOGE(INTERNAL_ERROR, "Call rtGetQosConfig fail, group id:0x%x, deviceid:%d, ret:%d",
             parallel_group_id, device_id, static_cast<int32_t>(qos_ret));
      return FAILED;
    }
    cfg.qos = static_cast<uint8_t>(info.qos);
    cfg.partId = static_cast<uint8_t>(info.mpamId);
    GELOGI("Single op set qoscfg, opname:%s, group id:0x%x, qos:%u, mpamid:%u",
           op_desc->GetName().c_str(), parallel_group_id, info.qos, info.mpamId);
  }

  return SUCCESS;
}
}  // namespace ge
