/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dvpp_builder_310p.h"
#include "common/dvpp_ops_lib.h"
#include "util/dvpp_constexpr.h"
#include "util/dvpp_define.h"
#include "util/dvpp_error_code.h"
#include "util/dvpp_log.h"
#include "util/util.h"

namespace dvpp {
using AttrValueMap = google::protobuf::Map<string, dvppops::AttrValue>;

DvppErrorCode DvppBuilder310P::BuildKernelExtInfo(
    ge::OpDescPtr& op_desc_ptr, std::vector<uint8_t>& kernel_ext_info) const {
  (void)op_desc_ptr;
  uint64_t extend_info_len = kernel_ext_info.size();
  extend_info_len += aicpu::FWKAdapter::kExtInfoHeadSize;
  extend_info_len += sizeof(SessionInfo);

  uint64_t ext_info_offset = kernel_ext_info.size();
  kernel_ext_info.resize(extend_info_len, 0);
  uint8_t* ext_info_buf = kernel_ext_info.data();

  // init ext info 1: input ShapeAndType
  auto ext_info = reinterpret_cast<aicpu::FWKAdapter::ExtInfo*>(
      ext_info_buf + ext_info_offset);
  ext_info->infoType = aicpu::FWKAdapter::FWK_ADPT_EXT_SESSION_INFO;
  ext_info->infoLen = sizeof(SessionInfo);
  ext_info_offset += aicpu::FWKAdapter::kExtInfoHeadSize;

  auto session_info = reinterpret_cast<SessionInfo*>(
      ext_info_buf + ext_info_offset);
  session_info->sessionId = GenerateUniqueSessionId();
  session_info->kernelId = GenerateUniqueKernelId();
  session_info->sessFlag = false;

  return DvppErrorCode::kSuccess;
}

DvppErrorCode DvppBuilder310P::BuildNodeDef(
    const ge::OpDescPtr& op_desc_ptr, dvppops::NodeDef& node_def) const {
  // create node_def: op_type + inputs & outputs tensor + attrs
  // op_type
  std::string op_type = op_desc_ptr->GetType();
  node_def.set_op(op_type);

  // inputs
  for (auto& input_desc : op_desc_ptr->GetAllInputsDesc()) {
    dvppops::Tensor* input_tensor = node_def.add_inputs();
    DVPP_CHECK_IF_THEN_DO(input_tensor == nullptr,
                          return DvppErrorCode::kFailed);
    input_tensor->set_tensor_type(input_desc.GetDataType());

    auto dvpp_shape = input_tensor->mutable_tensor_shape();
    DVPP_CHECK_IF_THEN_DO(dvpp_shape == nullptr, return DvppErrorCode::kFailed);
    dvpp_shape->set_data_format(input_desc.GetFormat());
    dvpp_shape->set_unknown_rank(false);

    for (auto& dim : input_desc.GetShape().GetDims()) {
      dvppops::TensorShape_Dim* dvpp_dim = dvpp_shape->add_dim();
      DVPP_CHECK_IF_THEN_DO(dvpp_dim == nullptr, return DvppErrorCode::kFailed);
      dvpp_dim->set_size(dim);
    }
  }

  // outputs
  for (auto& output_desc : op_desc_ptr->GetAllOutputsDesc()) {
    dvppops::Tensor* output_tensor = node_def.add_outputs();
    DVPP_CHECK_IF_THEN_DO(output_tensor == nullptr,
                          return DvppErrorCode::kFailed);
    output_tensor->set_tensor_type(output_desc.GetDataType());

    auto dvpp_shape = output_tensor->mutable_tensor_shape();
    DVPP_CHECK_IF_THEN_DO(dvpp_shape == nullptr, return DvppErrorCode::kFailed);
    dvpp_shape->set_data_format(output_desc.GetFormat());
    dvpp_shape->set_unknown_rank(false);

    for (auto& dim : output_desc.GetShape().GetDims()) {
      dvppops::TensorShape_Dim* dvpp_dim = dvpp_shape->add_dim();
      DVPP_CHECK_IF_THEN_DO(dvpp_dim == nullptr, return DvppErrorCode::kFailed);
      dvpp_dim->set_size(dim);
    }
  }

  // attrs
  auto attrs = op_desc_ptr->GetAllAttrs();
  for (auto& attr : attrs) {
    const std::string attr_name = attr.first;
    const auto ge_value_type = attr.second.GetValueType();
    dvppops::AttrValue attr_value;
    // if get attr value failed, no need to return
    bool ret = GetAttrValue(op_desc_ptr, attr_name, ge_value_type, attr_value);
    DVPP_CHECK_IF_THEN_DO(!ret,
        DVPP_ENGINE_LOG_WARNING("get op[%s] attr[%s] failed",
                                op_type.c_str(), attr_name.c_str());
        continue);

    auto attr_ptr = node_def.mutable_attrs();
    DVPP_CHECK_IF_THEN_DO(attr_ptr == nullptr, return DvppErrorCode::kFailed);
    auto pair = node_def.mutable_attrs()->insert(
        AttrValueMap::value_type(attr_name, attr_value));
    DVPP_CHECK_IF_THEN_DO(!pair.second,
        DVPP_ENGINE_LOG_WARNING("op[%s] insert attr[%s] to nodedef failed",
                                op_type.c_str(), attr_name.c_str()));
  }

  return DvppErrorCode::kSuccess;
}

DvppErrorCode DvppBuilder310P::BuildArgs(
    const ge::Node& node, std::string& args, uint32_t& args_size) const {
  ge::OpDescPtr op_desc_ptr = node.GetOpDesc();

  // build node_def
  dvppops::NodeDef node_def;
  auto error_code = BuildNodeDef(op_desc_ptr, node_def);
  DVPP_CHECK_IF_THEN_DO(error_code != DvppErrorCode::kSuccess,
      DVPP_ENGINE_LOG_ERROR("op[%s] build node def failed",
                            op_desc_ptr->GetType().c_str());
      return error_code);

  // nodedef Serialize to string
  std::string node_def_str;
  bool ret = node_def.SerializeToString(&node_def_str);
  DVPP_CHECK_IF_THEN_DO(!ret,
      DVPP_ENGINE_LOG_ERROR(
          "op[%s] serialization from nodedef probuf to str failed",
          op_desc_ptr->GetType().c_str());
      return DvppErrorCode::kCreateNodeDefFailed);

  // set nodedef to op_desc_ptr
  const uint8_t* node_def_data =
      reinterpret_cast<const uint8_t*>(node_def_str.data());
  ret = ge::AttrUtils::SetZeroCopyBytes(op_desc_ptr, kDvppOpDef,
      ge::Buffer::CopyFrom(node_def_data, node_def_str.length()));
  DVPP_CHECK_IF_THEN_DO(!ret,
      DVPP_ENGINE_LOG_ERROR(
          "op[%s] call SetZeroCopyBytes to set nodedef failed",
          op_desc_ptr->GetType().c_str());
      return DvppErrorCode::kCreateNodeDefFailed);

  // Create args: DvppParamHead + ioAddrs + node_def
  // param_length: DvppParamHead.len + io_addrs_size + node_def.len
  uint32_t param_length = static_cast<uint32_t>(sizeof(DvppParamHead));
  DVPP_ENGINE_LOG_DEBUG("param_length is %u", param_length);
  // get input and output total number, no need to check overflow
  uint32_t io_addrs_num = static_cast<uint32_t>(
      op_desc_ptr->GetInputsSize() + op_desc_ptr->GetOutputsSize());
  DVPP_ENGINE_LOG_DEBUG("io_addrs_num is %u", io_addrs_num);
  // get input and output addrs size, no need to check overflow
  uint32_t io_addrs_size = io_addrs_num * kNum8; // 地址长度8字节
  DVPP_ENGINE_LOG_DEBUG("io_addrs_size is %u", io_addrs_size);
  // refresh param_length, no need to check overflow
  param_length += io_addrs_size;

  // node_def_len & node_def
  uint32_t node_def_len = static_cast<uint32_t>(node_def_str.length());
  DVPP_ENGINE_LOG_DEBUG("node_def_len is %u", node_def_len);
  param_length += (sizeof(node_def_len) + node_def_len);
  DVPP_ENGINE_LOG_DEBUG("param_length is %u", param_length);

  // DvppParamHead: Dvpp暂时没有ext_info
  DvppParamHead param_head = {param_length, io_addrs_num, 0, 0};
  args.append(reinterpret_cast<const char*>(&param_head),
              sizeof(DvppParamHead));

  // inputs & outputs addrs 当前是无效的 无所谓填什么 GE后续会刷新实际地址
  args.append(io_addrs_size, ' ');

  // node_def_len
  args.append(reinterpret_cast<const char*>(&node_def_len),
              sizeof(node_def_len));

  // node_def
  args.append(reinterpret_cast<const char*>(node_def_data), node_def_len);
  args_size = param_length;

  // dump args
  DVPP_ENGINE_LOG_DEBUG("op[%s] args dump", op_desc_ptr->GetType().c_str());
  for (uint32_t i = 0; i < args_size / kNum4; ++i) {
    DVPP_ENGINE_LOG_DEBUG("args[%u]: %u",
        i, *(reinterpret_cast<const uint32_t*>(args.data()) + i));
  }

  return DvppErrorCode::kSuccess;
}

DvppErrorCode DvppBuilder310P::BuildKernel(
    const ge::Node& node, domi::KernelDef*& kernel) const {
  ge::OpDescPtr op_desc_ptr = node.GetOpDesc();
  std::vector<uint8_t> kernel_ext_info;

  auto error_code = BuildKernelExtInfo(op_desc_ptr, kernel_ext_info);
  DVPP_CHECK_IF_THEN_DO(error_code != DvppErrorCode::kSuccess,
      DVPP_ENGINE_LOG_ERROR("op[%s] BuildKernelExtInfo failed",
                            op_desc_ptr->GetType().c_str());
      return error_code);

  kernel->set_kernel_ext_info_size(kernel_ext_info.size());
  DVPP_CHECK_IF_THEN_DO(kernel_ext_info.empty(),
      kernel->set_kernel_ext_info(
          reinterpret_cast<void*>(kernel_ext_info.data()),
          kernel_ext_info.size()));

  // set kernel so name's len and offset addr
  std::string kernel_so_name;
  (void)ge::AttrUtils::GetStr(op_desc_ptr, "kernelSo", kernel_so_name);
  DVPP_CHECK_IF_THEN_DO(kernel_so_name.empty(), kernel_so_name = kDvppKernelSo);

  // set kernel funtion name's len and offset addr
  std::string func_name;
  (void)ge::AttrUtils::GetStr(op_desc_ptr, "funcName", func_name);
  DVPP_CHECK_IF_THEN_DO(func_name.empty(), func_name = kDvppFunctionName);

  std::string args;
  uint32_t args_size = 0;
  error_code = BuildArgs(node, args, args_size);
  DVPP_CHECK_IF_THEN_DO(error_code != DvppErrorCode::kSuccess,
      DVPP_ENGINE_LOG_ERROR("op[%s] BuildArgs failed",
                            op_desc_ptr->GetType().c_str());
      return error_code);

  // set kernel blockdim
  kernel->set_block_dim(kNum1); // multi thread, current is 1
  kernel->set_args(args.data(), args_size);
  kernel->set_args_size(args_size);
  kernel->set_so_name(kernel_so_name);
  kernel->set_kernel_name(func_name);

  domi::KernelContext* context = kernel->mutable_context();
  DVPP_CHECK_IF_THEN_DO(context == nullptr,
      DVPP_ENGINE_LOG_ERROR("op[%s] context is nullptr",
                            op_desc_ptr->GetType().c_str());
      return DvppErrorCode::kInputParamNull);

  context->set_op_index(op_desc_ptr->GetId());
  context->set_kernel_type(kAiCpuKernelType); // 310P版本和aicpu一致

  DVPP_ENGINE_LOG_INFO("op[%s] args length is %zu, args_size is %u, "
      "kernel_so_name is %s, func_name is %s, kernel_type is %d",
      op_desc_ptr->GetType().c_str(), args.length(), args_size,
      kernel_so_name.c_str(), func_name.c_str(), kAiCpuKernelType);
  return DvppErrorCode::kSuccess;
}

DvppErrorCode DvppBuilder310P::GenerateTask(const ge::Node& node,
    ge::RunContext& context, std::vector<domi::TaskDef>& tasks) {
  DVPP_ENGINE_LOG_INFO("op %s[%s] run GenerateTask",
                       node.GetName().c_str(), node.GetType().c_str());

  // Check input data
  auto op_desc_ptr = node.GetOpDesc();
  DVPP_CHECK_IF_THEN_DO(op_desc_ptr == nullptr,
      DVPP_ENGINE_LOG_ERROR("op[%s] op_desc_ptr is nullptr",
                            node.GetType().c_str());
      return DvppErrorCode::kInputParamNull);

  DVPP_CHECK_IF_THEN_DO(
      (context.model == nullptr) || (context.stream == nullptr),
      DVPP_ENGINE_LOG_ERROR("op[%s] run context's model or stream is nullptr",
                            node.GetType().c_str());
      return DvppErrorCode::kInputParamNull);

  domi::TaskDef task;
  task.set_type(RT_MODEL_TASK_KERNEL);
  // no need to set streamID for task, GE will reallocate stream
  domi::KernelDef* kernel = task.mutable_kernel();
  DVPP_CHECK_IF_THEN_DO(kernel == nullptr,
      DVPP_ENGINE_LOG_ERROR("op[%s] kernel is nullptr",
                            node.GetType().c_str());
      return DvppErrorCode::kInputParamNull);

  // config kernel and launch kernel
  auto error_code = BuildKernel(node, kernel);
  DVPP_CHECK_IF_THEN_DO(error_code != DvppErrorCode::kSuccess,
      DVPP_ENGINE_LOG_ERROR("op[%s] BuildKernel failed",
                            node.GetType().c_str());
      return error_code);

  tasks.emplace_back(task);

  return DvppErrorCode::kSuccess;
}

DvppErrorCode DvppBuilder310P::SetAttrResource(
    ge::OpDescPtr& op_desc_ptr) const {
  std::string op_type = op_desc_ptr->GetType();
  DvppOpInfo dvpp_op_info;
  bool ret = DvppOpsLib::Instance().GetDvppOpInfo(op_type, dvpp_op_info);
  DVPP_CHECK_IF_THEN_DO(!ret,
      DVPP_ENGINE_LOG_ERROR("op[%s] get info failed", op_type.c_str());
      return DvppErrorCode::kFailed);

  ge::GeAttrValue::NAMED_ATTRS resource_channel;
  ret = ge::AttrUtils::SetStr(
      resource_channel, kResourceType, dvpp_op_info.resource);
  DVPP_CHECK_IF_THEN_DO(!ret,
      DVPP_ENGINE_LOG_ERROR("set op[%s] attr[%s] failed",
                            op_type.c_str(), kResourceType.c_str());
      return DvppErrorCode::kAddAttrFailed);

  // 这里和aicpu保持一致 GE只读取list
  std::vector<ge::GeAttrValue::NAMED_ATTRS> resource_list{resource_channel};
  ret = ge::AttrUtils::SetListNamedAttrs(
      *op_desc_ptr, kResourceList, resource_list);
  DVPP_CHECK_IF_THEN_DO(!ret,
      DVPP_ENGINE_LOG_ERROR("set op[%s] attr[%s] failed",
                            op_type.c_str(), kResourceList.c_str());
      return DvppErrorCode::kAddAttrFailed);

  DVPP_ENGINE_LOG_INFO("op[%s] resource is %s",
                       op_type.c_str(), dvpp_op_info.resource.c_str());
  return DvppErrorCode::kSuccess;
}
} // namespace dvpp
