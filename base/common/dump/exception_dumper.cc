/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/dump/exception_dumper.h"

#ifdef __GNUC__
#include <sys/types.h>
#include <unistd.h>
#endif

#include "mmpa/mmpa_api.h"
#include "common/plugin/datatype_util.h"
#include "common/debug/memory_dumper.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/type_utils_inner.h"
#include "proto/dump_task.pb.h"
#include "proto/ge_ir.pb.h"
#include "proto/op_mapping.pb.h"
#include "graph/ge_context.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/attr_utils.h"
#include "framework/common/util.h"
#include "common/plugin/ge_util.h"
#include "runtime/mem.h"
#include "exception_dumper.h"
#include "common/dump/kernel_tracing_utils.h"
#include "common/sgt_slice_type.h"
#include "common/checker.h"
#include "graph/serialization/attr_serializer_registry.h"
#include "framework/runtime/subscriber/global_dumper.h"

namespace ge {
namespace {
constexpr const char_t *kEnvCollectPath = "NPU_COLLECT_PATH";
constexpr const char_t *kExceptionDumpPath = "NPU_COLLECT_PATH_EXE";
const std::string kExtraPath = "/extra-info/data-dump/";
constexpr ge::char_t const *kDumpModeOutput = "output";
constexpr ge::char_t const *kDumpModeInput = "input";
constexpr ge::char_t const *kDumpModeAll = "all";
constexpr size_t kMaxOpDescInfoNum = 2048UL * 2048UL;
constexpr size_t kMaxTilingDataLogLen = 750UL;

static uint64_t GetNowTime() {
  uint64_t ret = 0U;
  mmTimeval tv;
  if (mmGetTimeOfDay(&tv, nullptr) == 0) {
    ret = (static_cast<uint64_t>(tv.tv_sec) * 1000000UL) + static_cast<uint64_t>(tv.tv_usec);
  }

  return ret;
}

static void ReplaceStringElem(std::string &str) {
  (void)for_each(str.begin(), str.end(), [](ge::char_t &ch) {
    if ((ch == ' ') || (ch == '.') || (ch == '/') || (ch == '\\')) {
      ch = '_';
    }
  });
}

static ge::Status GetStrAttrFromAllAttr(const std::string &all_attrs, const std::string &key, std::string &value) {
  size_t start_idx = all_attrs.find(key);
  if ((start_idx >= all_attrs.length()) || (start_idx + key.length() + 1 >= all_attrs.length())) {
    return ge::FAILED;
  }
  start_idx += (key.length() + 1);
  const size_t end_idx = all_attrs.find(";", start_idx);
  GE_ASSERT_TRUE((end_idx >= start_idx) && (end_idx < all_attrs.length()));
  const std::string tmp = all_attrs.substr(start_idx, end_idx - start_idx);
  proto::AttrDef attr_def;
  GE_ASSERT_TRUE(attr_def.ParseFromString(tmp));
  const auto deserializer = ge::AttrSerializerRegistry::GetInstance().GetDeserializer(attr_def.value_case());
  GE_ASSERT_NOTNULL(deserializer);
  AnyValue str_val;
  GE_ASSERT_SUCCESS(deserializer->Deserialize(attr_def, str_val));
  const auto val_str = str_val.Get<std::string>();

  GE_ASSERT_NOTNULL(val_str);
  value = val_str->c_str();
  return ge::SUCCESS;
}

static void SetDumpDataForWorkspace(const ge::OpDescInfo &op_desc_info, toolkit::dump::DumpData &dump_data,
                                    const bool is_exception, const ge::DumpProperties &dump_properties) {
  if ((!op_desc_info.workspace_bytes.empty()) &&
      (op_desc_info.space_addrs.size() == op_desc_info.workspace_bytes.size()) &&
      ((is_exception) || (dump_properties.GetDumpMode() == kDumpModeAll))) {
    GELOGI("workspace_info size %zu %zu", op_desc_info.workspace_bytes.size(), op_desc_info.space_addrs.size());
    for (size_t i = 0UL; i < op_desc_info.space_addrs.size(); ++i) {
      if (op_desc_info.space_addrs[i] == nullptr) {
        continue;
      }
      toolkit::dump::Workspace space;
      GELOGI("workspace_info add to dump_data");
      space.set_size(static_cast<uint64_t>(op_desc_info.workspace_bytes[i]));
      space.set_type(toolkit::dump::Workspace::LOG);
      dump_data.mutable_space()->Add(std::move(space));
    }
  }
}

static void SetDumpDataForSgtInfo(const ge::OpDescInfo &op_desc_info, toolkit::dump::DumpData &dump_data) {
  std::string sgt_json;
  if ((GetStrAttrFromAllAttr(op_desc_info.all_attrs, ffts::kAttrSgtJsonInfo, sgt_json) == ge::SUCCESS) &&
      (!sgt_json.empty())) {
    toolkit::dump::OpAttr op_attr;
    op_attr.set_name(ffts::kAttrSgtJsonInfo);
    op_attr.set_value(sgt_json);
    dump_data.mutable_attr()->Add(std::move(op_attr));
  }
}

static void SetDumpData(const ge::OpDescInfo &op_desc_info, toolkit::dump::DumpData &dump_data,
                        const bool is_exception, const ge::DumpProperties &dump_properties) {
  dump_data.set_version("2.0");
  dump_data.set_dump_time(GetNowTime());
  dump_data.set_op_name(op_desc_info.op_name);
  if (is_exception || (dump_properties.GetDumpMode() != kDumpModeOutput)) {
    for (size_t i = 0U; i < op_desc_info.input_format.size(); ++i) {
      if ((i >= op_desc_info.input_addrs.size()) || (op_desc_info.input_addrs[i] == nullptr)) {
        continue;
      }
      toolkit::dump::OpInput input;
      input.set_data_type(
          static_cast<toolkit::dump::OutputDataType>(ge::DataTypeUtil::GetIrDataType(op_desc_info.input_data_type[i])));
      input.set_format(static_cast<toolkit::dump::OutputFormat>(op_desc_info.input_format[i]));
      for (const int64_t dim : op_desc_info.input_shape[i]) {
        input.mutable_shape()->add_dim(static_cast<uint64_t>(dim));
      }
      input.set_size(static_cast<uint64_t>(op_desc_info.input_size[i]));
      dump_data.mutable_input()->Add(std::move(input));
    }
  }

  if (is_exception || (dump_properties.GetDumpMode() != kDumpModeInput)) {
    for (size_t j = 0U; j < op_desc_info.output_format.size(); ++j) {
      if ((j >= op_desc_info.output_addrs.size()) || (op_desc_info.output_addrs[j] == nullptr)) {
        continue;
      }
      toolkit::dump::OpOutput output;
      output.set_data_type(static_cast<toolkit::dump::OutputDataType>(
                           ge::DataTypeUtil::GetIrDataType(op_desc_info.output_data_type[j])));
      output.set_format(static_cast<toolkit::dump::OutputFormat>(op_desc_info.output_format[j]));
      for (const int64_t dim : op_desc_info.output_shape[j]) {
        output.mutable_shape()->add_dim(static_cast<uint64_t>(dim));
      }
      output.set_size(static_cast<uint64_t>(op_desc_info.output_size[j]));
      dump_data.mutable_output()->Add(std::move(output));
    }
  }
  SetDumpDataForWorkspace(op_desc_info, dump_data, is_exception, dump_properties);
  SetDumpDataForSgtInfo(op_desc_info, dump_data);
}

static void *GetArgsAddrByIOIndex(const std::map<uint64_t, uint64_t> &relevant_offset,
                                     std::vector<void *> &host_addr, const size_t io_idx) {
  void *target_addr = host_addr[io_idx];
  if (!relevant_offset.empty()) {
    auto iter = relevant_offset.find(io_idx);
    if (iter == relevant_offset.end() || iter->second >= host_addr.size()) {
      GELOGD("relevant offset [%zu] is not found from args, will skip to do dump.", io_idx);
      target_addr = nullptr;
    } else {
      target_addr = host_addr[iter->second];
    }
  }
  return target_addr;
}
}  // namespace

ExceptionDumper::~ExceptionDumper() = default;

void ExceptionDumper::SaveDumpOpInfoHelper(const OpDescPtr &op, const ExtraOpInfo &extra_op_info,
                                           const OpDescInfoId &id) {
  OpDescInfo op_desc_info;
  SaveOpDescInfo(op, id, op_desc_info);
  if ((!extra_op_info.input_sizes.empty()) && (op_desc_info.input_size.size() == extra_op_info.input_sizes.size())) {
    op_desc_info.input_size.assign(extra_op_info.input_sizes.begin(), extra_op_info.input_sizes.end());
  }
  if ((!extra_op_info.output_sizes.empty()) && (op_desc_info.output_size.size() == extra_op_info.output_sizes.size())) {
    op_desc_info.output_size.assign(extra_op_info.output_sizes.begin(), extra_op_info.output_sizes.end());
  }
  for (size_t i = 0U; i < extra_op_info.workspace_info.size(); ++i) {
    op_desc_info.space_addrs.emplace_back(reinterpret_cast<void *>(extra_op_info.workspace_info[i].first));
    op_desc_info.workspace_bytes.emplace_back(extra_op_info.workspace_info[i].second);
  }
  op_desc_info.is_host_args = extra_op_info.is_host_args;
  op_desc_info.args_before_execute = extra_op_info.args_before_execute;
  op_desc_info.args = extra_op_info.args;
  op_desc_info.args_size = extra_op_info.args_size;
  op_desc_info.input_addrs = extra_op_info.input_addrs;
  op_desc_info.output_addrs = extra_op_info.output_addrs;
  op_desc_info.tiling_key = extra_op_info.tiling_key;
  op_desc_info.tiling_data = extra_op_info.tiling_data;
  op_desc_info.node_info = extra_op_info.node_info;
  op_desc_info.cust_to_relevant_offset_ = extra_op_info.cust_to_relevant_offset_;
  const std::lock_guard<std::mutex> lock(mutex_);
  ++op_desc_info_idx_;
  if (op_desc_info_.size() < kMaxOpDescInfoNum) {
    op_desc_info_.emplace_back(std::move(op_desc_info));
  } else {
    op_desc_info_[op_desc_info_idx_ % kMaxOpDescInfoNum] = op_desc_info;
  }
}

void ExceptionDumper::SaveDumpOpInfo(const OpDescPtr &op, const ExtraOpInfo &extra_op_info, const OpDescInfoId &id) {
  SaveDumpOpInfoHelper(op, extra_op_info, id);
}

void ExceptionDumper::SaveDumpOpInfo(const OpDescPtr &op, const ExtraOpInfo &extra_op_info, const uint32_t task_id,
                                     const uint32_t stream_id, const int32_t dev_id) {
  SaveDumpOpInfoHelper(op, extra_op_info, OpDescInfoId(task_id, stream_id, dev_id));
}

void ExceptionDumper::SaveInputOutputInfo(const bool is_input, const OpDescPtr &op, OpDescInfo &op_desc_info) const {
  size_t size;
  if (is_input) {
    size = op->GetAllInputsSize();
  } else {
    size = op->GetOutputsSize();
  }

  GeTensorDescPtr tensor_desc;
  for (size_t i = 0U; i < size; ++i) {
    if (is_input) {
      tensor_desc = op->MutableInputDesc(static_cast<uint32_t>(i));
    } else {
      tensor_desc = op->MutableOutputDesc(static_cast<uint32_t>(i));
    }
    if (tensor_desc == nullptr) {
      continue;
    }
    int64_t tensor_size = 0;
    if (TensorUtils::GetTensorSizeInBytes(*tensor_desc, tensor_size) == SUCCESS) {
      if (is_input) {
        op_desc_info.input_format.emplace_back(tensor_desc->GetFormat());
        op_desc_info.input_shape.emplace_back(tensor_desc->GetShape().GetDims());
        op_desc_info.input_data_type.emplace_back(tensor_desc->GetDataType());
        op_desc_info.input_size.emplace_back(tensor_size);
      } else {
        op_desc_info.output_format.emplace_back(tensor_desc->GetFormat());
        op_desc_info.output_shape.emplace_back(tensor_desc->GetShape().GetDims());
        op_desc_info.output_data_type.emplace_back(tensor_desc->GetDataType());
        op_desc_info.output_size.emplace_back(tensor_size);
      }
      GELOGD("[Save][SaveInputOutputInfo] Save dump op info, tensor size %ld, input flag %u.",
             tensor_size, static_cast<uint32_t>(is_input));
    }
  }
}

void ExceptionDumper::SaveOpDescInfo(const OpDescPtr &op, const OpDescInfoId &id, OpDescInfo &op_desc_info) const {
  if (op == nullptr) {
    GELOGW("[Save][OpExceptionInfo] op desc ptr is null.");
    return;
  }
  GELOGI("[Save][OpExceptionInfo] Start to save dump op [%s] info of task_id: %u, stream_id: %u, context_id: %u, "
         "thread_id: %u, dev_id: %u", op->GetName().c_str(), id.task_id, id.stream_id, id.context_id, id.thread_id,
         id.device_id);
  op_desc_info.op_name = op->GetName();
  op_desc_info.op_type = op->GetType();
  op_desc_info.id.task_id = id.task_id;
  op_desc_info.id.stream_id = id.stream_id;
  op_desc_info.id.device_id = id.device_id;
  op_desc_info.all_attrs = AttrUtils::GetAllAttrsStr(op);
  // Maybe can not get current_context_id from attribute, default value should be a INVALID value
  op_desc_info.id.context_id = UINT32_MAX;
  if (id.context_id != UINT32_MAX) {
    op_desc_info.id.context_id = id.context_id;
  } else {
    (void)AttrUtils::GetInt(op, "current_context_id", op_desc_info.id.context_id);
  }
  op_desc_info.id.thread_id = id.thread_id;
  (void)AttrUtils::GetInt(op, ATTR_NAME_IMPLY_TYPE, op_desc_info.imply_type);
  (void)AttrUtils::GetInt(op, TVM_ATTR_NAME_BLOCKDIM, op_desc_info.block_dim);
  (void)AttrUtils::GetStr(op, op->GetName() + "_kernelname", "_kernelname", op_desc_info.dev_func);
  (void)AttrUtils::GetStr(op, TVM_ATTR_NAME_MAGIC, op_desc_info.tvm_magic);

  op_desc_info.op_file_path = op->TryGetExtAttr(ATTR_NAME_OP_FILE_PATH, std::string("./kernel_meta"));
  SaveInputOutputInfo(true, op, op_desc_info);
  SaveInputOutputInfo(false, op, op_desc_info);
}

void ExceptionDumper::LogExceptionArgs(const OpDescInfo &op_desc_info) const {
  if (!op_desc_info.args_before_execute.empty()) {
    GEEVENT("[AIC_INFO] %s, addr:%p", op_desc_info.args_before_execute.c_str(), op_desc_info.args);
  }
  if (op_desc_info.is_host_args) {
    GELOGI("Args is host, skip log args");
    return;
  }
  uint8_t *host_addr = nullptr;
  rtError_t ret = rtMallocHost(PtrToPtr<uint8_t *, void *>(&host_addr), static_cast<uint64_t>(op_desc_info.args_size),
                               GE_MODULE_NAME_U16);
  if (ret != RT_ERROR_NONE) {
    REPORT_CALL_ERROR("E19999", "Call rtMallocHost failed, size:%zu, ret:0x%" PRIxLEAST8 "", op_desc_info.args_size,
                      ret);
    GELOGE(FAILED, "[Call][RtMallocHost] failed, size:%zu, ret:0x%X", op_desc_info.args_size, ret);
    return;
  }
  GE_MAKE_GUARD_RTMEM(host_addr);
  ret = rtMemcpy(host_addr, static_cast<uint64_t>(op_desc_info.args_size), reinterpret_cast<void *>(op_desc_info.args),
                 static_cast<uint64_t>(op_desc_info.args_size), RT_MEMCPY_DEVICE_TO_HOST);
  if (ret != RT_ERROR_NONE) {
    REPORT_CALL_ERROR("E19999", "Call rtMemcpy failed, size:%zu, ret:0x%" PRIxLEAST8 "", op_desc_info.args_size, ret);
    GELOGE(FAILED, "[Call][RtMemcpy] failed, size:%zu, ret:0x%X", op_desc_info.args_size, ret);
    return;
  }
  std::stringstream ss;
  ss << "args after execute: ";
  gert::PrintHex(reinterpret_cast<void **>(host_addr), op_desc_info.args_size / sizeof(void *), ss);
  GEEVENT("[AIC_INFO] %s, addr:%p", ss.str().c_str(), reinterpret_cast<void *>(op_desc_info.args));
}

void ExceptionDumper::LogExceptionTvmOpInfo(const OpDescInfo &op_desc_info) const {
  if (static_cast<domi::ImplyType>(op_desc_info.imply_type) != domi::ImplyType::TVM) {
    GELOGI("exception op:%s(%s) imply_type:%s not tvm", op_desc_info.op_name.c_str(), op_desc_info.op_type.c_str(),
           TypeUtilsInner::ImplyTypeToSerialString(static_cast<domi::ImplyType>(op_desc_info.imply_type)).c_str());
    return;
  }

  if ((op_desc_info.input_format.size() != op_desc_info.input_shape.size()) ||
      (op_desc_info.input_format.size() != op_desc_info.input_data_type.size())) {
    GELOGW("exception op:%s(%s) input format size:%zu, shape size:%zu, dtype size:%zu not equal, skip log op info",
           op_desc_info.op_name.c_str(), op_desc_info.op_type.c_str(), op_desc_info.input_format.size(),
           op_desc_info.input_shape.size(), op_desc_info.input_data_type.size());
    return;
  }

  if ((op_desc_info.output_format.size() != op_desc_info.output_shape.size()) ||
      (op_desc_info.output_format.size() != op_desc_info.output_data_type.size())) {
    GELOGW("exception op:%s(%s) output format size:%zu, shape size:%zu, dtype size:%zu not equal, skip log op info",
           op_desc_info.op_name.c_str(), op_desc_info.op_type.c_str(), op_desc_info.output_format.size(),
           op_desc_info.output_shape.size(), op_desc_info.output_data_type.size());
    return;
  }

  GEEVENT("[AIC_INFO] node_name:%s, node_type:%s, stream_id:%u, task_id:%u, context_id:%u, thread_id:%u",
          op_desc_info.op_name.c_str(), op_desc_info.op_type.c_str(), op_desc_info.id.stream_id,
          op_desc_info.id.task_id, op_desc_info.id.context_id, op_desc_info.id.thread_id);
  for (size_t i = 0U; i < op_desc_info.input_format.size(); i++) {
    const std::string content = "input:" + std::to_string(i) + ";shape:" + ToString(op_desc_info.input_shape[i]) +
                                ";format:" + TypeUtils::FormatToSerialString(op_desc_info.input_format[i]) +
                                ";dtype:" + TypeUtils::DataTypeToSerialString(op_desc_info.input_data_type[i]);
    GEEVENT("[AIC_INFO] %s;addr:%p", content.c_str(), op_desc_info.input_addrs[i]);
  }

  for (size_t i = 0U; i < op_desc_info.output_format.size(); i++) {
    const std::string content = "output:" + std::to_string(i) + ";shape:" + ToString(op_desc_info.output_shape[i]) +
                                ";format:" + TypeUtils::FormatToSerialString(op_desc_info.output_format[i]) +
                                ";dtype:" + TypeUtils::DataTypeToSerialString(op_desc_info.output_data_type[i]);
    GEEVENT("[AIC_INFO] %s;addr:%p", content.c_str(), op_desc_info.output_addrs[i]);
  }

  GEEVENT("[AIC_INFO] block_dim:%u", op_desc_info.block_dim);
  GEEVENT("[AIC_INFO] workspace_bytes:%s", ToString(op_desc_info.workspace_bytes).c_str());
  GEEVENT("[AIC_INFO] workspace_addrs:%s", ToString(op_desc_info.space_addrs).c_str());
  GEEVENT("[AIC_INFO] all attrs:%s", op_desc_info.all_attrs.c_str());
  GEEVENT("[AIC_INFO] dev_func:%s", op_desc_info.dev_func.c_str());
  GEEVENT("[AIC_INFO] tvm_magic:%s", op_desc_info.tvm_magic.c_str());
  GEEVENT("[AIC_INFO] kernel_info:%s/%u", op_desc_info.node_info.c_str(), op_desc_info.tiling_key);
  GEEVENT("[AIC_INFO] tiling_key:%u", op_desc_info.tiling_key);
  std::string log_tiling_data = "";
  if (!op_desc_info.tiling_data.empty()) {
    log_tiling_data = google::protobuf::CEscape(op_desc_info.tiling_data);
  }
  size_t index = 0UL;
  while (index < log_tiling_data.length()) {
    GEEVENT("[AIC_INFO] tiling_data:%s", log_tiling_data.substr(index, kMaxTilingDataLogLen).c_str());
    index += kMaxTilingDataLogLen;
  }
  LogExceptionArgs(op_desc_info);
  ge::char_t curr_path[MMPA_MAX_PATH] = {};
  if (mmGetCwd(&curr_path[0], MMPA_MAX_PATH) != EN_OK) {
    GELOGW("get current path failed when do aicerror info record");
    return;
  }

  ge::char_t real_path[MMPA_MAX_PATH] = {};
  if (mmRealPath(op_desc_info.op_file_path.c_str(), &real_path[0], MMPA_MAX_PATH) != EN_OK) {
    GELOGW("real path for %s failed when do aicerror info record", op_desc_info.op_file_path.c_str());
    return;
  }
  const std::string file_prefix = op_desc_info.dev_func.substr(0U, op_desc_info.dev_func.rfind("__"));
  const std::string src_file = std::string(real_path) + "/" + file_prefix + ".o";
  const std::string dst_path = std::string(curr_path);

#ifdef __GNUC__
  const uint32_t pid = static_cast<uint32_t>(fork());
  if (pid == 0U) {
    (void)execlp("cp", "cp", src_file.c_str(), dst_path.c_str(), nullptr);
  }
#endif

  GEEVENT("[AIC_INFO] op_file_path:%s", dst_path.c_str());
}

Status ExceptionDumper::DumpNodeInfo(const OpDescInfo &op_desc_info, const std::string &file_path,
                                     const bool is_exception, const bool is_ffts_plus,
                                     const ge::DumpProperties &dump_properties) const {
  toolkit::dump::DumpData dump_data;
  SetDumpData(op_desc_info, dump_data, is_exception, dump_properties);
  const uint64_t now_time = GetNowTime();
  std::string op_name = op_desc_info.op_name;
  std::string op_type = op_desc_info.op_type;
  ReplaceStringElem(op_name);
  ReplaceStringElem(op_type);
  std::string dump_file_path = file_path + op_type + "." + op_name + "." +
    std::to_string(op_desc_info.id.task_id) + "." + std::to_string(now_time);
  if (is_ffts_plus) {
    const std::string ffts_suffix = "." + std::to_string(toolkit::aicpu::dump::Task::FFTSPLUS) +
                                    "." + std::to_string(op_desc_info.id.context_id) +
                                    "." + std::to_string(op_desc_info.id.thread_id);
    (void)dump_file_path.append(ffts_suffix);
  }
  GELOGI("[Dump][Exception] The exception dump file path is %s", dump_file_path.c_str());

  const uint64_t proto_size = dump_data.ByteSizeLong();
  const std::unique_ptr<char[]> proto_msg = MakeUnique<char[]>(proto_size);
  GE_CHECK_NOTNULL(proto_msg);
  const bool ret = dump_data.SerializeToArray(proto_msg.get(), static_cast<int32_t>(proto_size));
  if ((!ret) || (proto_size == 0U)) {
    REPORT_INNER_ERROR("E19999", "Serialize proto to std::string fail");
    GELOGE(PARAM_INVALID, "[Dump][Exception] Dump data proto serialize failed");
    return PARAM_INVALID;
  }

  int64_t dump_size = static_cast<int64_t>(sizeof(uint64_t));
  GE_CHK_STATUS_RET(MemoryDumper::DumpToFile(dump_file_path.c_str(), &proto_size, dump_size),
                    "Failed to dump proto size");
  dump_size = static_cast<int64_t>(proto_size);
  GELOGI("Dump_size: %d", dump_size);
  GE_CHK_STATUS_RET(MemoryDumper::DumpToFile(dump_file_path.c_str(), proto_msg.get(), dump_size),
                    "Failed to dump proto msg");
  GE_CHK_STATUS_RET(DumpExceptionInput(op_desc_info, dump_file_path, is_exception, dump_properties),
                    "Dump exception input failed");
  GE_CHK_STATUS_RET(DumpExceptionOutput(op_desc_info, dump_file_path, is_exception, dump_properties),
                    "Dump exception output failed");
  GE_CHK_STATUS_RET(DumpExceptionWorkspace(op_desc_info, dump_file_path, is_exception, dump_properties),
                    "Dump exception workspace failed");
  GELOGI("[Dump][Exception] Dump exception info SUCCESS");
  return SUCCESS;
}

Status ExceptionDumper::DumpExceptionInfo(const std::vector<rtExceptionInfo> &exception_infos) {
  GELOGI("[Dump][Exception] Start to dump exception info");
  std::string env_record_path = "./";
  char_t record_path[MMPA_MAX_PATH]{};
  const bool env_ret =
      (mmGetEnv(kExceptionDumpPath, &record_path[0U], static_cast<uint32_t>(MMPA_MAX_PATH)) == EN_OK) ||
      (mmGetEnv(kEnvCollectPath, &record_path[0U], static_cast<uint32_t>(MMPA_MAX_PATH)) == EN_OK);
  if (env_ret) {
    const auto exception_data = exception_infos.at(0U);
    env_record_path = std::string(&record_path[0U]) + kExtraPath + std::to_string(exception_data.deviceid) + "/";
    const int32_t directory_ret = CreateDirectory(env_record_path);
    if (directory_ret != 0) {
        GELOGW("Can not create directory[%s].", env_record_path.c_str());
        return PARAM_INVALID;
    }
  }
  for (const rtExceptionInfo &iter : exception_infos) {
    OpDescInfo op_desc_info;
    bool is_find = false;
    bool is_ffts_plus = false;
    uint32_t context_id = UINT32_MAX;
    uint32_t thread_id = UINT32_MAX;
    if (iter.expandInfo.type == RT_EXCEPTION_FFTS_PLUS) {
      context_id = static_cast<uint32_t>(iter.expandInfo.u.fftsPlusInfo.contextId);
      thread_id = static_cast<uint32_t>(iter.expandInfo.u.fftsPlusInfo.threadId);
      GELOGI("ffts+ op context id: %u, thread id: %u.", context_id, thread_id);
      is_find = GetOpDescInfo(OpDescInfoId(iter.taskid, iter.streamid, context_id, thread_id,
                              static_cast<int32_t>(iter.deviceid)), op_desc_info);
      is_ffts_plus = true;
    } else {
      is_find =
          GetOpDescInfo(OpDescInfoId(iter.taskid, iter.streamid, static_cast<int32_t>(iter.deviceid)), op_desc_info);
    }

    if (is_find) {
      const ge::DumpProperties dump_properties;
      GE_CHK_STATUS_RET(DumpNodeInfo(op_desc_info, env_record_path, true, is_ffts_plus, dump_properties));
    } else {
      GELOGW("[Dump][Exception] Get op desc info failed, task id: %u, stream id: %u, context_id: %u, thread_id: %u, "
          "dev_id: %u.", iter.taskid, iter.streamid, context_id, thread_id, static_cast<int32_t>(iter.deviceid));
    }
  }
  return SUCCESS;
}

void ExceptionDumper::RefreshAddrs(OpDescInfo &op_desc_info) const {
  if (op_desc_info.args == 0U) {
    GELOGI("op:%s(%s) store args is empty, skip refresh addr",
           op_desc_info.op_name.c_str(), op_desc_info.op_type.c_str());
    return;
  }

  if (op_desc_info.is_host_args) {
    GELOGI("op:%s(%s) store args is on host, skip refresh addr", op_desc_info.op_name.c_str(),
           op_desc_info.op_type.c_str());
    return;
  }

  const size_t input_num = op_desc_info.input_addrs.size();
  const size_t output_num = op_desc_info.output_addrs.size();
  const size_t target_size = (input_num + output_num) * sizeof(void *);
  std::vector<void *> host_addr(input_num + output_num);
  const auto rt_ret = rtMemcpy(host_addr.data(), target_size, ValueToPtr(static_cast<uint64_t>(op_desc_info.args)),
                               target_size, RT_MEMCPY_DEVICE_TO_HOST);
  if (rt_ret != RT_ERROR_NONE) {
    GELOGI("op:%s(%s) can't rtMemcpy to host, store args:%zu, memcpy size:%zu, skip refresh addr",
           op_desc_info.op_name.c_str(), op_desc_info.op_type.c_str(), op_desc_info.args, target_size);
    return;
  }

  for (size_t i = 0U; i < input_num; i++) {
    void *target_addr = GetArgsAddrByIOIndex(op_desc_info.cust_to_relevant_offset_, host_addr, i);
    GELOGI("op:%s(%s) input index:%zu addr:%p refresh to addr:%p", op_desc_info.op_name.c_str(),
           op_desc_info.op_type.c_str(), i, op_desc_info.input_addrs[i], target_addr);
    op_desc_info.input_addrs[i] = target_addr;
  }

  for (size_t i = 0U; i < output_num; i++) {
    void *target_addr = GetArgsAddrByIOIndex(op_desc_info.cust_to_relevant_offset_, host_addr, i + input_num);
    GELOGI("op:%s(%s) output index:%zu addr:%p refresh to addr:%p", op_desc_info.op_name.c_str(),
           op_desc_info.op_type.c_str(), i, op_desc_info.output_addrs[i], target_addr);
    op_desc_info.output_addrs[i] = target_addr;
  }
}

bool ExceptionDumper::GetOpDescInfo(const OpDescInfoId &op_id, OpDescInfo &op_desc_info) {
  const std::lock_guard<std::mutex> lock(mutex_);
  GELOGI("[Get][OpDescInfo] There are %zu op info saved, target stream_id:%u, task_id:%u, context_id:%u, thread_id:%u, " 
         "dev_id: %u.", op_desc_info_.size(), op_id.stream_id, op_id.task_id, op_id.context_id, op_id.thread_id,
         op_id.device_id);
  for (auto &dump_op_info : op_desc_info_) {
    if (((dump_op_info.id.task_id == op_id.task_id) || (dump_op_info.id.task_id == UINT32_MAX)) &&
        ((dump_op_info.id.stream_id == op_id.stream_id) || (dump_op_info.id.stream_id == UINT32_MAX)) &&
        (dump_op_info.id.context_id == op_id.context_id) && (dump_op_info.id.thread_id == op_id.thread_id) &&
        (dump_op_info.id.device_id == op_id.device_id)) {
      GELOGI(
          "[Get][OpDescInfo] Find exception op [%s] of task_id: %u, stream_id: %u, context_id: %u, thread_id: %u, "
          "dev_id: %u.",
          dump_op_info.op_name.c_str(), op_id.task_id, op_id.stream_id, op_id.context_id, op_id.thread_id,
          op_id.device_id);
      op_desc_info = dump_op_info;
      RefreshAddrs(op_desc_info);
      LogExceptionTvmOpInfo(op_desc_info);
      return true;
    }
  }
  return false;
}

Status ExceptionDumper::DumpDevMem(const ge::char_t *const file, const void *const addr, const int64_t size) {
  if (size == 0) {
    GELOGI("No need to dump data, because the size is 0.");
    return SUCCESS;
  }
  uint8_t *host_addr = nullptr;
  rtError_t ret = rtMallocHost(PtrToPtr<uint8_t *, void *>(&host_addr), static_cast<uint64_t>(size),
                               GE_MODULE_NAME_U16);
  if (ret != RT_ERROR_NONE) {
    REPORT_CALL_ERROR("E19999", "Call rtMallocHost failed, size:%" PRIu64 ", ret:0x%" PRIxLEAST8 "", size, ret);
    GELOGE(FAILED, "[Call][RtMallocHost] failed, size:%zu, ret:0x%X", size, ret);
    return FAILED;
  }
  GE_MAKE_GUARD_RTMEM(host_addr);
  ret = rtMemcpy(host_addr, static_cast<uint64_t>(size), addr, static_cast<uint64_t>(size), RT_MEMCPY_DEVICE_TO_HOST);
  if (ret != RT_ERROR_NONE) {
    REPORT_CALL_ERROR("E19999", "Call rtMemcpy failed, size:%" PRIu64 ", ret:0x%" PRIxLEAST8 "", size, ret);
    GELOGE(FAILED, "[Call][RtMemcpy] failed, size:%zu, ret:0x%X", size, ret);
    return FAILED;
  }

  GE_CHK_STATUS_RET(MemoryDumper::DumpToFile(file, host_addr, size));
  return SUCCESS;
}

Status ExceptionDumper::DumpExceptionInput(const OpDescInfo &op_desc_info, const std::string &dump_file,
                                           const bool is_exception, const ge::DumpProperties &dump_properties) const {
  GELOGI("[Dump][ExceptionInput] Start to dump exception input");
  if ((!is_exception) && (dump_properties.GetDumpMode() == kDumpModeOutput)) {
    GELOGI("[Dump][ExceptionInput] No need dump input");
    return SUCCESS;
  }
  const size_t all_size = op_desc_info.input_addrs.size();
  const size_t valid_size = op_desc_info.input_size.size();
  size_t cur_idx = 0U;
  for (size_t i = 0U; i < all_size; ++i) {
    void *addr = op_desc_info.input_addrs[i];
    if (addr == nullptr) {
      continue;
    }
    GE_ASSERT_TRUE(cur_idx < valid_size);
    const int64_t size = op_desc_info.input_size[cur_idx++];
    Status ret;
    if (!is_exception) {
      // host dump no need to copy from device to host
      ret = MemoryDumper::DumpToFile(dump_file.data(), addr, size);
    } else {
      ret = DumpDevMem(dump_file.data(), addr, size);
    }
    GE_CHK_STATUS_RET(ret, "[Dump][ExceptionOutput] Dump the %zu output data of op [%s] failed",
                      i, op_desc_info.op_name.c_str());
  }
  return SUCCESS;
}

Status ExceptionDumper::DumpExceptionOutput(const OpDescInfo &op_desc_info, const std::string &dump_file,
                                            const bool is_exception, const ge::DumpProperties &dump_properties) const {
  GELOGI("[Dump][ExceptionOutput] Start to dump exception output");
  if ((!is_exception) && (dump_properties.GetDumpMode() == kDumpModeInput)) {
    GELOGI("[Dump][ExceptionInput] No need dump output");
    return SUCCESS;
  }
  const size_t all_size = op_desc_info.output_addrs.size();
  const size_t valid_size = op_desc_info.output_size.size();
  size_t cur_idx = 0U;
  for (size_t i = 0U; i < all_size; ++i) {
    void *addr = op_desc_info.output_addrs[i];
    if (addr == nullptr) {
      continue;
    }
    GE_ASSERT_TRUE(cur_idx < valid_size);
    const int64_t size = op_desc_info.output_size[cur_idx++];
    Status ret;
    if (!is_exception) {
      // host dump no need to copy from device to host
      ret = MemoryDumper::DumpToFile(dump_file.data(), addr, size);
    } else {
      ret = DumpDevMem(dump_file.data(), addr, size);
    }
    GE_CHK_STATUS_RET(ret, "[Dump][ExceptionInput] Dump the %zu input data of op [%s] failed",
                      i, op_desc_info.op_name.c_str());
  }
  return SUCCESS;
}

Status ExceptionDumper::DumpExceptionWorkspace(const OpDescInfo &op_desc_info,
                                               const std::string &dump_file, const bool is_exception,
                                               const ge::DumpProperties &dump_properties) const {
  GELOGI("[Dump][ExceptionInput] Start to dump exception workspace");
  if ((!is_exception) && (dump_properties.GetDumpMode() != kDumpModeAll)) {
    GELOGI("[Dump][ExceptionInput] No need dump workspace");
    return SUCCESS;
  }
  for (size_t i = 0U; i < op_desc_info.space_addrs.size(); ++i) {
    GELOGI("workspace_info addr&size=:%lx, %lu", PtrToValue(op_desc_info.space_addrs[i]),
           op_desc_info.workspace_bytes[i]);
    if (op_desc_info.space_addrs[i] == nullptr) {
      continue;
    }
    if (!is_exception) {
      // host dump no need to copy from device to host
      GE_CHK_STATUS_RET(MemoryDumper::DumpToFile(dump_file.data(), op_desc_info.space_addrs[i],
                        op_desc_info.workspace_bytes[i]));
      continue;
    }
    if (DumpDevMem(dump_file.data(), op_desc_info.space_addrs[i],
                   op_desc_info.workspace_bytes[i]) != SUCCESS) {
      GELOGE(PARAM_INVALID, "[Dump][ExceptionWorkspace] Dump the %zu workspace data of op [%s] failed",
             i, op_desc_info.op_name.c_str());
      return PARAM_INVALID;
    }
  }
  return SUCCESS;
}

OpDescInfo *ExceptionDumper::MutableOpDescInfo(const uint32_t task_id, const uint32_t stream_id) {
  const std::lock_guard<std::mutex> lock(mutex_);
  for (OpDescInfo &op_desc_info : op_desc_info_) {
    if ((op_desc_info.id.task_id == task_id) && (op_desc_info.id.stream_id == stream_id)) {
      return &op_desc_info;
    }
  }
  return nullptr;
}

void ExceptionDumper::Reset(ExtraOpInfo &extra_op_info) {
  extra_op_info.input_addrs.clear();
  extra_op_info.output_addrs.clear();
}
}  // namespace ge
