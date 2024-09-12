/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "hybrid/hybrid_davinci_model.h"
#include "hybrid/common/npu_memory_allocator.h"
#include "common/op_tiling/op_tiling_rt2.h"
#include "common/utils/executor_utils.h"
#include "register/op_tiling_info.h"

namespace ge {
namespace hybrid {
HybridDavinciModel::~HybridDavinciModel() {
}

std::unique_ptr<HybridDavinciModel> HybridDavinciModel::Create(const GeRootModelPtr &ge_root_model) {
  (void)ge_root_model;
  return nullptr;
}

Status HybridDavinciModel::Init() {
  return UNSUPPORTED;
}

Status HybridDavinciModel::Execute(const std::vector<DataBuffer> &inputs,
                                   const std::vector<GeTensorDesc> &input_desc,
                                   std::vector<DataBuffer> &outputs,
                                   std::vector<GeTensorDesc> &output_desc, const rtStream_t stream) {
  (void)inputs;
  (void)input_desc;
  (void)outputs;
  (void)output_desc;
  (void)stream;
  return UNSUPPORTED;
}

Status HybridDavinciModel::Execute(const std::vector<GeTensor> &inputs, std::vector<GeTensor> &outputs) {
  (void)inputs;
  (void)outputs;
  return UNSUPPORTED;
}

Status HybridDavinciModel::ExecuteWithStreamAsync(const std::vector<GeTensor> &inputs, std::vector<GeTensor> &outputs,
                                                  const rtStream_t stream) {
  (void)inputs;
  (void)outputs;
  (void)stream;
  return UNSUPPORTED;
}

Status HybridDavinciModel::ModelRunStart() {
  return UNSUPPORTED;
}

Status HybridDavinciModel::ModelRunStop() {
  return UNSUPPORTED;
}

Status HybridDavinciModel::EnqueueData(const shared_ptr<InputDataWrapper> &data) {
  (void)data;
  return UNSUPPORTED;
}

void HybridDavinciModel::SetListener(const shared_ptr<ModelListener> &listener) {
  (void)listener;
}

void HybridDavinciModel::SetModelId(const uint32_t model_id) {
  (void)model_id;
}

void HybridDavinciModel::SetDeviceId(const uint32_t device_id) {
  (void)device_id;
}

void HybridDavinciModel::SetOmName(const std::string &om_name) {
  (void)om_name;
}

void HybridDavinciModel::SetFileConstantWeightDir(const std::string &file_constant_weight_dir) {
  (void)file_constant_weight_dir;
}

uint32_t HybridDavinciModel::GetDeviceId() const {
  return 0U;
}

uint64_t HybridDavinciModel::GetGlobalStepAddr() const {
  return 0U;
}

Status HybridDavinciModel::GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &batch_info,
                                               int32_t &dynamic_type) const {
  (void)batch_info;
  (void)dynamic_type;
  return UNSUPPORTED;
}

void HybridDavinciModel::GetUserDesignateShapeOrder(std::vector<std::string> &user_input_shape_order) const {
  (void)user_input_shape_order;
}

void HybridDavinciModel::GetOutputShapeInfo(std::vector<std::string> &dynamic_output_shape_info) const {
  (void)dynamic_output_shape_info;
}

Status HybridDavinciModel::GetInputOutputDescInfo(std::vector<InputOutputDescInfo> &input_desc,
                                                  std::vector<InputOutputDescInfo> &output_desc,
                                                  std::vector<uint32_t> &input_formats,
                                                  std::vector<uint32_t> &output_formats) {
  (void)input_desc;
  (void)output_desc;
  (void)input_formats;
  (void)output_formats;
  return UNSUPPORTED;
}

void HybridDavinciModel::SetModelDescVersion(const bool is_new_model_desc) {
  (void)is_new_model_desc;
}

uint64_t HybridDavinciModel::GetSessionId() {
  return 0U;
}

uint32_t HybridDavinciModel::GetDataInputerSize() const {
  return 0U;
}

bool HybridDavinciModel::GetRunningFlag() const {
  return false;
}

Status HybridDavinciModel::SetRunAsyncListenerCallback(const RunAsyncCallback &callback) {
  (void)callback;
  return UNSUPPORTED;
}

bool HybridDavinciModel::GetOpDescInfo(const uint32_t stream_id, const uint32_t task_id,
                                       OpDescInfo &op_desc_info) const {
  (void)stream_id;
  (void)task_id;
  (void)op_desc_info;
  return false;
}

Status HybridDavinciModel::GetOpAttr(const std::string &op_name, const std::string &attr_name,
                                     std::string &attr_value) const {
  (void)op_name;
  (void)attr_name;
  (void)attr_value;
  return UNSUPPORTED;
}

Status HybridDavinciModel::GetAippInfo(const uint32_t index, AippConfigInfo &aipp_info) const {
  (void)index;
  (void)aipp_info;
  return UNSUPPORTED;
}

Status HybridDavinciModel::GetAippType(const uint32_t index, InputAippType &aipp_type, size_t &aipp_data_index) const {
  (void)index;
  (void)aipp_type;
  (void)aipp_data_index;
  return UNSUPPORTED;
}

Status HybridDavinciModel::ReportProfilingData() const {
  return UNSUPPORTED;
}

void HybridDavinciModel::SetLoadStream(const rtStream_t stream) {
  (void)stream;
  return;
}

void NpuMemoryAllocator::Finalize() {
}

void NpuMemoryAllocator::FreeCachedMem() {
}
}  // namespace hybrid

bool ExecutorUtils::HasHostMemInput(const OpDescPtr &op_desc) {
  (void)op_desc;
  return true;
}
Status ExecutorUtils::LoadAtomicWorkspace(const OpDescPtr &op_desc) {
  (void)op_desc;
  return ge::GRAPH_SUCCESS;
}
Status ExecutorUtils::InitAtomicAddrCleanIndices(const OpDescPtr &op_desc, std::vector<int32_t> &atomic_output_indices,
                                                 std::vector<int32_t> &atomic_workspace_indices) {
  (void)op_desc;
  (void)atomic_output_indices;
  (void)atomic_workspace_indices;
  return ge::GRAPH_SUCCESS;
}
bool ExecutorUtils::GetOpIndex(const domi::TaskDef &task_def, uint32_t &op_index) {
  (void)task_def;
  (void)op_index;
  return true;
}
Status ExecutorUtils::FillRuntimeTensorDesc(const GeTensorDesc &tensor_desc,
                                            RuntimeTensorDesc &runtime_tensor_desc,
                                            const bool calc_size) {
  (void)tensor_desc;
  (void)runtime_tensor_desc;
  (void)calc_size;
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace optiling {
bool EnableRt2Tiling(const ge::OpDescPtr &op_desc) {
  (void)op_desc;
  return true;
}
bool EnableAtomicRt2Tiling(const ge::OpDescPtr &op_desc) {
  (void)op_desc;
  return true;
}
ge::graphStatus RtParseAndTiling(const ge::Operator &op, const char_t * const compile_info,
                                 const fe::PlatFormInfos &platform_infos, const OutputsConvertorFun &callback,
                                 const gert::OpImplSpaceRegistryArray &space_registries) {
  (void)op;
  (void)compile_info;
  (void)platform_infos;
  (void)callback;
  (void)space_registries;
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus AicoreRtParseAndTiling(const ge::Operator &op, const fe::PlatFormInfos &platform_infos,
                                       OpRunInfoV2 &run_info) {
  (void)op;
  (void)platform_infos;
  (void)run_info;
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus AtomicRtParseAndTiling(const ge::Operator &op, const fe::PlatFormInfos &platform_infos,
                                       OpRunInfoV2 &run_info) {
  (void)op;
  (void)platform_infos;
  (void)run_info;
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus SoftSyncOpRtParseAndTiling(const ge::Operator &op, fe::PlatFormInfos &platform_infos,
                                           OpRunInfoV2 &run_info,
                                           const gert::OpImplSpaceRegistryArray &space_registries) {
  (void)op;
  (void)platform_infos;
  (void)run_info;
  (void)space_registries;
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus FftsRtParseAndTiling(const ge::Operator &op, const fe::PlatFormInfos &platform_infos,
                                     std::vector<OpRunInfoV2> &op_run_infos) {
  (void)op;
  (void)platform_infos;
  (void)op_run_infos;
  return ge::GRAPH_SUCCESS;
}

namespace utils {
ByteBuffer tiling_data_;

OpRunInfo::OpRunInfo() {
}

OpRunInfo::OpRunInfo(const uint32_t &block_dim, const bool &clear_atomic, const uint64_t &tiling_key) {
  (void)block_dim;
  (void)clear_atomic;
  (void)tiling_key;
}

OpRunInfo::OpRunInfo(const OpRunInfo &runinfo) {
  (void)runinfo;
}

OpRunInfo::OpRunInfo(OpRunInfo &&runinfo) {
  (void)runinfo;
}

void OpRunInfo::SetBlockDim(const uint32_t &block_dim) {
  (void)block_dim;
}

uint32_t OpRunInfo::GetBlockDim() const {
  return 0U;
}

void OpRunInfo::AddWorkspace(const int64_t &workspace) {
  (void)workspace;
}

size_t OpRunInfo::GetWorkspaceNum() const {
  return 0U;
}

ge::graphStatus OpRunInfo::GetWorkspace(const size_t &idx, int64_t &workspace) const {
  (void)idx;
  (void)workspace;
  return ge::GRAPH_SUCCESS;
}

void OpRunInfo::GetAllWorkspaces(std::vector<int64_t> &workspaces) const {
  (void)workspaces;
}

const std::vector<int64_t> &OpRunInfo::GetAllWorkspaces() const {
  static std::vector<int64_t> value;
  return value;
}

void OpRunInfo::SetWorkspaces(const std::vector<int64_t> &workspaces) {
  (void)workspaces;
}

void OpRunInfo::InternelSetTiling(const ByteBuffer &value) {
  (void)value;
}

void OpRunInfo::AddTilingData(const ge::char_t *value, const size_t size) {
  (void)value;
  (void)size;
}

void OpRunInfo::AlignOffsetWith64() {
}

void* OpRunInfo::GetAddrBase(uint64_t& max_size) const {
  (void)max_size;
  return nullptr;
}

void OpRunInfo::SetAddrBaseOffset(const uint64_t size) {
  (void)size;
}

ByteBuffer &OpRunInfo::GetAllTilingData() {
  return tiling_data_;
}

const ByteBuffer &OpRunInfo::GetAllTilingData() const {
  return tiling_data_;
}
uint64_t OpRunInfo::GetTilingDataSize() const {
  return 0U;
}
void OpRunInfo::SetClearAtomic(const bool clear_atomic) {
  (void)clear_atomic;
}

bool OpRunInfo::GetClearAtomic() const {
  return true;
}

void OpRunInfo::SetTilingKey(const uint64_t &new_tiling_key) {
  (void)new_tiling_key;
}

uint64_t OpRunInfo::GetTilingKey() const {
  return 0U;
}

void OpRunInfo::ResetWorkspace() {
}

void OpRunInfo::ResetAddrBase(void *const addr_base, const uint64_t max_size) {
  (void)addr_base;
  (void)max_size;
}

void OpRunInfo::SetTilingCond(const int32_t tiling_cond) {
  (void)tiling_cond;
}

int32_t OpRunInfo::GetTilingCond() const {
  return 0;
}
}
}  // namespace optiling
