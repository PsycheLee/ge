/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "framework/common/ge_format_util.h"
#include "framework/executor/ge_executor.h"
#include "framework/generator/ge_generator.h"
#include "framework/common/profiling_definitions.h"
#include "framework/runtime/gert_api.h"
#include "framework/runtime/model_desc.h"
#include "framework/runtime/model_v2_executor.h"
#include "framework/runtime/stream_executor.h"
#include "framework/runtime/mem_allocator.h"
#include "framework/runtime/subscriber/global_dumper.h"
#include "framework/runtime/subscriber/global_profiler.h"
#include "framework/common/util.h"
#include "runtime/mem_allocator.h"

using namespace ge;
namespace gert {
StreamExecutor::~StreamExecutor() {}

StreamExecutor::StreamExecutor(ModelV2ExecutorBuilder *builder) {
  builder_ = builder;
}

ModelV2Executor *StreamExecutor::CreateAndLoad(rtStream_t stream, const gert::ModelExecuteArg &arg) {
  (void)stream;
  (void)arg;
  return nullptr;
}

ge::graphStatus StreamExecutor::Erase(rtStream_t stream) {
  (void)stream;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus LoadDataFromFile(const char *path, ge::ModelData &model_data) {
  (void)path;
  (void)model_data;
  return ge::GRAPH_SUCCESS;
}

std::unique_ptr<ModelV2Executor> LoadExecutorFromModelDataWithMem(const ge::ModelData &model_data,
                                                                  ge::graphStatus &error_code,
                                                                  const void *weight_ptr,
                                                                  const size_t weight_size) {
  (void)model_data;
  (void)error_code;
  (void)weight_ptr;
  (void)weight_size;
  return nullptr;
}

std::unique_ptr<ModelV2Executor> LoadExecutorFromFile(const char *file_path, ge::graphStatus &error_code) {
  (void)file_path;
  (void)error_code;
  return nullptr;
}

ge::graphStatus ModelV2Executor::Load() {
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelV2Executor::Load(const gert::ModelExecuteArg &arg) {
  (void)arg;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelV2Executor::Load(const gert::ModelExecuteArg &arg, const gert::ModelLoadArg &load_arg) {
  (void)arg;
  (void)load_arg;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelV2Executor::Execute(const gert::ModelExecuteArg &arg,
                                         Tensor **inputs, size_t input_num,
                                         Tensor **outputs, size_t output_num) {
  (void)arg;
  (void)inputs;
  (void)input_num;
  (void)outputs;
  (void)output_num;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelV2Executor::ExecuteSync(Tensor **inputs, size_t input_num,
                                             Tensor **outputs, size_t output_num) {
  (void)inputs;
  (void)input_num;
  (void)outputs;
  (void)output_num;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelV2Executor::UnLoad() {
  return ge::GRAPH_SUCCESS;
}

std::unique_ptr<ModelV2Executor> ModelV2Executor::Create(const ge::ExecuteGraphPtr &root_graph,
                                                         const std::shared_ptr<ge::GeRootModel> &root_model) {
  (void)root_graph;
  (void)root_model;
  return nullptr;
}

ge::Status ModelV2Executor::GetAippInfo(const uint32_t index, ge::AippConfigInfo &aipp_info) const {
  (void) index;
  (void) aipp_info;
  return ge::SUCCESS;
}

ge::Status ModelV2Executor::GetAippType(const uint32_t index, ge::InputAippType &aipp_type, size_t &aipp_index) const {
  (void) index;
  (void) aipp_type;
  (void) aipp_index;
  return ge::SUCCESS;
}

ge::Status ModelV2Executor::InitAipp(const ge::ComputeGraphPtr &root_graph) {
  (void) root_graph;
  return ge::SUCCESS;
}

std::unique_ptr<ModelV2Executor> LoadExecutorFromModelData(const ge::ModelData &model_data,
                                                           ge::graphStatus &error_code) {
  (void)model_data;
  (void)error_code;
  return nullptr;
}

std::unique_ptr<ModelV2Executor> LoadExecutorFromModelDataWithRtSession(const ge::ModelData &model_data,
                                                                        RtSession *const rt_session,
                                                                        ge::graphStatus &error_code) {
  (void)model_data;
  (void)rt_session;
  (void)error_code;
  return nullptr;
}

std::unique_ptr<ModelV2Executor> LoadExecutorFromModelData(const ge::ModelData &model_data,
                                                           const ExecutorOption &executor_option,
                                                           ge::graphStatus &error_code) {
  (void)model_data;
  (void)error_code;
  (void)executor_option;
  return nullptr;
}

std::unique_ptr<ModelV2Executor> LoadExecutorFromModelData(const ge::ModelData &model_data,
                                                           const ExecutorOption &executor_option,
                                                           StreamAllocator *const stream_allocator,
                                                           EventAllocator *const event_allocator,
                                                           NotifyAllocator *const notify_allocator,
                                                           ge::graphStatus &error_code) {
  (void)model_data;
  (void)error_code;
  (void)executor_option;
  (void)stream_allocator;
  (void)event_allocator;
  (void)notify_allocator;
  return nullptr;
}

std::unique_ptr<gert::StreamExecutor> LoadStreamExecutorFromModelData(const ge::ModelData &model_data,
                                                                      const void *weight_ptr,
                                                                      const size_t weight_size,
                                                                      ge::graphStatus &error_code) {
  (void)model_data;
  (void)weight_ptr;
  (void)weight_size;
  (void)error_code;
  return nullptr;
}

std::unique_ptr<gert::StreamExecutor> LoadStreamExecutorFromModelData(const ge::ModelData &model_data,
                                                                      const gert::LoweringOption &optimize_option,
                                                                      ge::graphStatus &error_code) {
  (void)model_data;
  (void)optimize_option;
  (void)error_code;
  return nullptr;
}

ge::graphStatus IsDynamicModel(const char *file_path, bool &is_dynamic_model) {
  (void)file_path;
  (void)is_dynamic_model;
  return ge::GRAPH_SUCCESS;
}

const ModelDesc &ModelV2Executor::GetModelDesc() const {
  auto ptr = new (std::nothrow) ModelDesc;
  return *ptr;
}

const ModelIoDesc *ModelDesc::GetInputDesc(size_t index) const {
  (void)index;
  return nullptr;
}

const ModelIoDesc *ModelDesc::GetAllInputsDesc(size_t &input_num) const {
  (void)input_num;
  return nullptr;
}

const ModelIoDesc *ModelDesc::GetOutputDesc(size_t index) const {
  (void)index;
  return nullptr;
}

const ModelIoDesc *ModelDesc::GetAllOutputsDesc(size_t &output_num) const {
  (void)output_num;
  return nullptr;
}

ge::graphStatus ModelDesc::GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &batch_info,
                                               int32_t &dynamic_type) const {
  (void)batch_info;
  (void)dynamic_type;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelDesc::GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order) const {
  (void)user_designate_shape_order;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ModelDesc::GetModelAttrs(std::vector<std::string> &dynamic_output_shape_info) const {
  (void)dynamic_output_shape_info;
  return ge::GRAPH_SUCCESS;
}

size_t ModelDesc::GetInputNum() const {
  return 1;
}

size_t ModelDesc::GetOutputNum() const {
  return 1;
}
size_t ModelDesc::GetReusableStreamNum() const {
  return 0;
}
void ModelDesc::SetReusableStreamNum(size_t stream_num) {
  (void)stream_num;
}
size_t ModelDesc::GetReusableEventNum() const {
  return 0;
}
void ModelDesc::SetReusableEventNum(size_t event_num) {
  (void)event_num;
}

void ModelDesc::SetReusableNotifyNum(size_t notify_num) {
  (void)notify_num;
}

size_t ModelDesc::GetReusableNotifyNum() const {
  return 0;
}

size_t ModelDesc::GetAttachedStreamNum() const {
  return 0;
}

void ModelDesc::SetAttachedStreamNum(size_t stream_num) {
  (void)stream_num;
}

int64_t ModelIoDesc::GetSize() const {
  return 0;
}

ge::Format ModelIoDesc::GetOriginFormat() const {
  return ge::FORMAT_NCHW;
}

const Shape &ModelIoDesc::GetOriginShape() const {
  auto shape = new (std::nothrow) Shape;
  return *shape;
}

const Shape &ModelIoDesc::GetStorageShape() const {
  auto shape = new (std::nothrow) Shape;
  return *shape;
}

const char *ModelIoDesc::GetName() const {
  return "";
}

int32_t ModelIoDesc::GetDataType() const {
  return 0;
}

const ShapeRange &ModelIoDesc::GetOriginShapeRange() const {
  auto range = new (std::nothrow) ShapeRange;
  return *range;
}

std::vector<std::pair<int64_t, int64_t>> ModelIoDesc::GetOriginShapeRangeVector() const {
  return std::vector<std::pair<int64_t, int64_t>>();
}

std::vector<std::pair<int64_t, int64_t>> ModelIoDesc::GetStorageShapeRangeVector() const {
  return std::vector<std::pair<int64_t, int64_t>>();
}

bool ModelIoDesc::IsShapeInRange(const Shape &shape) const {
  (void)shape;
  return true;
}

bool ModelIoDesc::IsOriginShapeInRange(const Shape &shape) const {
  (void)shape;
  return true;
}

const Shape &ModelIoDesc::GetAippShape() const {
  return aipp_shape_;
}

const Shape &ShapeRange::GetMin() const {
  return min_;
}
const Shape &ShapeRange::GetMax() const {
  return max_;
}

void GlobalDumper::OnGlobalDumperSwitch(void *ins, uint64_t enable_flags) {
  (void)ins;
  (void)enable_flags;
  return;
}

void GlobalDumper::AddExceptionInfo(const rtExceptionInfo &exception_data) {
  (void)exception_data;
  return;
}

ge::ExceptionDumper *GlobalDumper::MutableExceptionDumper() {
  return nullptr;
}

GlobalDumper::GlobalDumper() {}

GlobalProfilingWrapper::GlobalProfilingWrapper() {}

void GlobalProfilingWrapper::RegisterBuiltInString() {
}

std::unique_ptr<ge::Allocator> AllocatorFactory::Create(const TensorPlacement &placement) {
  (void)placement;
  return nullptr;
}

std::unique_ptr<ge::Allocator> AllocatorFactory::Create(const std::string &graph_name,
                                                        const TensorPlacement &placement) {
  (void)graph_name;
  (void)placement;
  return nullptr;
}

ge::Allocator *Allocators::GetAllocator(const TensorPlacement &placement, const size_t &usage) {
  (void)placement;
  (void)usage;
  return nullptr;
}
ge::graphStatus Allocators::SetAllocator(const TensorPlacement &placement, const size_t &usage,
                                         std::shared_ptr<ge::Allocator> &allocator) {
  (void)placement;
  (void)usage;
  (void)allocator;
  return ge::SUCCESS;
}
}
