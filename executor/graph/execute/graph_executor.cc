/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/execute/graph_executor.h"

#include "graph/ge_context.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/load/model_manager/model_utils.h"
#include "graph/load/model_manager/model_manager.h"
#include "common/profiling/profiling_manager.h"
#include "common/thread_pool.h"

namespace {
constexpr size_t kMemAlignment = 64U;
}
namespace ge {
using Uint32Pair = std::pair<uint32_t, uint32_t>;

Status GraphExecutor::SetDynamicSize(const uint32_t model_id, const std::vector<uint64_t> &batch_num,
                                     const int32_t dynamic_type) {
  const auto ret = ModelManager::GetInstance().SetDynamicSize(model_id, batch_num, dynamic_type);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Set][DynamicSize] failed, model_id:%u", model_id);
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::PrepareInputOutputData(const std::vector<GeTensor> &input_tensor, InputData &graph_input_data,
                                             std::vector<GeTensor> &output_tensor, OutputData &graph_output_data,
                                             const std::vector<InputOutputDescInfo> &output_desc) const {
  // Preprocessing input data
  graph_input_data.index = 0U;
  graph_input_data.timeout = 0U;
  graph_input_data.timestamp = 0U;

  for (auto &tensor : input_tensor) {
    DataBuffer buffer;
    buffer.data = const_cast<uint8_t *>(tensor.GetData().GetData());
    buffer.length = tensor.GetData().size();
    buffer.placement = static_cast<uint32_t>(tensor.GetTensorDesc().GetPlacement());
    graph_input_data.blobs.push_back(std::move(buffer));
    graph_input_data.shapes.emplace_back(tensor.GetTensorDesc().GetShape().GetDims());
  }

  output_tensor.resize(output_desc.size());
  for (size_t i = 0UL; i < output_desc.size(); ++i) {
    output_tensor[i].MutableTensorDesc().SetShape(GeShape(output_desc[i].shape_info.dims));
    output_tensor[i].MutableTensorDesc().SetDataType(static_cast<DataType>(output_desc[i].data_type));
    if (output_tensor[i].GetTensorDesc().GetPlacement() == kPlacementDevice) {
      GE_ASSERT_TRUE(output_tensor[i].GetData().GetData() != nullptr);
    } else {
      const auto aligned_ptr = MakeShared<AlignedPtr>(output_desc[i].size, kMemAlignment);
      GE_ASSERT_NOTNULL(aligned_ptr);
      (void)output_tensor[i].SetData(aligned_ptr, output_desc[i].size);
    }

    DataBuffer buffer;
    buffer.data = output_tensor[i].MutableData().GetData();
    buffer.length = output_tensor[i].GetData().size();
    buffer.placement = output_tensor[i].GetTensorDesc().GetPlacement();
    graph_output_data.blobs.push_back(std::move(buffer));
  }
  return SUCCESS;
}

Status GraphExecutor::SyncMultiExecuteModel(const GeRootModelPtr &ge_root_model,
                                            const std::vector<GeTensor> &input_tensor,
                                            std::vector<GeTensor> &output_tensor) {
  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  GE_CHECK_NOTNULL(ge_root_model);
  const auto root_graph = ge_root_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  std::vector<NamedAttrs> deploy_info;
  if ((!AttrUtils::GetListNamedAttrs(root_graph, ATTR_NAME_DEPLOY_INFO, deploy_info)) || deploy_info.empty()) {
    REPORT_CALL_ERROR("E19999", "Sync execute model fail, graph %s has invalid deploy attr %s",
                      root_graph->GetName().c_str(), ATTR_NAME_DEPLOY_INFO.c_str());
    GELOGE(FAILED, "[SyncMultiExecuteModel] graph %s has invalid deploy attr %s", root_graph->GetName().c_str(),
           ATTR_NAME_DEPLOY_INFO.c_str());
    return FAILED;
  }

  const auto &model = ModelManager::GetInstance().GetModel(GetExecuteModelId(ge_root_model));
  GE_CHECK_NOTNULL(model);
  const uint32_t device_id = model->GetDeviceId();
  std::vector<size_t> deploy_id;
  const auto thread_instances_size = ModelUtils::GetDeployNum(ge_root_model, deploy_id, device_id);
  const auto model_ids = ge_root_model->GetAllModelId();
  if (model_ids.size() != thread_instances_size) {
    GELOGE(FAILED,
           "[SyncMultiExecuteModel] something wrong, attr deploy numbers %zu should be equal to loaded models %zu",
           thread_instances_size, model_ids.size());
    return FAILED;
  }

  ThreadPool executor(static_cast<uint32_t>(thread_instances_size));
  std::vector<std::future<Status>> vector_future;
  std::vector<std::vector<GeTensor>> graph_inputs;
  graph_inputs.reserve(thread_instances_size);
  std::vector<std::vector<GeTensor>> output_tensor_no_use(thread_instances_size);
  for (size_t i = 0UL; i < thread_instances_size; ++i) {
    std::vector<GeTensorPtr> attr_inputs;
    graph_inputs.push_back(input_tensor);
    if (AttrUtils::MutableListTensor(deploy_info[i], ATTR_NAME_DEPLOY_GRAPH_INPUTS, attr_inputs)) {
      for (const auto &ge_tensor_ptr : attr_inputs) {
        graph_inputs[i].push_back(*ge_tensor_ptr);
      }
    }
    SyncExecuteModelFunc execute_model_func(&GraphExecutor::SyncExecuteModel);
    std::future<Status> f;
    bool need_return_result = false;
    if ((AttrUtils::GetBool(deploy_info[i], ATTR_NAME_DEPLOY_NEED_RETURN_RESULT, need_return_result) &&
        need_return_result)) {
      GELOGI("[SyncMultiExecuteModel] model[%u] will return result.", model_ids[i]);
      f = executor.commit(execute_model_func, this, model_ids[i], cref(graph_inputs[i]),
                          ref(output_tensor), ErrorManager::GetInstance().GetErrorManagerContext());
    } else {
      f = executor.commit(execute_model_func, this, model_ids[i], cref(graph_inputs[i]),
                          ref(output_tensor_no_use[i]), ErrorManager::GetInstance().GetErrorManagerContext());
    }
    if (!f.valid()) {
      GELOGE(FAILED, "[Call][Commit] failed, Future is invalid");
      return FAILED;
    }
    vector_future.emplace_back(std::move(f));
  }

  Status last_status = SUCCESS;
  for (size_t i = 0UL; i < vector_future.size(); ++i) {
    const Status ret_status = vector_future[i].get();
    if (ret_status != SUCCESS) {
      REPORT_CALL_ERROR("E19999", " Execute multi model %zu  failed", i);
      GELOGE(ret_status, "[SyncMultiExecuteModel] Execute multi model[%zu] failed", i);
      last_status = ret_status;
    }
  }
  return last_status;
}

Status GraphExecutor::SyncExecuteModel(const uint32_t model_id, const std::vector<GeTensor> &input_tensor,
                                       std::vector<GeTensor> &output_tensor,
                                       const error_message::Context &error_context) const {
  ErrorManager::GetInstance().SetErrorContext(error_context);
  if (ModelManager::GetInstance().IsDynamicShape(model_id)) {
    GELOGI("[ExecuteGraph] SyncExecuteModel via dynamic shape model executor, modelId=%u", model_id);
    return ModelManager::GetInstance().SyncExecuteModel(model_id, input_tensor, output_tensor);
  }

  // Prepare input and output
  std::vector<InputOutputDescInfo> inputs_desc;
  std::vector<InputOutputDescInfo> output_desc;

  GELOGI("[ExecuteGraph] GetInputOutputDescInfo via new ome begin, modelId=%u.", model_id);
  Status ret = GetInputOutputDescInfo(model_id, inputs_desc, output_desc);
  if (ret != SUCCESS) {
    GELOGE(GE_GRAPH_GET_IN_OUT_FAILED, "[Get][InputOutputDescInfo] failed, modelId=%u.", model_id);
    return GE_GRAPH_GET_IN_OUT_FAILED;
  }

  InputData input_data;
  OutputData output_data;
  input_data.model_id = model_id;
  ret = PrepareInputOutputData(input_tensor, input_data, output_tensor, output_data, output_desc);
  if (ret != SUCCESS) {
    GELOGE(GE_GRAPH_PREPARE_FAILED, "[Prepare][InputData] failed, modelId=%u.", model_id);
    return GE_GRAPH_PREPARE_FAILED;
  }
  // Run mode synchronize
  GELOGI("[ExecuteGraph] SyncExecuteModel via new ome begin.");
  GE_CHK_STATUS_RET_NOLOG(ModelManager::GetInstance().SyncExecuteModel(input_data, output_data, output_tensor));
  GELOGI("[GraphExecutor] execute model success, modelId=%u.", model_id);

  return SUCCESS;
}

Status GraphExecutor::ExecuteGraph(const GraphId graph_id, const GeRootModelPtr &ge_root_model,
                                   const std::vector<GeTensor> &input_tensor, std::vector<GeTensor> &output_tensor) {
  GE_CHECK_NOTNULL(ge_root_model);
  GE_CHK_STATUS_RET_NOLOG(ModelManager::GetInstance().ModelSubscribe(graph_id));
  std::vector<NamedAttrs> deploy_info;
  Status ret = SUCCESS;
  if (AttrUtils::GetListNamedAttrs(ge_root_model->GetRootGraph(), ATTR_NAME_DEPLOY_INFO, deploy_info)) {
    ret = SyncMultiExecuteModel(ge_root_model, input_tensor, output_tensor);
  } else {
    ret = SyncExecuteModel(ge_root_model->GetModelId(), input_tensor, output_tensor,
                           ErrorManager::GetInstance().GetErrorManagerContext());
  }
  if (ret != SUCCESS) {
    GELOGE(GE_GRAPH_SYNC_MODEL_FAILED, "[SyncExecute][Model] Error! graph id:%u", graph_id);
    return GE_GRAPH_SYNC_MODEL_FAILED;
  }
  return SUCCESS;
}

Status GraphExecutor::ExecuteGraphAsync(const GeRootModelPtr &ge_root_model, const std::shared_ptr<RunArgs> &args) {
  GraphId graph_id = args->graph_id;
  GELOGI("[GraphExecutor] Start to async execute graph, graph_id=%u", graph_id);
  GE_CHECK_NOTNULL(ge_root_model);
  GE_CHK_STATUS_RET_NOLOG(ModelManager::GetInstance().ModelSubscribe(graph_id));
  std::vector<NamedAttrs> deploy_info;
  Status ret = SUCCESS;
  if (AttrUtils::GetListNamedAttrs(ge_root_model->GetRootGraph(), ATTR_NAME_DEPLOY_INFO, deploy_info)) {
    ret = AsyncMultiExecuteModel(ge_root_model, args->input_tensor, args->callback);
  } else {
    ret = AsyncExecuteModelArgsPtr(ge_root_model, GetExecuteModelId(ge_root_model), args,
                                   ErrorManager::GetInstance().GetErrorManagerContext());
  }
  if (ret != SUCCESS) {
    GELOGE(GE_GRAPH_SYNC_MODEL_FAILED, "[AsyncExecute][Model] Error! graph id:%u", graph_id);
    return GE_GRAPH_SYNC_MODEL_FAILED;
  }

  GELOGI("[GraphExecutor] Async execute graph success, graph_id=%u", graph_id);
  return SUCCESS;
}

Status GraphExecutor::ExecuteGraphAsync(const GraphId graph_id, const GeRootModelPtr &ge_root_model,
                                        const std::vector<Tensor> &input_tensor,
                                        const RunAsyncCallback& callback) {
  GELOGI("[GraphExecutor] Start to async execute graph, graph_id=%u", graph_id);
  GE_CHECK_NOTNULL(ge_root_model);
  GE_CHK_STATUS_RET_NOLOG(ModelManager::GetInstance().ModelSubscribe(graph_id));
  std::vector<NamedAttrs> deploy_info;
  Status ret = SUCCESS;
  if (AttrUtils::GetListNamedAttrs(ge_root_model->GetRootGraph(), ATTR_NAME_DEPLOY_INFO, deploy_info)) {
    ret = AsyncMultiExecuteModel(ge_root_model, input_tensor, callback);
  } else {
    ret = AsyncExecuteModel(ge_root_model, GetExecuteModelId(ge_root_model), input_tensor,
                            ErrorManager::GetInstance().GetErrorManagerContext(), callback);
  }
  if (ret != SUCCESS) {
    GELOGE(GE_GRAPH_SYNC_MODEL_FAILED, "[AsyncExecute][Model] Error! graph id:%u", graph_id);
    return GE_GRAPH_SYNC_MODEL_FAILED;
  }

  GELOGI("[GraphExecutor] Async execute graph success, graph_id=%u", graph_id);
  return SUCCESS;
}

Status GraphExecutor::ExecuteGraphWithStream(const GraphId graph_id,
                                             rtStream_t const stream,
                                             const GeRootModelPtr &ge_root_model,
                                             const std::vector<gert::Tensor> &input_tensor,
                                             std::vector<gert::Tensor> &output_tensor) const {
  GELOGI("[GraphExecutor] Start to execute graph with stream, graph id = %u, stream = %p.", graph_id, stream);
  GE_CHECK_NOTNULL(ge_root_model);
  const auto model_id = ge_root_model->GetModelId();
  const auto ret =
      ModelManager::GetInstance().ExecuteModelWithStreamAsync(model_id, input_tensor, output_tensor, stream);
  if (ret != SUCCESS) {
    return ret;
  }

  GELOGI("[GraphExecutor] Async execute graph with stream success graph id = %u, stream = %p.", graph_id, stream);
  return SUCCESS;
}

Status GraphExecutor::ExecuteGraphWithStream(const GraphId graph_id,
                                             rtStream_t const stream,
                                             const GeRootModelPtr &ge_root_model,
                                             const std::vector<GeTensor> &input_tensor,
                                             std::vector<GeTensor> &output_tensor) const {
  GELOGI("[GraphExecutor] Start to execute graph with stream, graph id = %u, stream = %p.", graph_id, stream);
  GE_CHECK_NOTNULL(ge_root_model);
  const auto model_id = ge_root_model->GetModelId();
  const auto ret =
      ModelManager::GetInstance().ExecuteModelWithStreamAsync(model_id, input_tensor, output_tensor, stream);
  if (ret != SUCCESS) {
    return ret;
  }

  GELOGI("[GraphExecutor] Async execute graph with stream success graph id = %u, stream = %p.", graph_id, stream);
  return SUCCESS;
}

uint32_t GraphExecutor::GetExecuteModelId(const GeRootModelPtr &ge_root_model) {
  const std::vector<uint32_t> &model_ids = ge_root_model->GetAllModelId();
  if (model_ids.empty()) {
    return kInvalidModelId;
  }
  if (model_ids.size() == 1U) {
    return ge_root_model->GetModelId();
  }

  uint32_t ret_model_id = kInvalidModelId;
  uint32_t min_load = std::numeric_limits<uint32_t>::max();
  for (uint32_t model_id : model_ids) {
    const uint32_t input_load = ModelManager::GetInstance().GetDataInputerSize(model_id);
    const uint32_t running_load = ModelManager::GetInstance().GetRunningFlag(model_id);
    const uint32_t load = input_load + running_load;
    if (load <= min_load) {
      min_load = load;
      ret_model_id = model_id;
    }
  }
  return ret_model_id;
}

Status GraphExecutor::AsyncMultiExecuteModel(const GeRootModelPtr &ge_root_model, const std::vector<Tensor> &inputs,
                                             const RunAsyncCallback &callback) {
  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  // get deploy number of model instance
  GE_CHECK_NOTNULL(ge_root_model);
  const auto root_graph = ge_root_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  std::vector<NamedAttrs> deploy_info;
  if ((!AttrUtils::GetListNamedAttrs(root_graph, ATTR_NAME_DEPLOY_INFO, deploy_info)) || deploy_info.empty()) {
    REPORT_CALL_ERROR("E19999", "Async execute model fail, graph %s has invalid deploy attr %s",
                      root_graph->GetName().c_str(), ATTR_NAME_DEPLOY_INFO.c_str());
    GELOGE(FAILED, "[AsyncMultiExecuteModel] graph %s has invalid deploy attr %s", root_graph->GetName().c_str(),
           ATTR_NAME_DEPLOY_INFO.c_str());
    return FAILED;
  }

  const auto &model = ModelManager::GetInstance().GetModel(GetExecuteModelId(ge_root_model));
  GE_CHECK_NOTNULL(model);
  const uint32_t device_id = model->GetDeviceId();
  std::vector<size_t> deploy_id;
  const auto thread_instances_size = ModelUtils::GetDeployNum(ge_root_model, deploy_id, device_id);
  const auto model_ids = ge_root_model->GetAllModelId();
  if (model_ids.size() != thread_instances_size) {
    GELOGE(FAILED,
           "[AsyncMultiExecuteModel] something wrong, attr deploy numbers %zu should be equal to loaded models %zu",
           thread_instances_size, model_ids.size());
    return FAILED;
  }

  ThreadPool executor(static_cast<uint32_t>(thread_instances_size));
  std::vector<std::future<Status>> vector_future;
  std::vector<std::vector<Tensor>> graph_inputs;
  graph_inputs.reserve(thread_instances_size);
  for (size_t i = 0U; i < thread_instances_size; ++i) {
    graph_inputs.push_back(inputs);
    std::vector<GeTensorPtr> attr_inputs;
    if (AttrUtils::MutableListTensor(deploy_info[i], ATTR_NAME_DEPLOY_GRAPH_INPUTS, attr_inputs)) {
      for (const auto &ge_tensor_ptr : attr_inputs) {
        graph_inputs[i].push_back(TensorAdapter::AsTensor(*ge_tensor_ptr));
      }
    }
    AsyncExecuteModelFunc execute_model_func(&GraphExecutor::AsyncExecuteModel);
    std::future<Status> f;
    bool need_return_result = false;
    if ((AttrUtils::GetBool(deploy_info[i], ATTR_NAME_DEPLOY_NEED_RETURN_RESULT, need_return_result) &&
        need_return_result)) {
      f = executor.commit(execute_model_func, this, ge_root_model, model_ids[i], cref(graph_inputs[i]),
                          ErrorManager::GetInstance().GetErrorManagerContext(), cref(callback));
    } else {
      const RunAsyncCallback callback_stub = [](Status status, std::vector<Tensor> &tensors) {
        (void)status;
        (void)tensors;
      };
      f = executor.commit(execute_model_func, this, ge_root_model, model_ids[i], cref(graph_inputs[i]),
                          ErrorManager::GetInstance().GetErrorManagerContext(), cref(callback_stub));
    }
    if (!f.valid()) {
      GELOGE(FAILED, "[Call][Commit] failed, Future is invalid");
      return FAILED;
    }
    vector_future.emplace_back(std::move(f));
  }
  for (size_t i = 0U; i < vector_future.size(); ++i) {
    const Status ret_status = vector_future[i].get();
    if (ret_status != SUCCESS) {
      REPORT_CALL_ERROR("E19999", " Execute multi model %zu  failed", i);
      GELOGE(ret_status, "[AsyncMultiExecuteModel] Execute multi model[%zu] failed", i);
      return ret_status;
    }
  }
  return SUCCESS;
}

Status GraphExecutor::AsyncExecuteModelArgsPtr(const GeRootModelPtr &ge_root_model, const uint32_t model_id,
                                               const std::shared_ptr<RunArgs> &args,
                                               const error_message::Context &error_context) const {
  ErrorManager::GetInstance().SetErrorContext(error_context);
  if (model_id == kInvalidModelId) {
    GELOGE(INTERNAL_ERROR, "No valid model id.");
    return INTERNAL_ERROR;
  }
  try {
    GELOGI("RunAsync begin.model_id %u", model_id);
    if (ModelManager::GetInstance().SetCallbackHybridLoad(model_id, ge_root_model, args->callback) != SUCCESS) {
      GELOGE(FAILED, "[Set][CallBack] for model fail, model_id %u", model_id);
      return FAILED;
    }

    const auto ret = ModelManager::GetInstance().DataInputTensor(model_id, args);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Call][DataInputTensor] RunAsync: DataInput fail, model_id %u", model_id);
      return ret;
    }

    GELOGI("RunAsync success.");
  } catch (std::bad_alloc &) {
    REPORT_INNER_ERROR("E19999", "Bad memory allocation exception occur failed, model_id %u", model_id);
    GELOGE(MEMALLOC_FAILED, "[Run][Async] failed, bad memory allocation occur, model_id %u", model_id);
    return MEMALLOC_FAILED;
  } catch (...) {
    REPORT_INNER_ERROR("E19999", "Some exceptions occur failed, model_id %u", model_id);
    GELOGE(FAILED, "[Run][Async] failed, some exceptions occur, model_id %u", model_id);
    return FAILED;
  }

  return SUCCESS;
}

Status GraphExecutor::AsyncExecuteModel(const GeRootModelPtr &ge_root_model, const uint32_t model_id,
                                        const std::vector<Tensor> &inputs,
                                        const error_message::Context &error_context,
                                        const RunAsyncCallback &callback) const {
  ErrorManager::GetInstance().SetErrorContext(error_context);
  if (model_id == kInvalidModelId) {
    GELOGE(INTERNAL_ERROR, "No valid model id.");
    return INTERNAL_ERROR;
  }
  try {
    GELOGI("RunAsync begin.model_id %u", model_id);
    if (ModelManager::GetInstance().SetCallback(model_id, ge_root_model, callback) != SUCCESS) {
      GELOGE(FAILED, "[Set][CallBack] for model fail, model_id %u", model_id);
      return FAILED;
    }

    const auto ret = ModelManager::GetInstance().DataInputTensor(model_id, inputs);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Call][DataInputTensor] RunAsync: DataInput fail, model_id %u", model_id);
      return ret;
    }

    GELOGI("RunAsync success.");
  } catch (std::bad_alloc &) {
    REPORT_INNER_ERROR("E19999", "Bad memory allocation exception occur failed, model_id %u", model_id);
    GELOGE(MEMALLOC_FAILED, "[Run][Async] failed, bad memory allocation occur, model_id %u", model_id);
    return MEMALLOC_FAILED;
  } catch (...) {
    REPORT_INNER_ERROR("E19999", "Some exceptions occur failed, model_id %u", model_id);
    GELOGE(FAILED, "[Run][Async] failed, some exceptions occur, model_id %u", model_id);
    return FAILED;
  }

  return SUCCESS;
}

Status GraphExecutor::GetInputOutputDescInfo(const uint32_t model_id, std::vector<InputOutputDescInfo> &input_desc,
                                             std::vector<InputOutputDescInfo> &output_desc) {
  try {
    const auto ret = ModelManager::GetInstance().GetInputOutputDescInfo(model_id, input_desc, output_desc);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Get][InputOutputDescInfo] failed, model_id:%u.", model_id);
      return ret;
    }
  } catch (std::bad_alloc &) {
    REPORT_INNER_ERROR("E19999", "Bad memory allocation exception occur failed, model_id:%u.", model_id);
    GELOGE(MEMALLOC_FAILED, "[Get][InputOutputDescInfo] failed, bad memory allocation occur, model_id:%u.", model_id);
    return MEMALLOC_FAILED;
  } catch (...) {
    REPORT_INNER_ERROR("E19999", "Some exceptions occur failed, model_id:%u.", model_id);
    GELOGE(FAILED, "[Get][InputOutputDescInfo] failed, some exceptions occur, model_id:%u.", model_id);
    return FAILED;
  }

  return SUCCESS;
}

Status GraphExecutor::GetInputOutputDescInfo(const uint32_t model_id, std::vector<InputOutputDescInfo> &input_desc,
                                             std::vector<InputOutputDescInfo> &output_desc,
                                             std::vector<uint32_t> &input_formats, std::vector<uint32_t> &out_formats,
                                             const bool new_model_desc) {
  try {
    const auto ret = ModelManager::GetInstance().GetInputOutputDescInfo(model_id, input_desc, output_desc,
                                                                        input_formats, out_formats, new_model_desc);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Get][InputOutputDescInfo] failed, model_id:%u.", model_id);
      return ret;
    }
  } catch (std::bad_alloc &) {
    REPORT_INNER_ERROR("E19999", "Bad memory allocation exception occur failed, model_id:%u.", model_id);
    GELOGE(MEMALLOC_FAILED, "[Get][InputOutputDescInfo] failed, bad memory allocation occur, model_id:%u.", model_id);
    return MEMALLOC_FAILED;
  } catch (...) {
    REPORT_INNER_ERROR("E19999", "Some exceptions occur failed, model_id:%u.", model_id);
    GELOGE(FAILED, "[Get][InputOutputDescInfo] failed, some exceptions occur, model_id:%u.", model_id);
    return FAILED;
  }

  return SUCCESS;
}
/// @ingroup ge
/// @brief Get dynamic batch_info
/// @param [in] model_id
/// @param [out] batch_info
/// @param [out] dynamic_type
/// @return execute result
Status GraphExecutor::GetDynamicBatchInfo(const uint32_t model_id, std::vector<std::vector<int64_t>> &batch_info,
                                          int32_t &dynamic_type) {
  const auto ret = ModelManager::GetInstance().GetDynamicBatchInfo(model_id, batch_info, dynamic_type);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][DynamicBatchInfo] failed, model_id:%u.", model_id);
    return ret;
  }
  return SUCCESS;
}

/// @ingroup ge
/// @brief Get combined dynamic dims info
/// @param [in] model_id
/// @param [out] batch_info
/// @return execute result
Status GraphExecutor::GetCombinedDynamicDims(const uint32_t model_id, std::vector<std::vector<int64_t>> &batch_info) {
  const auto ret = ModelManager::GetInstance().GetCombinedDynamicDims(model_id, batch_info);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Call][GetCombinedDynamicDims] failed, model_id:%u.", model_id);
    return ret;
  }
  return SUCCESS;
}

/// @ingroup ge
/// @brief Get user designate shape order
/// @param [in] model_id
/// @param [out] user_input_shape_order
/// @return execute result
Status GraphExecutor::GetUserDesignateShapeOrder(const uint32_t model_id,
                                                 std::vector<std::string> &user_input_shape_order) {
  const auto ret = ModelManager::GetInstance().GetUserDesignateShapeOrder(model_id, user_input_shape_order);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][UserDesignateShapeOrder] failed, model_id:%u.", model_id);
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::GetCurrentShape(const uint32_t model_id, std::vector<int64_t> &batch_info,
                                      int32_t &dynamic_type) {
  const auto ret = ModelManager::GetInstance().GetCurrentShape(model_id, batch_info, dynamic_type);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][CurShape] failed, model_id:%u", model_id);
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::GetNodeAttr(const uint32_t model_id, const std::string &op_name, const std::string &attr_name,
                                  std::string &attr_value) {
  const auto ret = ModelManager::GetInstance().GetNodeAttr(model_id, op_name, attr_name, attr_value);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][OpAttr]Get op:%s attr:%s failed.", op_name.c_str(), attr_name.c_str());
    REPORT_CALL_ERROR("E19999", "Get op:%s attr:%s failed.", op_name.c_str(), attr_name.c_str());
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::GetOutputShapeInfo(const uint32_t model_id, std::vector<std::string> &dynamic_output_shape_info) {
  const auto ret = ModelManager::GetInstance().GetOutputShapeInfo(model_id, dynamic_output_shape_info);
  if (ret != SUCCESS) {
    GELOGE(FAILED, "[Get][ModelAttr] failed, model_id:%u", model_id);
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::GetAippInfo(const uint32_t model_id, const uint32_t index, AippConfigInfo &aipp_info) {
  const auto ret = ModelManager::GetInstance().GetAippInfo(model_id, index, aipp_info);
  if (ret != SUCCESS) {
    GELOGW("GetAIPPInfo is not success.");
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::GetAippType(const uint32_t model_id, const uint32_t index, InputAippType &type,
                                  size_t &aipp_index) {
  const auto ret = ModelManager::GetInstance().GetAippType(model_id, index, type, aipp_index);
  if (ret != SUCCESS) {
    GELOGW("Get aipp type is not success.");
    return ret;
  }
  return SUCCESS;
}

Status GraphExecutor::GetOrigInputInfo(const uint32_t model_id, const uint32_t index,
                                       OriginInputInfo &orig_input_info) {
  const auto ret = ModelManager::GetInstance().GetOrigInputInfo(model_id, index, orig_input_info);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][OrigInputInfo] failed, model_id:%u, index:%u.", model_id, index);
    return ret;
  }

  return SUCCESS;
}

Status GraphExecutor::GetAllAippInputOutputDims(const uint32_t model_id, const uint32_t index,
                                                std::vector<InputOutputDims> &input_dims,
                                                std::vector<InputOutputDims> &output_dims) {
  const auto ret = ModelManager::GetInstance().GetAllAippInputOutputDims(model_id, index, input_dims, output_dims);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][AllAippInputOutputDims] failed, model_id:%u, index:%u.", model_id, index);
    return ret;
  }

  return SUCCESS;
}

Status GraphExecutor::GetOpDescInfo(const uint32_t device_id, const uint32_t stream_id, const uint32_t task_id,
                                    OpDescInfo &op_desc_info) {
  const auto ret = ModelManager::GetInstance().GetOpDescInfo(device_id, stream_id, task_id, op_desc_info);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][OpDescInfo] failed, device_id:%u, stream_id:%u, task_id:%u.",
           device_id, stream_id, task_id);
    return ret;
  }
  return SUCCESS;
}
}  // namespace ge
