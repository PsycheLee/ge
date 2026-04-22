/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// #include "acl/acl_mdl.h"
// #include "acl/acl_rt.h"
// #include <vector>
// #include <mutex>
// #include <string>
// #include <queue>
// #include "securec.h"
// #include "acl/acl_base.h"
// #include "executor/ge_executor.h"
// #include "common/log_inner.h"
// #include "graph/tensor.h"
// #include "graph/types.h"
// #include "exe_graph/runtime/tensor.h"
// #include "exe_graph/runtime/shape.h"
// #include "model_desc_internal.h"
// #include "error_codes_inner.h"
// #include "common/prof_api_reg.h"
// #include "framework/runtime/model_v2_executor.h"
// #include "framework/runtime/om2_model_executor.h"
// #include "framework/runtime/gert_api.h"
// #include "framework/runtime/subscriber/global_profiler.h"
// #include "utils/math_utils.h"
// #include "utils/string_utils.h"
// #include "model_config.h"
// #include "acl_resource_manager.h"
// #include "graph/ge_local_context.h"
// #include "graph/ge_context.h"
// #include "graph/def_types.h"
// #include "types/tensor_desc_internal.h"
// #include "types/data_buffer_internal.h"
// #include "acl_model_impl.h"

// namespace {
// constexpr size_t MIN_OUTPUT_SHAPE_INFO_SIZE = 2U;
// constexpr size_t MAX_OUTPUT_SHAPE_INFO_SIZE = MIN_OUTPUT_SHAPE_INFO_SIZE + static_cast<size_t>(ACL_MAX_DIM_CNT);
// constexpr size_t DYNAMIC_BATCH_SIZE = 1U;
// constexpr size_t DYNAMIC_HW_SIZE = 2U;
// constexpr size_t TENSOR_NAME_ATTR_NUM = 5U;
// constexpr int32_t DEFAULT_SYNC_TIMEOUT = -1;
// constexpr uint16_t kStartTag = 0U;
// constexpr uint16_t kEndTag = 1U;
// constexpr const char_t *TENSOR_NAME_PREFIX = "acl";
// constexpr const char_t *TENSOR_INPUT_STR = "input";
// constexpr const char_t *TENSOR_OUTPUT_STR = "output";
// constexpr const char_t *MODEL_ID_STR = "modelId";
// constexpr const char_t *OPTION_EXEC_REUSE_ZERO_COPY_MEMORY = "ge.exec.reuseZeroCopyMemory";
//
// std::mutex aclmdlGetOpAttrMutex;
// std::mutex aclmdlBundleMutex;
//
// enum class DimsType : std::uint8_t {
//     DIMS_TYPE_V1 = 0,
//     DIMS_TYPE_V2
// };
//
// enum class TensorType : std::uint8_t {
//     INPUT_TENSOR_TYPE = 0,
//     OUTPUT_TENSOR_TYPE
// };
//
// const std::unordered_set<aclmdlConfigAttr> kOm2SupportedLoadConfigOpts = {
//     ACL_MDL_LOAD_TYPE_SIZET,
//     ACL_MDL_PATH_PTR,
//     ACL_MDL_MEM_ADDR_PTR,
//     ACL_MDL_MEM_SIZET,
//     ACL_MDL_WEIGHT_ADDR_PTR,
//     ACL_MDL_WEIGHT_SIZET,
//     ACL_MDL_WORKSPACE_ADDR_PTR,
//     ACL_MDL_WORKSPACE_SIZET
// };
//
// aclError aclmdlCheckQueueParam(const uint32_t *const inputQ, const size_t inputQNum, const uint32_t *const outputQ,
//                                 const size_t outputQNum) {
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(inputQ);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(outputQ);
//     if ((inputQNum == 0U) || (outputQNum == 0U)) {
//         ACL_LOG_INNER_ERROR("[Check][QNum]inputQNum[%zu] or outputQNum[%zu] is invalid, can't be zero",
//                             inputQNum, outputQNum);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//     return ACL_SUCCESS;
// }
//
// ge::ModelLoadArg ConstructGeModelLoadArg(void *devPtr, size_t memSize, void *weightPtr, size_t weightSize,
//     gert::RtSession *rtSession = nullptr, const std::vector<ge::FileConstantMem> &fileConstantMems = {},
//     const bool need_clear_dfx_cache = false) {
//     ge::ModelLoadArg loadArgs;
//     loadArgs.dev_ptr = devPtr;
//     loadArgs.mem_size = memSize;
//     loadArgs.weight_ptr = weightPtr;
//     loadArgs.weight_size = weightSize;
//     loadArgs.rt_session = rtSession;
//     loadArgs.file_constant_mems = fileConstantMems;
//     loadArgs.need_clear_dfx_cache = need_clear_dfx_cache;
//     return loadArgs;
// }
//
// aclError SetOm2ModelLoadArgDevice(gert::Om2ModelLoadArg &loadArgs) {
//     int32_t deviceId = -1;
//     const auto ret = aclrtGetDevice(&deviceId);
//     if ((ret != ACL_SUCCESS) || (deviceId < 0)) {
//         ACL_LOG_ERROR("[OM2][GetDevice] aclrtGetDevice failed, ret[%u], deviceId[%d]", ret, deviceId);
//         return ret == ACL_SUCCESS ? ACL_ERROR_INVALID_PARAM : ret;
//     }
//     loadArgs.device_id = deviceId;
//     return ACL_SUCCESS;
// }
//
// aclError CheckOm2UserLoadConfigOptValid(const aclmdlConfigHandle* handle) {
//     ACL_REQUIRES_NOT_NULL(handle);
//     for (const aclmdlConfigAttr& attr : handle->attrState) {
//         if (kOm2SupportedLoadConfigOpts.find(attr) == kOm2SupportedLoadConfigOpts.end()) {
//             ACL_LOG_ERROR("[Check][ConfigOpt]config opt [%d] is not supported in om2",  static_cast<int>(attr));
//             return ACL_ERROR_INVALID_PARAM;
//         }
//     }
//     return ACL_SUCCESS;
// }
//
// aclError ConstructOm2ModelLoadArg(void *workPtr, size_t workSize, void *weightPtr, size_t weightSize,
//     gert::Om2ModelLoadArg &loadArgs, gert::RtSession *rtSession = nullptr,
//     const std::vector<ge::FileConstantMem> &fileConstantMems = {}) {
//     loadArgs = {};
//     loadArgs.work_ptr = workPtr;
//     loadArgs.work_size = workSize;
//     loadArgs.weight_ptr = weightPtr;
//     loadArgs.weight_size = weightSize;
//     loadArgs.rt_session = rtSession;
//     loadArgs.file_constant_mems = fileConstantMems;
//     return SetOm2ModelLoadArgDevice(loadArgs);
// }
// }

aclmdlDesc *aclmdlCreateDescImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDescImplV2(aclmdlDesc *modelDesc)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

// namespace acl {
// static gert::Shape ConstructRtShapeFromShape(const ge::Shape &geShape) {
//     gert::Shape rtShape;
//     rtShape.SetDimNum(geShape.GetDimNum());
//     for (size_t i = 0U; i < geShape.GetDimNum(); ++i) {
//         rtShape.SetDim(i, geShape.GetDim(i));
//     }
//     return rtShape;
// }
//
// static aclError ParseBatchInfo(aclmdlDesc * const modelDesc, const int32_t dynamicType,
//     const std::vector<std::vector<int64_t>> &batchInfo)
// {
//     const uint32_t modelId = modelDesc->modelId;
//     if (dynamicType == static_cast<int32_t>(ge::DYNAMIC_DIMS)) { // dynamic dims, size can be [1, 4]
//         const size_t dimCount = batchInfo[0U].size();
//         for (size_t i = 0U; i < batchInfo.size(); ++i) {
//             if (batchInfo[i].size() != dimCount) {
//                 ACL_LOG_INNER_ERROR("[Check][Size]Get dynamic model info invalid, model id[%u], one dim count is %zu "
//                     "while another is %zu", modelId, dimCount, batchInfo[i].size());
//                 modelDesc->dynamicDims.clear();
//                 return ACL_ERROR_GE_FAILURE;
//             }
//             std::vector<uint64_t> oneDims;
//             for (size_t j = 0U; j < dimCount; ++j) {
//                 oneDims.push_back(static_cast<uint64_t>(batchInfo[i][j]));
//             }
//             modelDesc->dynamicDims.push_back(oneDims);
//         }
//     } else if (batchInfo[0U].size() == DYNAMIC_BATCH_SIZE) { // dynamic batch,size is 1
//         for (size_t i = 0U; i < batchInfo.size(); ++i) {
//             if (batchInfo[i].size() != DYNAMIC_BATCH_SIZE) {
//                 ACL_LOG_INNER_ERROR("[Check][Size]get dynamic model info invalid, model id[%u]", modelId);
//                 modelDesc->dynamicBatch.clear();
//                 return ACL_ERROR_GE_FAILURE;
//             }
//             modelDesc->dynamicBatch.push_back(static_cast<uint64_t>(batchInfo[i][0U]));
//         }
//     } else if (batchInfo[0U].size() == DYNAMIC_HW_SIZE) { // dynamic hw,size is 2
//         for (size_t i = 0U; i < batchInfo.size(); ++i) {
//             if (batchInfo[i].size() != DYNAMIC_HW_SIZE) { // dynamic hw,size is 2
//                 ACL_LOG_INNER_ERROR("[Check][Size]get dynamic model info invalid, model id[%u]", modelId);
//                 modelDesc->dynamicHW.clear();
//                 return ACL_ERROR_GE_FAILURE;
//             }
//             modelDesc->dynamicHW.push_back({static_cast<uint64_t>(batchInfo[i][0U]),
//                                             static_cast<uint64_t>(batchInfo[i][1U])});
//         }
//     } else {
//         ACL_LOG_INNER_ERROR("[Get][DynamicModel]get dynamic model info invalid, model id[%u]", modelId);
//         return ACL_ERROR_GE_FAILURE;
//     }
//
//     return ACL_SUCCESS;
// }
//
// static aclError GetDynamicTensorInfoHelp(aclmdlDesc * const modelDesc, const int32_t dynamicType,
//     const std::vector<std::vector<int64_t>> &batchInfo)
// {
//     if (batchInfo.empty()) {
//         ACL_LOG_INFO("model is not dynamic, batchInfo is empty, modelId[%u]", modelDesc->modelId);
//         return ACL_SUCCESS;
//     }
//
//     ACL_LOG_INFO("model is dynamic, modelId[%u]", modelDesc->modelId);
//     const aclError retVal = acl::ParseBatchInfo(modelDesc, dynamicType, batchInfo);
//     if (retVal != ACL_SUCCESS) {
//         ACL_LOG_INNER_ERROR("[Parse][BatchInfo]get model dynamic info failed, result[%d], model id[%u]",
//             retVal, modelDesc->modelId);
//         return retVal;
//     }
//
//     return ACL_SUCCESS;
// }
//
// static aclError GetDynamicTensorInfo(aclmdlDesc * const modelDesc)
// {
//     ACL_LOG_DEBUG("call ge interface executor.GetDynamicBatchInfo");
//     const uint32_t modelId = modelDesc->modelId;
//     const auto om2Executor = acl::AclResourceManager::GetInstance().GetOm2Executor(modelId);
//     std::vector<std::vector<int64_t>> batchInfo;
//     int32_t dynamicType = static_cast<int32_t>(ge::FIXED);
//     std::vector<std::string> userDesignateShapeOrder;
//     if (om2Executor != nullptr) {
//       ge::Status ret = om2Executor->GetDynamicBatchInfo(batchInfo, dynamicType);
//       if (ret != ge::SUCCESS) {
//         ACL_LOG_WARN("can not get dynamic model info, ge result[%u], model id[%u]", ret, modelId);
//       }
//       ret = om2Executor->GetUserDesignateShapeOrder(userDesignateShapeOrder);
//       if (ret != ge::SUCCESS) {
//         ACL_LOG_WARN("can not get user designate shape order, ge result[%u], model id[%u]", ret, modelId);
//       }
//     } else {
//       ge::GeExecutor executor;
//       ge::Status ret = executor.GetDynamicBatchInfo(modelId, batchInfo, dynamicType);
//       if (ret != ge::SUCCESS) {
//         ACL_LOG_WARN("can not get dynamic model info, ge result[%u], model id[%u]", ret, modelId);
//       }
//       ret = executor.GetUserDesignateShapeOrder(modelId, userDesignateShapeOrder);
//       if (ret != ge::SUCCESS) {
//         ACL_LOG_WARN("can not get user designate shape order, ge result[%u], model id[%u]", ret, modelId);
//       }
//     }
//     modelDesc->dataNameOrder = userDesignateShapeOrder;
//     return GetDynamicTensorInfoHelp(modelDesc, dynamicType, batchInfo);
// }
//
// static aclError RuntimeV2GetDynamicTensorInfo(aclmdlDesc * const modelDesc, const gert::ModelDesc &geModelDesc)
// {
//     ACL_LOG_DEBUG("call ge interface executor.GetDynamicBatchInfo");
//     std::vector<std::vector<int64_t>> batchInfo;
//     const uint32_t modelId = modelDesc->modelId;
//     int32_t dynamicType = static_cast<int32_t>(ge::FIXED);
//     ge::Status ret = geModelDesc.GetDynamicBatchInfo(batchInfo, dynamicType);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_WARN("get dynamic model info failed, ge result[%u], model id[%u]", ret, modelId);
//     }
//     std::vector<std::string> userDesignateShapeOrder;
//     ret = geModelDesc.GetUserDesignateShapeOrder(userDesignateShapeOrder);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_WARN("get user designate shape order failed, ge result[%u], model id[%u]", ret, modelId);
//     }
//     modelDesc->dataNameOrder = userDesignateShapeOrder;
//
//     return GetDynamicTensorInfoHelp(modelDesc, dynamicType, batchInfo);
// }
//
// static aclError GetModelOutputShapeInfoHelp(aclmdlDesc * const modelDesc,
//     std::vector<std::string> &geDynamicOutputShape)
// {
//     if (geDynamicOutputShape.empty()) {
//         ACL_LOG_INFO("model is not dynamic, geDynamicOutputShape is empty, modelId[%u]", modelDesc->modelId);
//         return ACL_SUCCESS;
//     }
//
//     std::vector<std::vector<int64_t>> &dynamicOutputShape = modelDesc->dynamicOutputShape;
//     for (auto &it : geDynamicOutputShape) {
//         int64_t val = 0;
//         int64_t negativeFlag = 1;
//         std::vector<int64_t> outputShape;
//         // ge uses string like "0:0:1,3,224,224" to represent output shape info,
//         // acl converts string like "0:0:1,3,224,224" to vector<int64_t>
//         for (auto &strIt : it) {
//             if ((strIt >= '0') && (strIt <= '9')) { // numeric character
//                 val = (val * 10) + static_cast<int64_t>(strIt - '0'); // character to number
//             } else if (strIt == '-') { // '-' represents that dynamic model has static output
//                 negativeFlag = -1;
//                 ACL_LOG_DEBUG("dynamic model include static output");
//             } else {
//                 val *= negativeFlag;
//                 outputShape.emplace_back(val);
//                 val = 0;
//                 negativeFlag = 1;
//             }
//         }
//         val *= negativeFlag;
//         outputShape.emplace_back(val); // last value
//         dynamicOutputShape.emplace_back(outputShape);
//     }
//
//     return ACL_SUCCESS;
// }
//
// static aclError GetModelOutputShapeInfo(aclmdlDesc *const modelDesc)
// {
//     ACL_LOG_DEBUG("call ge interface executor.GetModelAttr");
//     const uint32_t modelId = modelDesc->modelId;
//     std::vector<std::string> geDynamicOutputShape;
//     ge::Status ret = ge::SUCCESS;
//     const auto om2Executor = acl::AclResourceManager::GetInstance().GetOm2Executor(modelId);
//     if (om2Executor != nullptr) {
//         ret = om2Executor->GetModelAttrs(geDynamicOutputShape);
//     } else {
//         ge::GeExecutor executor;
//         ret = executor.GetModelAttr(modelId, geDynamicOutputShape);
//     }
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Get][ModelAttr]get model attribute failed, ge result[%u], model id[%u]", ret, modelId);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     return GetModelOutputShapeInfoHelp(modelDesc, geDynamicOutputShape);
// }
//
// static aclError RuntimeV2GetModelOutputShapeInfo(aclmdlDesc *const modelDesc, const gert::ModelDesc &geModeDesc)
// {
//     ACL_LOG_DEBUG("call ge interface executor.GetModelAttr");
//     std::vector<std::string> geDynamicOutputShape;
//     const uint32_t modelId = modelDesc->modelId;
//     const ge::Status ret = geModeDesc.GetModelAttrs(geDynamicOutputShape);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Get][ModelAttr]get model attribute failed, ge result[%u], model id[%u]", ret, modelId);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     return GetModelOutputShapeInfoHelp(modelDesc, geDynamicOutputShape);
// }
//
// static aclError ModelLoadFromFileWithMem(const char_t *const modelPath, uint32_t *const modelId,
//     const ge::ModelLoadArg &loadArgs, const int32_t priority)
// {
//     ACL_LOG_INFO("start to execute ModelLoadFromFileWithMem, modelPath[%s], "
//         "workSize[%zu], weightSize[%zu], priority[%d]", modelPath, loadArgs.mem_size, loadArgs.weight_size, priority);
//
//     ge::GeExecutor executor;
//     uint32_t id = 0U;
//     ge::ModelData data;
//     const std::string path(modelPath);
//     data.om_path = path;
//     ACL_LOG_INFO("call ge interface executor.LoadDataFromFile, workSize[%zu], weightSize[%zu]",
//         loadArgs.mem_size, loadArgs.weight_size);
//     ge::Status ret = executor.LoadDataFromFile(path, data);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Model][FromFile]load model from file[%s] failed, ge result[%u]", modelPath, ret);
//         ACL_DELETE_ARRAY(data.model_data);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     data.priority = priority;
//     ACL_LOG_INFO("call ge interface executor.LoadModelFromDataWithArgs, workSize[%zu], weightSize[%zu]",
//                  loadArgs.mem_size, loadArgs.weight_size);
//     ret = executor.LoadModelFromDataWithArgs(id, data, loadArgs);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Model][FromData]load model from data failed, ge result[%u]", ret);
//         ACL_DELETE_ARRAY(data.model_data);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     *modelId = id;
//     ACL_DELETE_ARRAY(data.model_data);
//     ACL_LOG_INFO("successfully execute ModelLoadFromFileWithMem, workSize[%zu], weightSize[%zu], modelId[%u]",
//         loadArgs.mem_size, loadArgs.weight_size, *modelId);
//     return ACL_SUCCESS;
// }
//
// static aclError RuntimeV2ModelLoadCommon(ge::ModelData &modelData, uint32_t *const modelId,
//     const void *const weightPtr, const size_t weightSize, std::vector<ge::FileConstantMem> file_constant_mems,
//     const std::shared_ptr<gert::RtSession> &rtSessionExternal)
// {
//     ACL_LOG_INFO("call ge interface gert::LoadExecutorFromModelData, weightSize[%zu]", weightSize);
//     ge::graphStatus ret = ge::GRAPH_SUCCESS;
//     std::unique_ptr<gert::ModelV2Executor> executor;
//     auto rtSession = (rtSessionExternal != nullptr) ? rtSessionExternal :
//             acl::AclResourceManager::GetInstance().CreateRtSession();
//     ACL_REQUIRES_NOT_NULL(rtSession);
//     gert::LoadExecutorArgs args = {
//         .rt_session = rtSession.get(),
//         .file_constant_mems = std::move(file_constant_mems)
//     };
//     executor = gert::LoadExecutorFromModelData(modelData, args, ret);
//     if (ret != ge::GRAPH_SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadExecutorFromModelDataWithMem load model from data failed, "
//                            "ge result[%u]", ret);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     ACL_REQUIRES_NOT_NULL(executor);
//     // 4. load rt2.0 executor
//     ACL_LOG_DEBUG("call ge interface executorV2.Load");
//     aclrtStream rtStream = nullptr;
//     ACL_REQUIRES_CALL_RTS_OK(aclrtCreateStream(&rtStream), aclrtCreateStream);
//
//     gert::ModelExecuteArg exeArg;
//     exeArg.stream = rtStream;
//     ret = executor->Load(exeArg, gert::ModelLoadArg(rtSession.get(), {weightPtr, weightSize}));
//     if (ret != ge::GRAPH_SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Model][FromData]call load executorV2 failed, ge result[%u]", ret);
//         (void)aclrtDestroyStream(rtStream);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     ret = aclrtSynchronizeStream(rtStream);
//     if (ret != ACL_ERROR_NONE) {
//         ACL_LOG_CALL_ERROR("synchronize stream failed, runtime result = %d", static_cast<int32_t>(ret));
//         (void)aclrtDestroyStream(rtStream);
//         return ACL_GET_ERRCODE_RTS(ret);
//     }
//     (void)aclrtDestroyStream(rtStream);
//
//     // 5. get model-id
//     acl::AclResourceManager::GetInstance().AddExecutor(*modelId , std::move(executor), rtSession);
//     return ACL_SUCCESS;
// }
//
// static aclError RuntimeV2ModelLoadFromFileWithMem(const char_t *const modelPath, uint32_t *const modelId,
//                                                   void *const weightPtr, const size_t weightSize,
//                                                   const int32_t priority,
//                                                   std::vector<ge::FileConstantMem> file_constant_mems = {},
//                                                   const std::shared_ptr<gert::RtSession> &rtSessionExternal = nullptr)
// {
//     ACL_LOG_INFO("start to execute RuntimeV2ModelLoadFromFileWithMem, priority[%d], weightSize[%zu]",
//                  priority, weightSize);
//
//     // 1. load model data from file
//     ge::ModelData modelData;
//     modelData.om_path = modelPath;
//     ge::graphStatus ret = ge::GRAPH_SUCCESS;
//     ACL_LOG_INFO("call ge interface gert::LoadDataFromFile");
//     ret = gert::LoadDataFromFile(modelPath, modelData);
//     if (ret != ge::GRAPH_SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Load][Model]failed to load model from file by runtime2.0, ge errorCode is %u", ret);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     std::shared_ptr<void> dataAuto;
//     dataAuto.reset(modelData.model_data, [](const void * const p) { delete[] static_cast<const uint8_t *>(p); });
//     // 2. config model data
//     modelData.priority = priority;
//     // 3. get rt2.0 executor
//     ACL_REQUIRES_OK(RuntimeV2ModelLoadCommon(modelData, modelId, weightPtr, weightSize, std::move(file_constant_mems),
//                                              rtSessionExternal));
//     ACL_LOG_INFO("successfully execute RuntimeV2ModelLoadFromFileWithMem, modelSize[%lu], modelId[%u], weightSize[%zu]",
//                  modelData.model_len, *modelId, weightSize);
//     return ACL_SUCCESS;
// }
//
// static aclError Om2ModelLoadFromMemWithMem(const void *const model, const size_t modelSize, uint32_t *const modelId,
//                                            const gert::Om2ModelLoadArg &loadArgs);
//
// static aclError Om2ModelLoadFromFileWithMem(const char_t *const modelPath, uint32_t *const modelId,
//                                             const gert::Om2ModelLoadArg &loadArgs,
//                                             const std::shared_ptr<gert::RtSession> &rtSessionExternal = nullptr) {
//     auto rtSession = (rtSessionExternal != nullptr) ? rtSessionExternal :
//                                                     acl::AclResourceManager::GetInstance().CreateRtSession();
//     ACL_REQUIRES_NOT_NULL(rtSession);
//     ge::ModelData modelData;
//     auto ret = gert::LoadOm2DataFromFile(modelPath, modelData);
//     std::shared_ptr<void> dataGuarder;
//     dataGuarder.reset(modelData.model_data, [](const void *const p) {
//         if (p != nullptr) {
//             delete[] static_cast<const uint8_t *>(p);
//         }
//     });
//     if (ret != ge::SUCCESS) {
//       ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadOm2DataFromFile failed, ge result[%u]", ret);
//       return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     std::unique_ptr<gert::Om2ModelExecutor> executor = gert::LoadOm2ExecutorFromData(modelData, loadArgs, ret);
//     if (ret != ge::SUCCESS) {
//       ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadOm2ExecutorFromData failed, ge result[%u]", ret);
//       return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     ACL_REQUIRES_NOT_NULL(executor);
//     acl::AclResourceManager::GetInstance().AddOm2Executor(*modelId , std::move(executor), rtSession);
//     return ACL_SUCCESS;
// }
//
// static aclError Om2ModelLoadFromMemWithMem(const void *const model, const size_t modelSize, uint32_t *const modelId) {
//     gert::Om2ModelLoadArg loadArgs;
//     ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs));
//     return Om2ModelLoadFromMemWithMem(model, modelSize, modelId, loadArgs);
// }
//
// static aclError Om2ModelLoadFromMemWithMem(const void *const model, const size_t modelSize,
//                                            uint32_t *const modelId, const gert::Om2ModelLoadArg &loadArgs) {
//     ge::ModelData modelData = {};
//     modelData.model_data = const_cast<void *>(model);
//     modelData.model_len = static_cast<uint64_t>(modelSize);
//     ge::Status errorStatus = ge::SUCCESS;
//     std::unique_ptr<gert::Om2ModelExecutor> executor = gert::LoadOm2ExecutorFromData(modelData, loadArgs, errorStatus);
//     if (errorStatus != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadOm2ExecutorFromData failed, ge result[%u]", errorStatus);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(errorStatus));
//     }
//     ACL_REQUIRES_NOT_NULL(executor);
//     acl::AclResourceManager::GetInstance().AddOm2Executor(*modelId, std::move(executor), nullptr);
//     return ACL_SUCCESS;
// }
//
// static aclError ModelLoadFromMemWithMem(const void *const model, const size_t modelSize, const std::string &modelPath,
//                                         uint32_t *const modelId, const ge::ModelLoadArg &loadArgs,
//                                         const char_t *const weightPath, const int32_t priority)
// {
//     ACL_LOG_INFO("start to execute ModelLoadFromMemWithMem, workSize[%zu], weightSize[%zu], priority[%d]",
//         loadArgs.mem_size, loadArgs.weight_size, priority);
//     if (modelSize == 0U) {
//         ACL_LOG_INNER_ERROR("[Check][ModelSize]modelSize[%zu] is invalid, should not be zero", modelSize);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     ge::GeExecutor geExecutor;
//     uint32_t id = 0U;
//     ge::ModelData modelData;
//     modelData.model_data = const_cast<void *>(model);
//     modelData.model_len = static_cast<uint64_t>(modelSize);
//     modelData.priority = priority;
//     modelData.om_path = modelPath;
//     if (weightPath != nullptr) {
//         modelData.weight_path = std::string(weightPath);
//         ACL_LOG_INFO("Load weight path is [%s]", modelData.weight_path.c_str());
//     }
//     ACL_LOG_INFO("call ge interface executor.LoadModelFromDataWithArgs, modelSize[%zu], workSize[%zu], weightSize[%zu]",
//         modelSize, loadArgs.mem_size, loadArgs.weight_size);
//     const auto ret = geExecutor.LoadModelFromDataWithArgs(id, modelData, loadArgs);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Model][FromData]load model from data failed, ge result[%u]", ret);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     *modelId = id;
//     ACL_LOG_INFO("successfully execute ModelLoadFromMemWithMem, modelSize[%zu], workSize[%zu], "
//         "weightSize[%zu], modelId[%u]", modelSize, loadArgs.mem_size, loadArgs.weight_size, *modelId);
//     return ACL_SUCCESS;
// }
//
// static aclError IsSupportRuntimeV2WithModelPath(const char *filePath, bool &isSupportRuntimeV2)
// {
//     if (!acl::AclResourceManager::GetInstance().IsRuntimeV2Enable(true)) {
//         isSupportRuntimeV2 = false;
//         return ACL_SUCCESS;
//     }
//     const auto ret = gert::IsDynamicModel(filePath, isSupportRuntimeV2);
//     if (ret != ge::GRAPH_SUCCESS) {
//         ACL_LOG_ERROR("[Check][Model] failed, modelPath is null, or file is invalid, ret[%u].", ret);
//         return static_cast<aclError>(ret);
//     }
//     return ACL_SUCCESS;
// }
//
// static aclError GetBundleNumAndOffset(const void *const model, const size_t modelSize,
//                                       size_t &varSize, std::vector<std::pair<size_t, size_t>> &subModelOffsetAndSize)
// {
//   varSize = 0U;
//   size_t currentOffset = 0U;
//   if (modelSize < (sizeof(ge::ModelFileHeader) + sizeof(ge::ModelPartitionTable))) {
//     ACL_LOG_ERROR("[Check][Param] Invalid model size, Model data size %zu must be greater than or equal to %zu.",
//                   modelSize, sizeof(ge::ModelFileHeader));
//     return ACL_ERROR_INVALID_PARAM;
//   }
//   const auto *fileHeader = ge::PtrToPtr<void, ge::ModelFileHeader>(model);
//   if (fileHeader->modeltype != ge::MODEL_TYPE_BUNDLE_MODEL) {
//     ACL_LOG_ERROR("this is not bundle om, please check");
//     return ACL_ERROR_INVALID_PARAM;
//   }
//   currentOffset += sizeof(ge::ModelFileHeader);
//   const auto *partitionTable =
//       ge::PtrToPtr<void, ge::ModelPartitionTable>(ge::ValueToPtr(ge::PtrToValue(model) + currentOffset));
//   const size_t partitionTableSize = ge::SizeOfModelPartitionTable(*partitionTable);
//   ACL_LOG_INFO("get offset %zu, partitionTableSize %zu", currentOffset, partitionTableSize);
//   ACL_REQUIRES_OK(acl::CheckSizeTAddOverflow(currentOffset, partitionTableSize, currentOffset));
//   ACL_REQUIRES_LE(currentOffset, modelSize);
//   for (size_t i = 0; i < partitionTable->num; ++i) {
//     ACL_LOG_INFO("get %zu om offset %zu, size %zu", i, currentOffset, partitionTable->partition[i].mem_size);
//     if (partitionTable->partition[i].type == ge::BUNDLE_MODEL_VAR_INFO) {
//       varSize = *ge::PtrToPtr<void, int64_t>(ge::ValueToPtr(ge::PtrToValue(model) + currentOffset));
//       ACL_LOG_INFO("get var size %zu", varSize);
//     }
//     if (partitionTable->partition[i].type == ge::BUNDLE_MODEL_INFO) {
//       subModelOffsetAndSize.emplace_back(currentOffset, partitionTable->partition[i].mem_size);
//     }
//     ACL_REQUIRES_OK(acl::CheckSizeTAddOverflow(currentOffset,
//                                                partitionTable->partition[i].mem_size, currentOffset));
//     ACL_REQUIRES_LE(currentOffset, modelSize);
//   }
//   return ACL_SUCCESS;
// }
//
//     static aclError IsSupportRuntimeV2WithModelData(const void *const model, const size_t modelSize,
//                                                     bool &isSupportRuntimeV2)
//     {
//       if (!acl::AclResourceManager::GetInstance().IsRuntimeV2Enable(true)) {
//         isSupportRuntimeV2 = false;
//         return ACL_SUCCESS;
//       }
//       ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
//       if (modelSize < sizeof(ge::ModelFileHeader)) {
//         ACL_LOG_ERROR("[Check][Param] Invalid model size, Model data size %zu must be greater than or equal to %zu.",
//                       modelSize, sizeof(ge::ModelFileHeader));
//         return ACL_ERROR_INVALID_PARAM;
//       }
//       const auto *fileHeader = reinterpret_cast<const ge::ModelFileHeader *>(model);
//       constexpr uint32_t kStaticOmFileModelNum = 1U;
//       constexpr uint8_t kDynamicOmFlag = 1U;
//       isSupportRuntimeV2 =
//               ((fileHeader->version >= ge::MODEL_VERSION) &&
//                ((fileHeader->model_num > kStaticOmFileModelNum) || (fileHeader->is_unknow_model == kDynamicOmFlag)));
//       return ACL_SUCCESS;
//     }
//
// static aclError CheckIsRuntimeV2WithConfig(const aclmdlConfigHandle* handle, const char *filePath,
//                                            const void *const model, const size_t modelSize, bool &isSupportRuntimeV2) {
//   if (filePath != nullptr) {
//     ACL_REQUIRES_OK(IsSupportRuntimeV2WithModelPath(filePath, isSupportRuntimeV2));
//   } else {
//     ACL_REQUIRES_OK(IsSupportRuntimeV2WithModelData(model, modelSize, isSupportRuntimeV2));
//   }
//   if (isSupportRuntimeV2) {
//     ACL_REQUIRES_NOT_NULL(handle);
//     if (handle->attrState.find(ACL_MDL_WITHOUT_GRAPH_INT32) != handle->attrState.end()) {
//       ACL_LOG_ERROR("ACL_MDL_WITHOUT_GRAPH_INT32 can not be configured when model is dynamic");
//       const std::string errMsg = "ACL_MDL_WITHOUT_GRAPH_INT32 can not be configured when model is dynamic";
//       acl::AclErrorLogManager::ReportInputError(acl::INVALID_PARAM_MSG,
//           std::vector<const char *>({"param", "value", "reason"}),
//           std::vector<const char *>({"aclmdlConfigHandle", "ACL_MDL_WITHOUT_GRAPH_INT32", errMsg.c_str()}));
//       return ACL_ERROR_INVALID_PARAM;
//     }
//   }
//   return ACL_SUCCESS;
// }
//
// aclError DetectModelTypeInLoadWithConfig(const aclmdlConfigHandle *handle, const char *filePath,
//                                                  const void *model, const size_t modelSize,
//                                                  bool &isSupportRT2, bool &isSupportOm2)
// {
//     if (filePath != nullptr) {
//         ACL_REQUIRES_OK(CheckIsRuntimeV2WithConfig(handle, filePath, nullptr, 0, isSupportRT2));
//         ACL_REQUIRES_OK(gert::IsOm2Model(filePath, isSupportOm2));
//     } else {
//         ACL_REQUIRES_OK(CheckIsRuntimeV2WithConfig(handle, nullptr, model, modelSize, isSupportRT2));
//         ACL_REQUIRES_OK(gert::IsOm2Model(model, modelSize, isSupportOm2));
//     }
//     return ACL_SUCCESS;
// }
//
// static aclError RuntimeV2ModelLoadFromMemWithMem(const void *const model, const size_t modelSize,
//                                                  const std::string &modelPath,
//                                                  uint32_t *const modelId, void *const weightPtr,
//                                                  const size_t weightSize, const char_t *const weightPath,
//                                                  const int32_t priority,
//                                                  std::vector<ge::FileConstantMem> file_constant_mems = {},
//                                                  const std::shared_ptr<gert::RtSession> &rtSessionExternal = nullptr)
// {
//     ACL_LOG_INFO("start to execute RuntimeV2ModelLoadFromMemWithMem, modelSize[%zu], priority[%d], weightSize[%zu]",
//                  modelSize, priority, weightSize);
//     ACL_CHECK_WITH_INNER_MESSAGE_AND_RETURN(modelSize != 0U, ACL_ERROR_INVALID_PARAM,
//         "[Check][ModelSize]modelSize[%zu] is invalid, should not be zero", modelSize);
//     // 1. config model data
//     ge::ModelData modelData;
//     modelData.model_data = const_cast<void *>(model);
//     modelData.model_len = static_cast<uint64_t>(modelSize);
//     modelData.priority = priority;
//     modelData.om_path = modelPath;
//     if (weightPath != nullptr) {
//         modelData.weight_path = std::string(weightPath);
//         ACL_LOG_INFO("Load weight path is [%s]", modelData.weight_path.c_str());
//     }
//
//     // 2. get executorV2
//     ACL_REQUIRES_OK(RuntimeV2ModelLoadCommon(modelData, modelId, weightPtr, weightSize, std::move(file_constant_mems),
//                                              rtSessionExternal));
//     ACL_LOG_INFO("successfully execute RuntimeV2ModelLoadFromMemWithMem, modelSize[%zu], modelId[%u], weightSize[%zu]",
//                  modelSize, *modelId, weightSize);
//     return ACL_SUCCESS;
// }
//
// static aclError ModelLoadFromFileWithQ(const char_t *const modelPath, uint32_t *const modelId,
//     const ge::ModelQueueArg &args, const int32_t priority)
// {
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);
//     ACL_LOG_INFO("start to execute ModelLoadFromFileWithQ, modelPath[%s], inputQNum[%zu], "
//         "outputQNum[%zu], priority[%d]", modelPath, args.input_queue_ids.size(), args.output_queue_ids.size(), priority);
//
//     ge::GeExecutor geExecutor;
//     uint32_t id = 0U;
//     ge::ModelData modelData;
//     const std::string path(modelPath);
//     ACL_LOG_INFO("call ge interface executor.LoadDataFromFile");
//     ge::Status ret = geExecutor.LoadDataFromFile(path, modelData);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Load][FromFile]load model from file[%s], ge result[%u], failed", modelPath, ret);
//         ACL_DELETE_ARRAY(modelData.model_data);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     modelData.priority = priority;
//
//     ACL_LOG_INFO("call ge interface executor.LoadModelWithQ");
//     ret = geExecutor.LoadModelWithQ(id, modelData, args);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Load][WithQ]execute LoadModelWithQ failed, ge result[%u]", ret);
//         ACL_DELETE_ARRAY(modelData.model_data);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     *modelId = id;
//     ACL_DELETE_ARRAY(modelData.model_data);
//     ACL_LOG_INFO("successfully execute ModelLoadFromFileWithQ, modelPath[%s], inputQNum[%zu], outputQNum[%zu], "
//         "modelId[%u]", modelPath, args.input_queue_ids.size(), args.output_queue_ids.size(), *modelId);
//     return ACL_SUCCESS;
// }
//
// static aclError ModelLoadFromMemWithQ(const void *const model, const size_t modelSize, uint32_t *const modelId,
//     const ge::ModelQueueArg &args, const int32_t priority)
// {
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);
//     ACL_LOG_INFO("start to execute ModelLoadFromMemWithQ, modelSize[%zu], inputQNum[%zu], outputQNum[%zu], "
//         "priority[%d]", modelSize, args.input_queue_ids.size(), args.output_queue_ids.size(), priority);
//
//     if (modelSize == 0U) {
//         ACL_LOG_INNER_ERROR("[Check][Params]modelSize[%zu] is invalid, "
//             "can't be zero", modelSize);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     ge::GeExecutor executor;
//     uint32_t id = 0U;
//     ge::ModelData data;
//
//     data.model_data = const_cast<void *>(model);
//     data.model_len = static_cast<uint64_t>(modelSize);
//     data.priority = priority;
//
//     ACL_LOG_INFO("call ge interface executor.LoadModelWithQ, modelSize[%zu]", modelSize);
//     const ge::Status ret = executor.LoadModelWithQ(id, data, args);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Load][WithQ]load model with Q, ge result[%u], failed", ret);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     *modelId = id;
//     ACL_LOG_INFO("successfully execute ModelLoadFromMemWithQ, modelSize[%zu], inputQNum[%zu], outputQNum[%zu], "
//         "modelId[%u]", modelSize, args.input_queue_ids.size(), args.output_queue_ids.size(), *modelId);
//
//     return ACL_SUCCESS;
// }
//
// static void SetInputData(const std::vector<AclModelTensor> &blobs,
//     std::vector<ge::GeTensorDesc> &inputGeDesc, bool &isDynamic)
// {
//     for (size_t i = 0U; i < blobs.size(); ++i) {
//         if (blobs[i].tensorDesc != nullptr) {
//             isDynamic = true;
//             break;
//         }
//     }
//     if (isDynamic) {
//         for (size_t i = 0U; i < blobs.size(); ++i) {
//             if (blobs[i].tensorDesc != nullptr) {
//                 std::vector<int64_t> dims;
//                 ConvertSvecToVec(blobs[i].tensorDesc->dims, dims);
//                 const ge::GeShape shape(dims);
//                 ge::GeTensorDesc geTensorDescTmp(shape);
//                 geTensorDescTmp.SetOriginShape(shape);
//                 inputGeDesc.push_back(geTensorDescTmp);
//             } else {
//                 const ge::GeTensorDesc geTensorDescTmp;
//                 inputGeDesc.push_back(geTensorDescTmp);
//             }
//         }
//     }
//     return;
// }
//
// static void WrapGeShape(gert::Shape &geShape,
//     const ge::SmallVector<int64_t, static_cast<size_t>(ge::kDefaultMaxInputNum)> &dims)
// {
//     geShape.SetDimNum(dims.size());
//     for (size_t i = 0U; i < dims.size(); ++i) {
//         (void)geShape.SetDim(i, dims[i]);
//     }
// }
//
// static void SetInputData(const std::vector<AclModelTensor> &blobs,
//     std::vector<gert::Tensor> &inputTensor)
// {
//     for (size_t i = 0U; i < inputTensor.size(); ++i) {
//         if (blobs[i].tensorDesc != nullptr) {
//             WrapGeShape(inputTensor[i].MutableOriginShape(), blobs[i].tensorDesc->dims);
//             WrapGeShape(inputTensor[i].MutableStorageShape(), blobs[i].tensorDesc->dims);
//         }
//     }
//     return;
// }
//
// // runtime2.0 execute
// static aclError RuntimeV2ModelExecute(const uint32_t modelId, const aclmdlDataset *const input,
//     aclmdlDataset *const output, const bool isAsync, const aclrtStream stream)
// {
//     ACL_LOG_INFO("start to execute ModelExecute, modelId[%u]", modelId);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(input);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(output);
//
//     auto const executor = acl::AclResourceManager::GetInstance().GetExecutor(modelId);
//     if (executor == nullptr) {
//         ACL_LOG_ERROR("input modelId[%u] is invalid, please make sure model has been loaed", modelId);
//         return static_cast<aclError>(ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
//     }
//
//     const gert::ModelDesc &desc = executor->GetModelDesc();
//     const size_t inputNum = desc.GetInputNum();
//     ACL_LOG_INFO("get model input num %zu, input num %zu", inputNum, input->blobs.size());
//     if (input->blobs.size() < inputNum) {
//         ACL_LOG_ERROR("intput blobs %zu can not be smaller than intput desc size %zu",
//             input->blobs.size(), inputNum);
//         return static_cast<aclError>(ACL_ERROR_INVALID_PARAM);
//     }
//
//     std::vector<gert::Tensor> inputTensor(inputNum);
//     std::vector<gert::Tensor> outputTensor(output->blobs.size());
//     std::vector<gert::Tensor *> inputVec(inputNum);
//     std::vector<gert::Tensor *> outputVec(output->blobs.size());
//     for (size_t i = 0UL; i < inputNum; ++i) {
//         const auto dataBuffer = input->blobs[i].dataBuf;
//         if (dataBuffer == nullptr) {
//             ACL_LOG_ERROR("[Check][dataBuffer]input dataset blobs is null, "
//                 "modelId[%d], index[%zu]", modelId, i);
//             acl::AclErrorLogManager::ReportInputError(acl::INVALID_NULL_POINTER_MSG,
//                 std::vector<const char *>({"param"}),
//                 std::vector<const char *>({"dataBuffer"}));
//             return ACL_ERROR_INVALID_PARAM;
//         }
//         inputTensor[i].MutableTensorData().SetPlacement(gert::kOnDeviceHbm);
//         (void)inputTensor[i].MutableTensorData().SetAddr(dataBuffer->data, nullptr);
//         inputTensor[i].MutableTensorData().SetSize(dataBuffer->length);
//         inputTensor[i].MutableOriginShape() = desc.GetInputDesc(i)->GetOriginShape();
//         inputTensor[i].MutableStorageShape() = desc.GetInputDesc(i)->GetStorageShape();
//         inputVec[i] = &(inputTensor[i]);
//     }
//
//     SetInputData(input->blobs, inputTensor);
//     ge::InputAippType type = ge::DATA_WITHOUT_AIPP;
//     size_t aippIndex = 0U;
//     for (size_t i = 0UL; i < inputNum; ++i) {
//         (void)executor->GetAippType(static_cast<uint32_t>(i), type, aippIndex);
//         if (type == ge::DATA_WITH_DYNAMIC_AIPP) {
//             // dynamic aipp input no need to check range for compatibility
//             continue;
//         }
//         if (!desc.GetInputDesc(i)->IsOriginShapeInRange(inputTensor[i].GetOriginShape())) {
//             ACL_LOG_ERROR("[Check][InputShape] Input [%zu] shape out of shape range.", i);
//             return ACL_ERROR_INVALID_PARAM;
//         }
//     }
//
//     for (size_t i = 0UL; i < output->blobs.size(); ++i) {
//         const auto dataBuffer = output->blobs[i].dataBuf;
//         if (dataBuffer == nullptr) {
//             ACL_LOG_ERROR("[Check][Databuffer]output dataset blobs is null, modelId[%d], index[%zu]",
//                 modelId, i);
//             acl::AclErrorLogManager::ReportInputError(acl::INVALID_NULL_POINTER_MSG,
//                 std::vector<const char *>({"param"}),
//                 std::vector<const char *>({"dataBuffer"}));
//             return ACL_ERROR_INVALID_PARAM;
//         }
//         if ((dataBuffer->data == nullptr) && (!isAsync)) {
//             const size_t memSize = static_cast<size_t>(desc.GetOutputDesc(i)->GetSize());
//             if (memSize > 0UL) {
//                 ACL_REQUIRES_CALL_RTS_OK(aclrtMalloc(reinterpret_cast<void **>(&dataBuffer->data), memSize,
//                     ACL_MEM_TYPE_HIGH_BAND_WIDTH), aclrtMalloc);
//                 dataBuffer->length = memSize;
//                 ACL_LOG_DEBUG("ModelExecute, assign acl-malloced output addr to user-defined buffer, addr:[%p], "
//                               "len:[%lu]", dataBuffer->data, dataBuffer->length);
//             }
//         }
//
//         outputTensor[i].MutableTensorData().SetPlacement(gert::kOnDeviceHbm);
//         (void)outputTensor[i].MutableTensorData().SetAddr(dataBuffer->data, nullptr);
//         outputTensor[i].MutableTensorData().SetSize(dataBuffer->length);
//         outputVec[i] = &(outputTensor[i]);
//     }
//
//     ge::Status ret = ge::GRAPH_SUCCESS;
//     const auto index_id = executor->GetIterationNum();
//     MsprofEvent event{};
//     CANN_PROFILING_EVENT_START(modelId, index_id, gert::GeProfInfoType::kModelExecute, event);
//     CANN_PROFILING_STEP_TRACE(modelId, index_id, kStartTag, stream);
//     if (isAsync) {
//         gert::ModelExecuteArg arg;
//         arg.stream = stream;
//         arg.external_allocator = acl::AclResourceManager::GetInstance().GetAllocators(arg.stream, false).get();
//         ret = executor->Execute(arg, inputVec.data(), inputTensor.size(), outputVec.data(), outputTensor.size());
//     } else {
//         ret = executor->ExecuteSync(inputVec.data(), inputTensor.size(), outputVec.data(), outputTensor.size());
//     }
//     CANN_PROFILING_STEP_TRACE(modelId, index_id, kEndTag, stream);
//     CANN_PROFILING_EVENT_END(modelId, index_id, gert::GeProfInfoType::kModelExecute, event);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Exec][Model]Execute model failed, ge result[%u], modelId[%u]", ret, modelId);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     for (size_t i = 0UL; i < output->blobs.size(); ++i) {
//         if (output->blobs[i].tensorDesc != nullptr) {
//             aclDestroyTensorDescImpl(output->blobs[i].tensorDesc);
//         }
//         output->blobs[i].tensorDesc = aclCreateTensorDescImpl(ACL_DT_UNDEFINED, 0, nullptr, ACL_FORMAT_UNDEFINED);
//     }
//
//     for (size_t i = 0UL; i < outputTensor.size(); ++i) {
//         if (output->blobs[i].tensorDesc != nullptr) {
//             output->blobs[i].tensorDesc->dims.clear();
//             const ge::Format format = outputTensor[i].GetFormat().GetStorageFormat();
//             const ge::DataType dataType = outputTensor[i].GetDataType();
//             for (size_t idx = 0U; idx < outputTensor[i].MutableStorageShape().GetDimNum(); ++idx) {
//                 output->blobs[i].tensorDesc->dims.push_back(outputTensor[i].MutableStorageShape().GetDim(idx));
//             }
//             if (format != ge::FORMAT_RESERVED) {
//                 output->blobs[i].tensorDesc->format = static_cast<aclFormat>(format);
//             }
//             if (dataType != ge::DT_UNDEFINED) {
//                 output->blobs[i].tensorDesc->dataType = static_cast<aclDataType>(dataType);
//             }
//         }
//
//         auto &dataBuffer = output->blobs[i].dataBuf;
//         if ((dataBuffer->data == nullptr) && (!isAsync)) {
//             ACL_REQUIRES_NOT_NULL(outputTensor[i].MutableTensorData().GetAddr());
//             const auto outputSize = outputTensor[i].MutableTensorData().GetSize();
//             ACL_REQUIRES_CALL_RTS_OK(aclrtMalloc(reinterpret_cast<void **>(&dataBuffer->data), outputSize,
//                 ACL_MEM_TYPE_HIGH_BAND_WIDTH), aclrtMalloc);
//             ACL_REQUIRES_CALL_RTS_OK(aclrtMemcpy(dataBuffer->data, outputSize,
//                 outputTensor[i].MutableTensorData().GetAddr(), outputSize, ACL_MEMCPY_DEVICE_TO_DEVICE),
//                 aclrtMemcpy);
//             dataBuffer->length = outputSize;
//             ACL_LOG_DEBUG("ModelExecute, assign acl-malloced output addr to user-defined buffer, addr:[%p], len:[%lu]",
//                           dataBuffer->data, dataBuffer->length);
//         }
//     }
//
//     ACL_LOG_INFO("successfully execute ModelExecute, modelId[%u]", modelId);
//     return ACL_SUCCESS;
// }
//
// static aclError Om2GetModelTensorDesc(std::vector<ge::TensorDesc> &inputDesc, std::vector<ge::TensorDesc> &outputDesc,
//     size_t &inputNum, size_t &outputNum, const std::shared_ptr<gert::Om2ModelExecutor> &executor,
//     const aclmdlDataset *const input, const aclmdlDataset *const output, const uint32_t modelId)
// {
//     ge::Status getDescRet = executor->GetModelDescInfo(inputDesc, outputDesc);
//     if (getDescRet != ge::SUCCESS) {
//         ACL_LOG_ERROR("[Get][ModelDesc]Get model desc info failed, ge result[%u], modelId[%u]", getDescRet, modelId);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(getDescRet));
//     }
//
//     inputNum = inputDesc.size();
//     outputNum = outputDesc.size();
//     ACL_LOG_INFO("Om2GetModelTensorDesc get model input num %zu, output num %zu, input blobs num %zu, output blobs num %zu",
//                  inputNum, outputNum, input->blobs.size(), output->blobs.size());
//     if (input->blobs.size() != inputNum) {
//         ACL_LOG_ERROR("Input blobs size mismatch. actual_size[%zu], expected_size[%zu]", input->blobs.size(), inputNum);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     if (output->blobs.size() != outputNum) {
//         ACL_LOG_ERROR("Output blobs size mismatch. actual_size[%zu], expected_size[%zu]", output->blobs.size(),
//                       outputNum);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//     return ACL_SUCCESS;
// }
//
// static aclError PrepareTensor(std::vector<gert::Tensor> &tensor, std::vector<gert::Tensor *> &vec,
//     const size_t inputNum, const aclmdlDataset *const dataset, const std::vector<ge::TensorDesc> &tensorDesc,
//     const uint32_t modelId)
// {
//     for (size_t i = 0UL; i < inputNum; ++i) {
//         const auto dataBuffer = dataset->blobs[i].dataBuf;
//         if (dataBuffer == nullptr) {
//             ACL_LOG_ERROR("[Check][dataBuffer]input dataset blobs is null, modelId[%d], index[%zu]", modelId, i);
//             return ACL_ERROR_INVALID_PARAM;
//         }
//         tensor[i].MutableTensorData().SetPlacement(gert::kOnDeviceHbm);
//         (void)tensor[i].MutableTensorData().SetAddr(dataBuffer->data, nullptr);
//         tensor[i].MutableTensorData().SetSize(dataBuffer->length);
//         tensor[i].MutableOriginShape() = ConstructRtShapeFromShape(tensorDesc[i].GetOriginShape());
//         tensor[i].MutableStorageShape() = ConstructRtShapeFromShape(tensorDesc[i].GetShape());
//         tensor[i].SetStorageFormat(tensorDesc[i].GetFormat());
//         tensor[i].SetOriginFormat(tensorDesc[i].GetOriginFormat());
//         tensor[i].SetDataType(tensorDesc[i].GetDataType());
//         vec[i] = &(tensor[i]);
//     }
//     return ACL_SUCCESS;
// }
//
// static aclError Om2UpdateOutputTensorDesc(aclmdlDataset *const &output, std::vector<gert::Tensor> &outputTensor, const bool isAsync)
// {
//     for (size_t i = 0UL; i < output->blobs.size(); ++i) {
//         if (output->blobs[i].tensorDesc != nullptr) {
//             aclDestroyTensorDescImpl(output->blobs[i].tensorDesc);
//         }
//         output->blobs[i].tensorDesc = aclCreateTensorDescImpl(ACL_DT_UNDEFINED, 0, nullptr, ACL_FORMAT_UNDEFINED);
//     }
//
//     for (size_t i = 0UL; i < outputTensor.size(); ++i) {
//         if (output->blobs[i].tensorDesc != nullptr) {
//             output->blobs[i].tensorDesc->dims.clear();
//             const ge::Format format = outputTensor[i].GetFormat().GetStorageFormat();
//             const ge::DataType dataType = outputTensor[i].GetDataType();
//             for (size_t idx = 0U; idx < outputTensor[i].MutableStorageShape().GetDimNum(); ++idx) {
//                 output->blobs[i].tensorDesc->dims.push_back(outputTensor[i].MutableStorageShape().GetDim(idx));
//             }
//             if (format != ge::FORMAT_RESERVED) {
//                 output->blobs[i].tensorDesc->format = static_cast<aclFormat>(format);
//             }
//             if (dataType != ge::DT_UNDEFINED) {
//                 output->blobs[i].tensorDesc->dataType = static_cast<aclDataType>(dataType);
//             }
//         }
//
//         auto &dataBuffer = output->blobs[i].dataBuf;
//         if ((dataBuffer->data == nullptr) && (!isAsync)) {
//             ACL_REQUIRES_NOT_NULL(outputTensor[i].MutableTensorData().GetAddr());
//             const auto outputSize = outputTensor[i].MutableTensorData().GetSize();
//             ACL_REQUIRES_CALL_RTS_OK(
//                 aclrtMalloc(reinterpret_cast<void **>(&dataBuffer->data), outputSize, ACL_MEM_TYPE_HIGH_BAND_WIDTH),
//                 aclrtMalloc);
//             ACL_REQUIRES_CALL_RTS_OK(
//                 aclrtMemcpy(dataBuffer->data, outputSize, outputTensor[i].MutableTensorData().GetAddr(), outputSize,
//                             ACL_MEMCPY_DEVICE_TO_DEVICE),
//                 aclrtMemcpy);
//             dataBuffer->length = outputSize;
//             ACL_LOG_DEBUG("ModelExecute, assign acl-malloced output addr to user-defined buffer, addr:[%p], len:[%lu]",
//                           dataBuffer->data, dataBuffer->length);
//         }
//     }
//     return ACL_SUCCESS;
// }
//
// static aclError Om2ModelExecute(const uint32_t modelId, const aclmdlDataset *const input, aclmdlDataset *const output,
//                                 const bool isAsync, const aclrtStream stream) {
//     ACL_LOG_INFO("start to execute ModelExecute, modelId[%u]", modelId);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(input);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(output);
//
//     auto const executor = acl::AclResourceManager::GetInstance().GetOm2Executor(modelId);
//     if (executor == nullptr) {
//         ACL_LOG_ERROR("input modelId[%u] is invalid, please make sure model has been loaded", modelId);
//         return static_cast<aclError>(ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
//     }
//
//     // Get model description info
//     std::vector<ge::TensorDesc> inputDesc;
//     std::vector<ge::TensorDesc> outputDesc;
//     size_t inputNum = 0;
//     size_t outputNum = 0;
//     auto ret = Om2GetModelTensorDesc(inputDesc, outputDesc, inputNum, outputNum, executor, input, output, modelId);
//     if (ret != ACL_SUCCESS) {
//         ACL_LOG_ERROR("Get model TensorDesc failed.");
//         return ret;
//     }
//
//     // Prepare input tensors
//     std::vector<gert::Tensor> inputTensor(inputNum);
//     std::vector<gert::Tensor *> inputVec(inputNum);
//     ret = PrepareTensor(inputTensor, inputVec, inputNum, input, inputDesc, modelId);
//     if (ret != ACL_SUCCESS) {
//         ACL_LOG_ERROR("Prepare input tensors failed.");
//         return ret;
//     }
//     
//     // Prepare output tensors
//     std::vector<gert::Tensor> outputTensor(outputNum);
//     std::vector<gert::Tensor *> outputVec(outputNum);
//     ret = PrepareTensor(outputTensor, outputVec, outputNum, output, outputDesc, modelId);
//     if (ret != ACL_SUCCESS) {
//         ACL_LOG_ERROR("Prepare input tensors failed.");
//         return ret;
//     }
//
//     // Call executor run with tensor pointers
//     ge::Status run_ret = ge::GRAPH_SUCCESS;
//     if (isAsync) {
//         run_ret = executor->RunAsync(stream, inputVec, outputVec);
//     } else {
//         run_ret = executor->Run(inputVec, outputVec);
//     }
//     if (run_ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Exec][Model]Execute model failed, ge result[%u], modelId[%u]", run_ret, modelId);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(run_ret));
//     }
//
//     // Update output tensor descriptions
//     ret = Om2UpdateOutputTensorDesc(output, outputTensor, isAsync);
//     if (ret != ACL_SUCCESS) {
//         ACL_LOG_ERROR("Update output tensors descriptions failed.");
//         return ret;
//     }
//
//     ACL_LOG_INFO("successfully execute Om2ModelExecute, modelId[%u]", modelId);
//     return ACL_SUCCESS;
// }
//
// static aclError ModelExecute(const uint32_t modelId, const aclmdlDataset *const input,
//     aclmdlDataset *const output, const bool basync, const aclrtStream stream)
// {
//     ACL_LOG_INFO("start to execute ModelExecute, modelId[%u]", modelId);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(input);
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(output);
//
//     ge::RunModelData inputData;
//     inputData.timeout = 0U;
//     inputData.timestamp = 0U;
//     inputData.index = 0U;
//     inputData.modelId = modelId;
//
//     inputData.dynamic_batch_size = input->dynamicBatchSize;
//     inputData.dynamic_image_height = input->dynamicResolutionHeight;
//     inputData.dynamic_image_width = input->dynamicResolutionWidth;
//     inputData.dynamic_dims = input->dynamicDims;
//     ACL_LOG_DEBUG("ModelExecute dynamic param: batch_size[%lu], height[%lu], width[%lu], dim_num[%zu]",
//                   input->dynamicBatchSize, input->dynamicResolutionHeight, input->dynamicResolutionWidth,
//                   input->dynamicDims.size());
//     inputData.blobs.resize(input->blobs.size());
//     for (size_t i = 0UL; i < input->blobs.size(); ++i) {
//         ge::DataBuffer &inputBuffer = inputData.blobs[i];
//         const auto dataBuffer = input->blobs[i].dataBuf;
//         if (dataBuffer == nullptr) {
//             ACL_LOG_ERROR("[Check][dataBuffer]input dataset blobs is null, "
//                 "modelId[%d], index[%zu]", modelId, i);
//             acl::AclErrorLogManager::ReportInputError(acl::INVALID_NULL_POINTER_MSG,
//                 std::vector<const char *>({"param"}),
//                 std::vector<const char *>({"dataBuffer"}));
//             return ACL_ERROR_INVALID_PARAM;
//         }
//         inputBuffer.data = dataBuffer->data;
//         inputBuffer.length = dataBuffer->length;
//         inputBuffer.isDataSupportMemShare = false;
//         inputBuffer.placement = ge::Placement::kPlacementDevice;
//     }
//
//     std::vector<ge::GeTensorDesc> inputGeDesc;
//     bool dynamicFlag = false;
//     SetInputData(input->blobs, inputGeDesc, dynamicFlag);
//
//     ge::RunModelData outputData;
//     outputData.modelId = modelId;
//
//     std::vector<size_t> needMallocIndexes;
//     outputData.blobs.resize(output->blobs.size());
//     for (size_t i = 0UL; i < output->blobs.size(); ++i) {
//         ge::DataBuffer &outputBuffer = outputData.blobs[i];
//         const auto dataBuffer = output->blobs[i].dataBuf;
//         if (dataBuffer == nullptr) {
//             ACL_LOG_ERROR("[Check][Databuffer]output dataset blobs is null, modelId[%d], index[%zu]",
//                 modelId, i);
//             acl::AclErrorLogManager::ReportInputError(acl::INVALID_NULL_POINTER_MSG,
//                 std::vector<const char *>({"param"}),
//                 std::vector<const char *>({"dataBuffer"}));
//             return ACL_ERROR_INVALID_PARAM;
//         }
//         if (dataBuffer->data == nullptr) {
//             needMallocIndexes.push_back(i);
//         }
//         outputBuffer.data = dataBuffer->data;
//         outputBuffer.length = dataBuffer->length;
//         outputBuffer.isDataSupportMemShare = false;
//         outputBuffer.placement = ge::Placement::kPlacementDevice;
//     }
//
//     ge::GeExecutor executor;
//     if ((!needMallocIndexes.empty()) && (!basync)) {
//         std::vector<ge::TensorDesc> inputDesc;
//         std::vector<ge::TensorDesc> outputDesc;
//         (void)executor.GetModelDescInfo(modelId, inputDesc, outputDesc);
//         if (outputDesc.size() < output->blobs.size()) {
//             ACL_LOG_ERROR("[Check][OutputDesc] outputDesc size [%zu] mismatch with blobs size[%zu].",
//                           outputDesc.size(), output->blobs.size());
//             return ACL_ERROR_INVALID_PARAM;
//         }
//
//         for (auto &idx : needMallocIndexes) {
//             auto &dataBuffer = output->blobs[idx].dataBuf;
//             const size_t outputSize = static_cast<size_t>(outputDesc[idx].GetSize());
//             if (outputSize > 0UL) {
//                 ACL_REQUIRES_CALL_RTS_OK(aclrtMalloc(reinterpret_cast<void **>(&dataBuffer->data), outputSize,
//                     ACL_MEM_TYPE_HIGH_BAND_WIDTH), aclrtMalloc);
//                 dataBuffer->length = outputSize;
//                 outputData.blobs[idx].data = dataBuffer->data;
//                 outputData.blobs[idx].length = outputSize;
//                 ACL_LOG_DEBUG("ModelExecute, assign acl-malloced output addr to user-defined buffer, addr:[%p], "
//                               "len:[%lu]", dataBuffer->data, dataBuffer->length);
//             }
//         }
//     }
//
//     ACL_LOG_INFO("call ge interface executor.ExecModel, modelId[%u], asyncMode[%d]",
//         modelId, static_cast<int32_t>(basync));
//     std::vector<ge::GeTensorDesc> outputGeDesc;
//     const ge::Status ret = executor.ExecModel(modelId, stream, inputData, inputGeDesc,
//         outputData, outputGeDesc, basync);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Exec][Model]Execute model failed, ge result[%u], modelId[%u]", ret, modelId);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//
//     if (dynamicFlag) {
//         for (size_t i = 0U; i < output->blobs.size(); ++i) {
//             if (output->blobs[i].tensorDesc != nullptr) {
//                 aclDestroyTensorDescImpl(output->blobs[i].tensorDesc);
//             }
//             output->blobs[i].tensorDesc = aclCreateTensorDescImpl(ACL_DT_UNDEFINED, 0, nullptr, ACL_FORMAT_UNDEFINED);
//         }
//     }
//     ACL_REQUIRES_LE(outputGeDesc.size(), output->blobs.size());
//     for (size_t i = 0UL; i < outputGeDesc.size(); ++i) {
//         if (output->blobs[i].tensorDesc != nullptr) {
//             output->blobs[i].tensorDesc->dims.clear();
//             const std::vector<int64_t> dims = outputGeDesc[i].GetShape().GetDims();
//             const ge::Format format = outputGeDesc[i].GetFormat();
//             const ge::DataType dataType = outputGeDesc[i].GetDataType();
//             for (const auto &dim : dims) {
//                 output->blobs[i].tensorDesc->dims.push_back(dim);
//             }
//             if (format != ge::FORMAT_RESERVED) {
//                 output->blobs[i].tensorDesc->format = static_cast<aclFormat>(format);
//             }
//             if (dataType != ge::DT_UNDEFINED) {
//                 output->blobs[i].tensorDesc->dataType = static_cast<aclDataType>(dataType);
//             }
//         }
//
//         auto &dataBuffer = output->blobs[i].dataBuf;
//         if ((dataBuffer->data == nullptr) && (!basync)) {
//             const auto outputSize = outputData.blobs[i].length;
//             ACL_REQUIRES_CALL_RTS_OK(aclrtMalloc(reinterpret_cast<void **>(&dataBuffer->data), outputSize,
//                 ACL_MEM_TYPE_HIGH_BAND_WIDTH), aclrtMalloc);
//             ACL_REQUIRES_CALL_RTS_OK(aclrtMemcpy(dataBuffer->data, outputSize, outputData.blobs[i].data,
//                 outputSize, ACL_MEMCPY_DEVICE_TO_DEVICE), aclrtMemcpy);
//             dataBuffer->length = outputSize;
//             ACL_LOG_DEBUG("ModelExecute, assign acl-malloced output addr to user-defined buffer, addr:[%p], "
//                           "len:[%lu]", dataBuffer->data, dataBuffer->length);
//         }
//     }
//
//     ACL_LOG_INFO("successfully execute ModelExecute, modelId[%u]", modelId);
//     return ACL_SUCCESS;
// }
//
// // get real tensor name from modelDesc, it will return nullptr if tensorName isn't in modelDesc
// static const char_t *GetRealTensorName(const aclmdlDesc *const modelDesc, const std::string &tensorName)
// {
//     for (size_t idx = 0U; idx < modelDesc->inputDesc.size(); ++idx) {
//         if (modelDesc->inputDesc[idx].name == tensorName) {
//             return modelDesc->inputDesc[idx].name.c_str();
//         }
//     }
//
//     for (size_t idx = 0U; idx < modelDesc->outputDesc.size(); ++idx) {
//         if (modelDesc->outputDesc[idx].name == tensorName) {
//             return modelDesc->outputDesc[idx].name.c_str();
//         }
//     }
//     return nullptr;
// }
//
// static bool IsConvertTensorNameLegal(const aclmdlDesc *const modelDesc, const std::string &tensorName)
// {
//     return (GetRealTensorName(modelDesc, tensorName) == nullptr);
// }
//
// // current conversion tensor name illegal needs to be transformed
// static bool TransConvertTensorNameToLegal(const aclmdlDesc *const modelDesc, std::string &tensorName)
// {
//     size_t depth = 0U;
//     tensorName = tensorName + "_";
//     std::queue<std::string> q;
//     q.push(tensorName);
//     constexpr size_t maxDepth = 3U;
//     while (!q.empty()) {
//         if (depth == maxDepth) {
//             ACL_LOG_INFO("reach max depth[%zu], cannot generate legal convert tensor name", maxDepth);
//             tensorName = tensorName.substr(0U, tensorName.size() - 1U);
//             return false;
//         }
//         const size_t len = q.size();
//         for (size_t idx = 0U; idx < len; ++idx) {
//             std::string curTensorName = q.front();
//             q.pop();
//             for (char_t c = 'a'; c <= 'z'; ++c) {
//                 curTensorName += c;
//                 if (IsConvertTensorNameLegal(modelDesc, curTensorName)) {
//                     tensorName = curTensorName;
//                     return true;
//                 }
//                 q.push(curTensorName);
//                 curTensorName = curTensorName.substr(0U, curTensorName.size() - 1U);
//             }
//         }
//         depth++;
//     }
//     return false;
// }
//
// // convert params to convertName
// static void GetConvertTensorName(const aclmdlDesc *const modelDesc, const size_t idx,
//     const TensorType tensorType, std::string &convertName)
// {
//     convertName = std::string(TENSOR_NAME_PREFIX) + "_" +
//         std::string(MODEL_ID_STR) + "_" + std::to_string(modelDesc->modelId);
//     if (tensorType == TensorType::INPUT_TENSOR_TYPE) {
//         convertName += ("_" + std::string(TENSOR_INPUT_STR));
//     } else {
//         convertName += ("_" + std::string(TENSOR_OUTPUT_STR));
//     }
//     convertName += ("_" + std::to_string(idx));
//     ACL_LOG_INFO("convert realname of tensor success, conversion name = %s", convertName.c_str());
// }
//
// // get tensor name to dims with or without realname
// static aclError GetTensorDescNameToDims(const aclmdlDesc *const modelDesc, const std::string &realName,
//     const TensorType tensorType, const size_t idx, aclmdlIODims *const dims)
// {
//     const size_t dimsNameLen = sizeof(dims->name);
//     std::string tensorName;
//     if ((realName.size() + 1U) > dimsNameLen) {
//         // use conversion name because realname is too long
//         ACL_LOG_INFO("use conversion name because real tensor name is over than %zu", dimsNameLen);
//         GetConvertTensorName(modelDesc, idx, tensorType, tensorName);
//         if (!IsConvertTensorNameLegal(modelDesc, tensorName)) {
//             if (!TransConvertTensorNameToLegal(modelDesc, tensorName)) {
//                 ACL_LOG_WARN("cannot generate legal tensor name, use conversion name %s may has conflict risk",
//                     tensorName.c_str());
//             }
//         }
//     } else {
//         tensorName = realName;
//     }
//
//     const auto ret = strncpy_s(dims->name, dimsNameLen, tensorName.c_str(), tensorName.size());
//     if (ret != EOK) {
//         ACL_LOG_INNER_ERROR("[Copy][Str]call strncpy_s failed, result = %d", ret);
//         return ACL_ERROR_FAILURE;
//     }
//     return ACL_SUCCESS;
// }
//
// static aclError GetDims(const aclmdlDesc *const modelDesc, const TensorType tensorType, const DimsType dimsType,
//     const size_t idx, aclmdlIODims *const dims)
// {
//     ACL_REQUIRES_NOT_NULL(dims);
//     std::vector<aclmdlTensorDesc> desc;
//     if (tensorType == TensorType::INPUT_TENSOR_TYPE) {
//         desc = modelDesc->inputDesc;
//     } else {
//         desc = modelDesc->outputDesc;
//     }
//
//     const size_t descSize = desc.size();
//     if (idx >= descSize) {
//         ACL_LOG_INNER_ERROR("[Check][Params]GetDims failed, index[%zu] can not greater than or equal to tensor "
//             "size[%zu]", idx, descSize);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     const aclmdlTensorDesc &tensorDesc = desc[idx];
//     const auto ret = GetTensorDescNameToDims(modelDesc, tensorDesc.name, tensorType, idx, dims);
//     if (ret != ACL_SUCCESS) {
//         ACL_LOG_INNER_ERROR("[Get][TensorDescName]get tensor desc name to dims failed, errorCode = %d", ret);
//         return ret;
//     }
//     std::vector<int64_t> tensorDims;
//     if (dimsType == DimsType::DIMS_TYPE_V1) {
//         tensorDims = tensorDesc.dims;
//     } else if (dimsType == DimsType::DIMS_TYPE_V2) {
//         tensorDims = tensorDesc.dimsV2;
//     } else {
//         ACL_LOG_INNER_ERROR("[Check][dimsType]dims type[%d] is invalid", static_cast<int32_t>(dimsType));
//         return ACL_ERROR_FAILURE;
//     }
//
//     const size_t dimSize = tensorDims.size();
//     if (dimSize > static_cast<size_t>(ACL_MAX_DIM_CNT)) {
//         ACL_LOG_INNER_ERROR("[Check][dimSize]get dims failed, dims count[%zu] can not larger than max[%d]",
//             dims->dimCount, ACL_MAX_DIM_CNT);
//         return ACL_ERROR_STORAGE_OVER_LIMIT;
//     }
//     dims->dimCount = dimSize;
//
//     for (size_t i = 0U; i < dimSize; ++i) {
//         dims->dims[i] = tensorDims[i];
//     }
//
//     return ACL_SUCCESS;
// }
//
// static aclError GetDimsRange(const aclmdlDesc *const modelDesc, const TensorType tensorType, const size_t idx,
//                              aclmdlIODimsRange *const dimsRange)
// {
//     ACL_REQUIRES_NOT_NULL(dimsRange);
//     const bool isDynamicGear = (!modelDesc->dynamicBatch.empty() || !modelDesc->dynamicDims.empty() ||
//                           !modelDesc->dynamicHW.empty());
//     if (isDynamicGear) {
//         dimsRange->rangeCount = 0U;
//         ACL_LOG_INFO("set rangeCount[%zu] in the dynamic gear model scenario success.", dimsRange->rangeCount);
//         return ACL_SUCCESS;
//     }
//
//     std::vector<aclmdlTensorDesc> desc;
//     if (tensorType == TensorType::INPUT_TENSOR_TYPE) {
//         desc = modelDesc->inputDesc;
//     } else {
//         desc = modelDesc->outputDesc;
//     }
//
//     const size_t descSize = desc.size();
//     if (idx >= descSize) {
//         ACL_LOG_INNER_ERROR("[Check][Params]GetDimsRange failed, index[%zu] can not greater than or equal to tensor "
//             "size[%zu]", idx, descSize);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     const auto &tensorDesc = desc[idx];
//     const auto &shapeRanges = tensorDesc.shapeRanges;
//     const size_t dynamicDimSize = shapeRanges.size();
//     constexpr size_t MIN = 0U;
//     constexpr size_t MAX = 1U;
//     if (dynamicDimSize > static_cast<size_t>(ACL_MAX_DIM_CNT)) {
//         ACL_LOG_INNER_ERROR("[Check][dynamicDimSize]GetDimsRange failed, dim size[%zu] can not larger than max[%d]",
//                             dynamicDimSize, ACL_MAX_DIM_CNT);
//         return ACL_ERROR_INTERNAL_ERROR;
//     }
//     if (dynamicDimSize == 0U) {
//         const auto &staticDims = tensorDesc.dims;
//         const size_t staticDimSize = staticDims.size();
//         if (staticDimSize > static_cast<size_t>(ACL_MAX_DIM_CNT)) {
//             ACL_LOG_INNER_ERROR("[Check][staticDimSize]GetDimsRange failed, dim size[%zu] can not larger than max[%d]",
//                                 staticDimSize, ACL_MAX_DIM_CNT);
//             return ACL_ERROR_INTERNAL_ERROR;
//         }
//         dimsRange->rangeCount = staticDimSize;
//         ACL_LOG_INFO("set rangeCount[%zu] in the static model scenario success.", dimsRange->rangeCount);
//         for (size_t i = 0U; i < staticDimSize; ++i) {
//             dimsRange->range[i][MIN] = staticDims[i];
//             dimsRange->range[i][MAX] = staticDims[i];
//             ACL_LOG_INFO("set range[%zu][%zu] to [%ld] and range[%zu][%zu] to [%ld] success.", i, MIN,
//                          dimsRange->range[i][MIN], i, MAX, dimsRange->range[i][MAX]);
//         }
//     } else {
//         if (dynamicDimSize != tensorDesc.dims.size()) {
//             ACL_LOG_INNER_ERROR("[Check][dynamicDimSize]GetDimsRange failed, size of shapeRanges[%zu] does not equal "
//                                 "to size of dims[%zu]", dynamicDimSize, tensorDesc.dims.size());
//             return ACL_ERROR_INTERNAL_ERROR;
//         }
//         dimsRange->rangeCount = dynamicDimSize;
//         ACL_LOG_INFO("set rangeCount[%zu] in the dynamic model scenario success.", dimsRange->rangeCount);
//         for (size_t i = 0U; i < dynamicDimSize; ++i) {
//             dimsRange->range[i][MIN] = shapeRanges[i].first;
//             dimsRange->range[i][MAX] = shapeRanges[i].second;
//             ACL_LOG_INFO("set range[%zu][%zu] to [%ld] and range[%zu][%zu] to [%ld] success.", i, MIN,
//                          dimsRange->range[i][MIN], i, MAX, dimsRange->range[i][MAX]);
//         }
//     }
//
//     return ACL_SUCCESS;
// }
//
// static aclError GetCurGearIndex(const aclmdlDesc *const modelDesc, const std::vector<uint64_t> &shapeInfo,
//                                 const int32_t dynamicType, size_t &curGearIndex)
// {
//     if (dynamicType == static_cast<int32_t>(ge::DYNAMIC_DIMS)) { // dynamic dims, type is 3
//         ACL_LOG_DEBUG("Get dynamic dims gear index, dynamicType[%d], modelId[%u]",
//                       dynamicType, modelDesc->modelId);
//         for (size_t i = 0U; i < modelDesc->dynamicDims.size(); ++i) {
//             // shapeInfo is current dims
//             if (shapeInfo == modelDesc->dynamicDims[i]) {
//                 curGearIndex = i;
//                 return ACL_SUCCESS;
//             }
//         }
//     } else {
//         const size_t shapeSize = shapeInfo.size();
//         if (shapeSize == DYNAMIC_BATCH_SIZE) { // dynamic batch, type is 1
//             ACL_LOG_DEBUG("Get dynamic batch gear index, dynamicType[%d], modelId[%u]", dynamicType,
//                           modelDesc->modelId);
//             for (size_t i = 0U; i < modelDesc->dynamicBatch.size(); ++i) {
//                 // shapeInfo[0] is current batch size
//                 if (shapeInfo[0U] == modelDesc->dynamicBatch[i]) {
//                     curGearIndex = i;
//                     return ACL_SUCCESS;
//                 }
//             }
//         } else if (shapeSize == DYNAMIC_HW_SIZE) { // dynamic hw, type is 2
//             ACL_LOG_DEBUG("Get dynamic hw gear index, dynamicType[%d], modelId[%u]", dynamicType, modelDesc->modelId);
//             for (size_t i = 0U; i < modelDesc->dynamicHW.size(); ++i) {
//                 // shapeInfo is current hw
//                 if (shapeInfo == modelDesc->dynamicHW[i]) {
//                     curGearIndex = i;
//                     return ACL_SUCCESS;
//                 }
//             }
//         } else {
//             ACL_LOG_INNER_ERROR("[Check][dynamicType]dynamicType[%d] is invalid", dynamicType);
//         }
//     }
//
//     return ACL_ERROR_FAILURE;
// }
//
// static aclError GetCurOuputShapeInfo(const aclmdlDesc *const modelDesc, const size_t idex,
//                                      const size_t curGearIndex, aclmdlIODims *const dims)
// {
//     ACL_LOG_DEBUG("curGearIndex is %zu, dynamicOutputShapeInfoSize is %zu , modelId is %u",
//         curGearIndex, modelDesc->dynamicOutputShape.size(), modelDesc->modelId);
//     for (auto &it : modelDesc->dynamicOutputShape) {
//         if ((it.size() < MIN_OUTPUT_SHAPE_INFO_SIZE) || (it.size() > MAX_OUTPUT_SHAPE_INFO_SIZE)) {
//             ACL_LOG_INNER_ERROR("[Check][dynamicOutputShape]output shape info size[%zu] is invalid, range is "
//                 "[%zu, %zu]", it.size(), MIN_OUTPUT_SHAPE_INFO_SIZE, MAX_OUTPUT_SHAPE_INFO_SIZE);
//             return ACL_ERROR_FAILURE;
//         }
//         // -1 represents static output gear index value
//         // it[0] is gear index and it[1] is output index
//         if (((static_cast<int64_t>(curGearIndex) == it[0U]) || (it[0U] == -1)) &&
//             (static_cast<int64_t>(idex) == it[1U])) {
//             int32_t idx = 0;
//             for (size_t i = 2U; i < it.size(); ++i) { // from the third element is shape info
//                 dims->dims[idx] = it[i];
//                 idx++;
//             }
//             dims->dimCount = it.size() - 2U;
//             const aclmdlTensorDesc &tensorDesc = modelDesc->outputDesc[idex];
//             const auto ret = GetTensorDescNameToDims(modelDesc, tensorDesc.name, TensorType::OUTPUT_TENSOR_TYPE, idex,
//                                                      dims);
//             if (ret != ACL_SUCCESS) {
//                 ACL_LOG_INNER_ERROR("[Get][TensorDescName]get tensor desc name to dims failed, errorCode = %d", ret);
//                 return ret;
//             }
//             return ACL_SUCCESS;
//         }
//     }
//
//     return ACL_ERROR_FAILURE;
// }
//
// static void UpdateGraphOptions(const std::string &key, const std::string &value)
// {
//     auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
//     options[key] = value;
//     ge::GetThreadLocalContext().SetGraphOption(options);
// }
//
// static const char *aclmdlGetNameByIndex(const std::vector<aclmdlTensorDesc> &desc, const size_t idx)
// {
//     if (idx >= desc.size()) {
//         ACL_LOG_ERROR("[Check][index]get name by index failed, index[%zu] is larger than or equal to desc size[%zu]",
//             idx, desc.size());
//         const std::string errMsg = acl::AclErrorLogManager::FormatStr("cannot larger than or equal to desc size[%zu]",
//             desc.size());
//         acl::AclErrorLogManager::ReportInputError(acl::INVALID_PARAM_MSG,
//             std::vector<const char *>({"param", "value", "reason"}),
//             std::vector<const char *>({"index", std::to_string(idx).c_str(), errMsg.c_str()}));
//         return "";
//     }
//
//     return desc[idx].name.c_str();
// }
//
// static aclFormat aclmdlGetFormat(const std::vector<aclmdlTensorDesc> &desc, const size_t idx)
// {
//     if (idx >= desc.size()) {
//         ACL_LOG_INNER_ERROR("[Check][index]get data format by index failed, index[%zu] is larger "
//             "than or equal to desc size[%zu]", idx, desc.size());
//         return ACL_FORMAT_UNDEFINED;
//     }
//
//     return desc[idx].format;
// }
//
// static aclDataType aclmdlGetDataType(const std::vector<aclmdlTensorDesc> &desc, const size_t idx)
// {
//     if (idx >= desc.size()) {
//         ACL_LOG_INNER_ERROR("[Check][Index]get data type by index failed, index[%zu] is larger than or "
//             "equal to desc size[%zu]", idx, desc.size());
//         return ACL_DT_UNDEFINED;
//     }
//
//     return desc[idx].dataType;
// }
//
// static aclError aclmdlGetIndexByName(const std::vector<aclmdlTensorDesc> &desc,
//     const char_t *const name, size_t *const idx)
// {
//     ACL_REQUIRES_NOT_NULL(name);
//     ACL_REQUIRES_NOT_NULL(idx);
//
//     const std::string tensorName(name);
//     for (size_t i = 0U; i < desc.size(); ++i) {
//         if (desc[i].name == tensorName) {
//             *idx = i;
//             ACL_LOG_DEBUG("success to get tensor[%s] index[%zu]", name, *idx);
//             return ACL_SUCCESS;
//         }
//     }
//
//     ACL_LOG_INNER_ERROR("[Get][Index]get index by name failed, cannot find tensor name[%s]", name);
//     return ACL_ERROR_INVALID_PARAM;
// }
//
// // try to transfer conversion name to real tensor name, it will return nullptr if conversion name isn't
// // satisfy condition
// static const char_t *TransTensorNameToReal(const aclmdlDesc *const modelDesc, const std::string &tensorName)
// {
//     std::vector<std::string> valArr;
//     acl::StringUtils::Split(tensorName, '_', valArr);
//     if ((valArr.size() != TENSOR_NAME_ATTR_NUM) && (valArr.size() != (TENSOR_NAME_ATTR_NUM + 1U))) {
//         ACL_LOG_INNER_ERROR("[Check][Params]tensorName[%s] cannot be devided into %zu parts",
//             tensorName.c_str(), TENSOR_NAME_ATTR_NUM);
//         return nullptr;
//     }
//     if (valArr[0U] != TENSOR_NAME_PREFIX) {
//         ACL_LOG_INNER_ERROR("[Check][Param]cannot find Attr[%s] in tensorName[%s]",
//             TENSOR_NAME_PREFIX, tensorName.c_str());
//         return nullptr;
//     }
//     const int32_t base = 10;
//     if ((valArr[1U] == MODEL_ID_STR) && (acl::StringUtils::IsDigit(valArr[2U]))) {
//         const auto modelId = strtoul(valArr[2U].c_str(), nullptr, base);
//         if (modelId != modelDesc->modelId) {
//             ACL_LOG_INNER_ERROR("[Check][modelId]modelId[%lu] is invalid, tensorName[%s]", modelId, tensorName.c_str());
//             return nullptr;
//         }
//     } else {
//         ACL_LOG_INNER_ERROR("[Check][modelId]cannot find attr[%s] or modelId in tensorName[%s]",
//             MODEL_ID_STR, tensorName.c_str());
//         return nullptr;
//     }
//     if (acl::StringUtils::IsDigit(valArr[4U])) {
//         const auto idex = strtoul(valArr[4U].c_str(), nullptr, base);
//         if (valArr[3U] == TENSOR_INPUT_STR) {
//             if (idex >= modelDesc->inputDesc.size()) {
//                 ACL_LOG_INNER_ERROR("[Check][index]inputDesc index[%lu] should be in [0, %zu), tensorName[%s]",
//                     idex, modelDesc->inputDesc.size(), tensorName.c_str());
//                 return nullptr;
//             }
//             return modelDesc->inputDesc[idex].name.c_str();
//         }
//         if (valArr[3U] == TENSOR_OUTPUT_STR) {
//             if (idex >= modelDesc->outputDesc.size()) {
//                 ACL_LOG_INNER_ERROR("[Check][index]outputDesc index[%lu] should be in [0, %zu), tensorName[%s]", idex,
//                     modelDesc->outputDesc.size(), tensorName.c_str());
//                 return nullptr;
//             }
//             return modelDesc->outputDesc[idex].name.c_str();
//         }
//     }
//
//     ACL_LOG_INNER_ERROR("[Find][Attr]cannot find [input_%s] or [ouput_%s] in tensorName[%s]", valArr[4U].c_str(),
//         valArr[4U].c_str(), tensorName.c_str());
//     return nullptr;
// }
//
// static size_t aclmdlGetTensorSize(aclmdlTensorDesc &tensorDesc, size_t idx)
// {
//     std::vector<int64_t> &dims = tensorDesc.dims;
//     bool needCalcByMaxShapeRange = false;
//     for (size_t i = 0U; i < dims.size(); ++i) {
//         if (dims[i] < 0) {
//             needCalcByMaxShapeRange = true;
//             break;
//         }
//     }
//
//     if (tensorDesc.shapeRanges.empty()) {
//         needCalcByMaxShapeRange = false;
//     }
//
//     if (needCalcByMaxShapeRange) {
//         std::vector<std::pair<int64_t, int64_t>> &shapeRanges = tensorDesc.shapeRanges;
//         const size_t elementTypeSize = aclDataTypeSize(tensorDesc.dataType);
//         size_t outputSizeByMaxShapeRange = elementTypeSize;
//         for (size_t i = 0U; i < shapeRanges.size(); ++i) {
//             if (shapeRanges[i].second <= 0) {
//                 ACL_LOG_INFO("max shape of shapeRanges[%zu] is [%ld], index[%zu]",
//                              i, shapeRanges[i].second, idx);
//                 return 0U;
//             }
//             if (acl::CheckSizeTMultiOverflow(outputSizeByMaxShapeRange, static_cast<size_t>(shapeRanges[i].second),
//                                              outputSizeByMaxShapeRange) == ACL_ERROR_FAILURE) {
//                 return 0U;
//             }
//         }
//         return outputSizeByMaxShapeRange;
//     }
//
//     return tensorDesc.size;
// }
//
// static void GetTensorInfo(std::vector<aclmdlTensorDesc> &inputDesc, const gert::ModelIoDesc *const inputs,
//                           size_t &inputNum)
// {
//     for (size_t i = 0U; i < inputNum; ++i) {
//         aclmdlTensorDesc tensorDesc;
//         const auto tempPtr = inputs + i;
//         tensorDesc.size = static_cast<size_t>(tempPtr->GetSize());
//         std::string inputStr;
//         const char_t *const inputName = tempPtr->GetName();
//         if (inputName != nullptr) {
//             inputStr = std::string(inputName);
//         }
//         tensorDesc.name = inputStr;
//         tensorDesc.format = static_cast<aclFormat>(tempPtr->GetOriginFormat());
//         tensorDesc.dataType = static_cast<aclDataType>(tempPtr->GetDataType());
//         const gert::Shape &shape = tempPtr->GetOriginShape();
//         for (size_t j = 0U; j < shape.GetDimNum(); ++j) {
//             tensorDesc.dims.emplace_back(shape.GetDim(j));
//         }
//         const auto &shapeRangeVector = tempPtr->GetOriginShapeRangeVector();
//         (void)tensorDesc.shapeRanges.insert(tensorDesc.shapeRanges.cend(),
//                                             shapeRangeVector.cbegin(), shapeRangeVector.cend());
//         const gert::Shape &aippShapeV2 = tempPtr->GetAippShape();
//         for (size_t j = 0U; j < aippShapeV2.GetDimNum(); ++j) {
//             tensorDesc.dimsV2.emplace_back(aippShapeV2.GetDim(j));
//         }
//         inputDesc.push_back(tensorDesc);
//     }
// }
//
// static aclError RuntimeV2GetDesc(aclmdlDesc * const modelDesc, const uint32_t modelId)
// {
//     const auto executor = acl::AclResourceManager::GetInstance().GetExecutor(modelId);
//     if (executor == nullptr) {
//         ACL_LOG_ERROR("input modelId[%u] is invalid while get executor", modelId);
//         return static_cast<aclError>(ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
//     }
//     const auto &geModelDesc = executor->GetModelDesc();
//     size_t inputNum = 0U;
//     size_t outputNum = 0U;
//     const gert::ModelIoDesc *const inputs = geModelDesc.GetAllInputsDesc(inputNum);
//     GetTensorInfo(modelDesc->inputDesc, inputs, inputNum);
//     const gert::ModelIoDesc *const outputs = geModelDesc.GetAllOutputsDesc(outputNum);
//     GetTensorInfo(modelDesc->outputDesc, outputs, outputNum);
//
//     modelDesc->modelId = modelId;
//     aclError retVal = acl::RuntimeV2GetDynamicTensorInfo(modelDesc, geModelDesc);
//     if (retVal != ACL_SUCCESS) {
//         ACL_LOG_INNER_ERROR("[Get][DynamicTensorInfo]get model dynamic info failed, result[%d], model id[%u]",
//             retVal, modelId);
//         return retVal;
//     }
//
//     retVal = acl::RuntimeV2GetModelOutputShapeInfo(modelDesc, geModelDesc);
//     if (retVal != ACL_SUCCESS) {
//         ACL_LOG_INNER_ERROR("[Get][ModelOutputShapeInfo]get model output shape info failed, result[%d], model id[%u]",
//             retVal, modelId);
//         return retVal;
//     }
//
//     ACL_LOG_INFO("successfully execute aclmdlGetDesc, model id[%u]", modelId);
//     return ACL_SUCCESS;
// }
// }

aclError aclmdlGetDescImplV2(aclmdlDesc *modelDesc, uint32_t modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

// static void GetModelTensorDesc(const ge::ModelInOutInfo &info, aclmdlDesc *modelDesc, bool isInput)
// {
//     const auto &descs = isInput ? info.input_desc : info.output_desc;
//     for (const auto &desc : descs) {
//         aclmdlTensorDesc tmpDesc;
//         tmpDesc.name = desc.name;
//         tmpDesc.size = desc.size;
//         tmpDesc.format = (desc.format != ge::FORMAT_RESERVED) ?
//                 static_cast<aclFormat>(desc.format) : ACL_FORMAT_UNDEFINED;
//         tmpDesc.dataType = (desc.dataType != ge::DT_UNDEFINED) ?
//                 static_cast<aclDataType>(desc.dataType) : ACL_DT_UNDEFINED;
//         tmpDesc.dims = desc.dims;
//         tmpDesc.dimsV2 = desc.dimsV2;
//         tmpDesc.shapeRanges = desc.shape_ranges;
//         if (isInput) {
//             modelDesc->inputDesc.emplace_back(tmpDesc);
//         } else {
//             modelDesc->outputDesc.emplace_back(tmpDesc);
//         }
//     }
// }

// static aclError GetDescFromMem(const ge::ModelData &modelData, const ge::GeExecutor &executor, aclmdlDesc *modelDesc)
// {
//     ACL_LOG_INFO("call ge interface GetModelDescInfoFromMem");
//     ge::ModelInOutInfo info;
//     const auto ret = executor.GetModelDescInfoFromMem(modelData, info);
//     if (ret != ge::SUCCESS) {
//         ACL_LOG_CALL_ERROR("GetModelDescInfoFromMem failed");
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     GetModelTensorDesc(info, modelDesc, true);
//     GetModelTensorDesc(info, modelDesc, false);
//     modelDesc->dynamicBatch = info.dynamic_batch;
//     modelDesc->dynamicHW = info.dynamic_hw;
//     modelDesc->dynamicDims = info.dynamic_dims;
//     ACL_REQUIRES_OK(acl::GetModelOutputShapeInfoHelp(modelDesc, info.dynamic_output_shape));
//     modelDesc->dataNameOrder = info.data_name_order;
//     return ACL_SUCCESS;
// }

aclError aclmdlGetDescFromFileImplV2(aclmdlDesc *modelDesc, const char *modelPath)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescFromMemImplV2(aclmdlDesc *modelDesc, const void *model, size_t modelSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetNumInputsImplV2(aclmdlDesc *modelDesc)
{
    return 0;
}

size_t aclmdlGetNumOutputsImplV2(aclmdlDesc *modelDesc)
{
    return 0;
}

size_t aclmdlGetInputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    return 0;
}

size_t aclmdlGetOutputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    return 0;
}

aclmdlExecConfigHandle *aclmdlCreateExecConfigHandleImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyExecConfigHandleImplV2(const aclmdlExecConfigHandle *handle)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlDataset *aclmdlCreateDatasetImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDatasetImplV2(const aclmdlDataset *dataset)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlAddDatasetBufferImplV2(aclmdlDataset *dataset, aclDataBuffer *dataBuffer)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetDatasetNumBuffersImplV2(const aclmdlDataset *dataset)
{
    return 0;
}

aclDataBuffer *aclmdlGetDatasetBufferImplV2(const aclmdlDataset *dataset, size_t index)
{
    return nullptr;
}

aclTensorDesc *aclmdlGetDatasetTensorDescImplV2(const aclmdlDataset *dataset, size_t index)
{
    return nullptr;
}

aclError aclmdlSetDatasetTensorDescImplV2(aclmdlDataset *dataset, aclTensorDesc *tensorDesc, size_t index)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

// static aclError UnloadRt2Model(const uint32_t modelId, const bool isSessionShared)
// {
//     const auto executor = acl::AclResourceManager::GetInstance().GetExecutor(modelId);
//     ge::graphStatus ret = ge::GRAPH_SUCCESS;
//     if (executor != nullptr) {
//         ret  = executor->UnLoad();
//     } else {
//         ACL_LOG_ERROR("modelId[%u] is invalid", modelId);
//         return static_cast<aclError>(ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
//     }
//     if (ret != ge::GRAPH_SUCCESS) {
//         ACL_LOG_CALL_ERROR("[Unload][Model]failed to unload model, modelId is %u, errorCode is %u", modelId, ret);
//         return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//     }
//     auto session = acl::AclResourceManager::GetInstance().GetRtSession(modelId);
//     // shared session can not destroy
//     if ((session != nullptr ) && !isSessionShared) {
//       session->DestroyResources();
//     }
//     return acl::AclResourceManager::GetInstance().DeleteExecutor(modelId);
// }

// static aclError UnloadModelInner(const uint32_t modelId, const bool isSessionShared = false)
// {
//     const auto om2_executor = acl::AclResourceManager::GetInstance().GetOm2Executor(modelId);
//     if (om2_executor != nullptr) {
//         const auto ret = acl::AclResourceManager::GetInstance().DeleteOm2Executor(modelId);
//         if (ret != ACL_SUCCESS) {
//           ACL_LOG_ERROR("failed to unload model, modelId is %u, errorCode is %u", modelId, ret);
//           return ret;
//         }
//     } else if ((acl::AclResourceManager::GetInstance().IsRuntimeV2Enable(true)) &&
//         (acl::AclResourceManager::GetInstance().GetExecutor(modelId) != nullptr)) {
//         const auto ret = UnloadRt2Model(modelId, isSessionShared);
//         if (ret != ACL_SUCCESS) {
//             ACL_LOG_ERROR("failed to unload model, modelId is %u, errorCode is %u", modelId, ret);
//             return ret;
//         }
//     } else {
//         ge::GeExecutor executor;
//         ACL_LOG_INFO("call ge interface executor.UnloadModel, modelId[%u]", modelId);
//         const ge::Status ret = executor.UnloadModel(modelId);
//         if (ret != ge::SUCCESS) {
//             ACL_LOG_CALL_ERROR("[Unload][Model]model unload failed, ge result[%u], modelId[%u]", ret, modelId);
//             return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
//         }
//     }
//     return ACL_SUCCESS;
// }

// static aclError QueryBundleSubModelInfo(const void *data, size_t modelSize, aclmdlBundleQueryInfo *queryInfo) {
//   std::vector<std::pair<size_t, size_t>> subModelOffsetAndSize;
//   size_t varSize = 0U;
//   ACL_REQUIRES_OK(acl::GetBundleNumAndOffset(data, modelSize, varSize, subModelOffsetAndSize));
//   queryInfo->varSize = static_cast<size_t>(varSize);
//   for (const auto &ele : subModelOffsetAndSize) {
//     acl::BundleSubModelInfo tmpInfo;
//     tmpInfo.offset = ele.first;
//     tmpInfo.modelSize = ele.second;
//     bool isSupportRT2 = false;
//     void *currentModePtr = ge::ValueToPtr(ge::PtrToValue(data) + ele.first);
//     ACL_REQUIRES_OK(acl::IsSupportRuntimeV2WithModelData(currentModePtr, ele.second, isSupportRT2));
//     // only static shape model can query size
//     if (!isSupportRT2) {
//       ge::GeExecutor executor;
//       ACL_REQUIRES_CALL_GE_OK(executor.GetMemAndWeightSize(currentModePtr, ele.second,
//                                                            tmpInfo.workSize, tmpInfo.weightSize), "Query size failed");
//     }
//     ACL_LOG_INFO("get work size %zu, weight size %zu", tmpInfo.workSize, tmpInfo.weightSize);
//     queryInfo->subModelInfos.emplace_back(tmpInfo);
//   }
//   return ACL_SUCCESS;
// }

// static aclError LoadBundleSubModelFromMem(const void *const currentModePtr, const size_t modelSize,
//                                           const std::string &modelPath, std::shared_ptr<gert::RtSession> &rtSession,
//                                           const ge::ModelLoadArg &loadArgs, uint32_t &currentModelId,
//                                           const char_t *const weightPath = nullptr, const int32_t priority = 0)
// {
//   bool isSupportRT2 = false;
//   ACL_REQUIRES_OK(acl::IsSupportRuntimeV2WithModelData(currentModePtr, modelSize, isSupportRT2));
//   aclError ret = ACL_SUCCESS;
//   if (isSupportRT2) {
//     ret = acl::RuntimeV2ModelLoadFromMemWithMem(currentModePtr, modelSize, modelPath,
//                                                 &currentModelId, loadArgs.weight_ptr, loadArgs.weight_size,
//                                                 weightPath, priority, loadArgs.file_constant_mems, rtSession);
//   } else {
//     ret = acl::ModelLoadFromMemWithMem(currentModePtr, modelSize, modelPath, &currentModelId, loadArgs, weightPath, priority);
//   }
//   return ret;
// }

// static aclError BundleInitFromMem(std::shared_ptr<const uint8_t> model, size_t modelSize, const std::string &modelPath,
//                                   void *varWeightPtr, size_t varWeightSize, uint32_t *bundleId)
// {
//   // get bundle num from file header
//   std::vector<std::pair<size_t, size_t>> subModelOffsetAndSize;
//   size_t varSize = 0U;
//   ACL_REQUIRES_OK(acl::GetBundleNumAndOffset(model.get(), modelSize, varSize, subModelOffsetAndSize));
//   if ((varWeightPtr != nullptr) && (varWeightSize < varSize)) {
//     ACL_LOG_ERROR("varWeightSize %zu is invalid, it cannot be smaller than model required size %zu", varWeightSize, varSize);
//     const std::string errMsg = "it cannot be smaller than model required size " + std::to_string(varSize);
//     acl::AclErrorLogManager::ReportInputError(acl::INVALID_PARAM_MSG,
//         std::vector<const char *>({"param", "value", "reason"}),
//         std::vector<const char *>({"varWeightSize", std::to_string(varWeightSize).c_str(), errMsg.c_str()}));
//     return ACL_ERROR_INVALID_PARAM;
//   }
//   auto rtSession = acl::AclResourceManager::GetInstance().CreateRtSession();
//   ACL_REQUIRES_NOT_NULL(rtSession);
//   rtSession->SetExternalVar(varWeightPtr, varWeightSize);
//   acl::AclResourceManager::GetInstance().AddExecutor(*bundleId, nullptr, rtSession);
//   acl::BundleModelInfo info;
//   info.isInit = true;
//   info.varSize = varSize;
//   info.fromFilePath = modelPath;
//   info.bundleModelSize = modelSize;
//   info.bundleModelData = model;
//   info.rtSession = rtSession;
//   for (const auto &offsetSize : subModelOffsetAndSize) {
//     acl::BundleSubModelInfo subInfo;
//     subInfo.offset = offsetSize.first;
//     subInfo.modelSize = offsetSize.second;
//     info.subModelInfos.emplace_back(subInfo);
//   }
//   acl::AclResourceManager::GetInstance().SetBundleInfo(*bundleId, info);
//   return ACL_SUCCESS;
// }

// static aclError BundleLoadFromMem(std::shared_ptr<const uint8_t> model, size_t modelSize, const std::string &modelPath,
//                                   uint32_t *bundleId)
// {
//   // BundleLoadFromMem = BundleInitFromMem + load sub model
//   ACL_REQUIRES_OK(BundleInitFromMem(model, modelSize, modelPath, nullptr, 0, bundleId));
//   acl::BundleModelInfo info;
//   ACL_REQUIRES_OK(acl::AclResourceManager::GetInstance().GetBundleInfo(*bundleId, info));
//   info.isInit = false;
//   const auto loadArgs = ConstructGeModelLoadArg(nullptr, 0, nullptr, 0, info.rtSession.get(), {});
//   for (const auto &subInfo : info.subModelInfos) {
//     uint32_t currentModelId = 0U;
//     void *currentModePtr = ge::ValueToPtr(ge::PtrToValue(model.get()) + subInfo.offset);
//     aclError ret = LoadBundleSubModelFromMem(currentModePtr, subInfo.modelSize, modelPath, info.rtSession,
//                                              loadArgs, currentModelId);
//     if (ret != ACL_SUCCESS) {
//       for (const auto &ele : info.loadedSubModelIdSet) {
//         (void)UnloadModelInner(ele);
//       }
//       return ret;
//     }
//     info.loadedSubModelId.emplace_back(currentModelId); // only BundleLoadFromMem need set
//     info.loadedSubModelIdSet.insert(currentModelId);
//   }
//   if (!info.fromFilePath.empty()) {
//     info.bundleModelData = nullptr; // need reset nullptr when aclmdlBundleLoadFromFile to ensure compatibility
//     info.bundleModelSize = 0U;
//   }
//   acl::AclResourceManager::GetInstance().SetBundleInfo(*bundleId, info);
//   return ACL_SUCCESS;
// }

aclError aclmdlBundleLoadFromFileImplV2(const char *modelPath, uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromMemImplV2(const void *model,  size_t modelSize, uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileWithMemImplV2(const char *modelPath, uint32_t *modelId,
                                         void *workPtr, size_t workSize,
                                         void *weightPtr, size_t weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemImplV2(const void *model, size_t modelSize, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelNumImplV2(uint32_t bundleId, size_t *modelNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelIdImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlBundleQueryInfo *aclmdlBundleCreateQueryInfoImplV2()
{
    return nullptr;
}

aclError aclmdlBundleDestroyQueryInfoImplV2(aclmdlBundleQueryInfo *queryInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromFileImplV2(const char* fileName, aclmdlBundleQueryInfo *queryInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromMemImplV2(const void *model, size_t modelSize, aclmdlBundleQueryInfo *queryInfo)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetQueryModelNumImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *modelNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetVarWeightSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *variableWeightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t index, size_t *workSize,
                                   size_t *constWeightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromFileImplV2(const char* modelPath, void *varWeightPtr, size_t varWeightSize,
                                        uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromMemImplV2(const void* model, size_t modelSize, void *varWeightPtr,
                                       size_t varWeightSize, uint32_t *bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

// static aclError GetTargetBundleInfo(uint32_t bundleId, acl::BundleModelInfo &bundleInfos) {
//   const std::unique_lock<std::mutex> lock(aclmdlBundleMutex);
//   ACL_REQUIRES_OK(acl::AclResourceManager::GetInstance().GetBundleInfo(bundleId, bundleInfos));
//   bool need_load_mem_from_file = !bundleInfos.isInit && !bundleInfos.fromFilePath.empty() &&
//                                  (bundleInfos.bundleModelData == nullptr);
//   if (need_load_mem_from_file) {
//     ACL_LOG_INFO("bundle mem should allocated again when aclmdlBundleLoadFromFile called");
//     ge::ModelData modelData;
//     modelData.om_path = bundleInfos.fromFilePath;
//     ACL_LOG_INFO("call ge interface gert::LoadDataFromFile");
//     ACL_REQUIRES_CALL_GE_OK(gert::LoadDataFromFile(bundleInfos.fromFilePath.c_str(), modelData),
//                             "load bundle om %s failed", bundleInfos.fromFilePath.c_str());
//     std::shared_ptr<uint8_t> data;
//     data.reset(ge::PtrToPtr<void, uint8_t>(modelData.model_data), std::default_delete<uint8_t[]>());
//     bundleInfos.bundleModelData = data;
//     bundleInfos.bundleModelSize = modelData.model_len;
//     acl::AclResourceManager::GetInstance().SetBundleInfo(bundleId, bundleInfos);
//   }
//   return ACL_SUCCESS;
// }

aclError aclmdlBundleLoadModelWithMemImplV2(uint32_t bundleId, size_t index, void *workPtr, size_t workSize,
                                            void *weightPtr, size_t weightSize, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithConfigImplV2(uint32_t bundleId, size_t index, aclmdlConfigHandle *handle,
                                               uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadModelImplV2(uint32_t bundleId, uint32_t modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithMemImplV2(const void *model, size_t modelSize,
                                        uint32_t *modelId, void *workPtr, size_t workSize,
                                        void *weightPtr, size_t weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId, const uint32_t *inputQ,
                                       size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithQImplV2(const void *model, size_t modelSize, uint32_t *modelId,
    const uint32_t *inputQ, size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteV2ImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output, aclrtStream stream,
                               const aclmdlExecConfigHandle *handle)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteAsyncImplV2(uint32_t modelId, const aclmdlDataset *input,
                                  aclmdlDataset *output, aclrtStream stream)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlUnloadImplV2(uint32_t modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadImplV2(uint32_t bundleId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeImplV2(const char *fileName, size_t *workSize, size_t *weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeFromMemImplV2(const void *model, size_t modelSize, size_t *workSize, size_t *weightSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicBatchSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, uint64_t batchSize)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicHWSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
    uint64_t height, uint64_t width)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputDynamicDimsImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, const aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsV2ImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsRangeImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODimsRange *dimsRange)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetCurOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetOpAttrImplV2(aclmdlDesc *modelDesc, const char *opName, const char *attr)
{
    return nullptr;
}

const char *aclmdlGetInputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return nullptr;
}

const char *aclmdlGetOutputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return nullptr;
}

aclFormat aclmdlGetInputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_FORMAT_UNDEFINED;
}

aclFormat aclmdlGetOutputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_FORMAT_UNDEFINED;
}

aclDataType aclmdlGetInputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_DT_UNDEFINED;
}

aclDataType aclmdlGetOutputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    return ACL_DT_UNDEFINED;
}

aclError aclmdlGetInputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicBatchImplV2(const aclmdlDesc *modelDesc, aclmdlBatch *batch)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicHWImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlHW *hw)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicGearCountImplV2(const aclmdlDesc *modelDesc, size_t index, size_t *gearCount)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims, size_t gearCount)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlCreateAndGetOpDescImplV2(uint32_t deviceId, uint32_t streamId, uint32_t taskId, char *opName,
    size_t opNameLen, aclTensorDesc **inputDesc, size_t *numInputs, aclTensorDesc **outputDesc, size_t *numOutputs)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

// static aclError LoadFromFile(const aclmdlConfigHandle *handle, const std::vector<ge::FileConstantMem> &fileConstantMems,
//                              uint32_t *const modelId)
// {
//     bool isSupportRT2 = false;
//     bool isSupportOm2 = false;
//     ACL_REQUIRES_OK(acl::DetectModelTypeInLoadWithConfig(handle, handle->loadPath.c_str(), nullptr, 0, isSupportRT2,
//                                                          isSupportOm2));
//     if (isSupportOm2) {
//         ACL_REQUIRES_OK(CheckOm2UserLoadConfigOptValid(handle));
//         gert::Om2ModelLoadArg loadArgs;
//         ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs, nullptr, fileConstantMems));
//         return acl::Om2ModelLoadFromFileWithMem(handle->loadPath.c_str(), modelId, loadArgs);
//     }
//     if (isSupportRT2) {
//         return acl::RuntimeV2ModelLoadFromFileWithMem(handle->loadPath.c_str(), modelId, nullptr, 0U,
//                                                       handle->priority, fileConstantMems);
//     }
//     ge::ModelLoadArg loadArgs{};
//     loadArgs.file_constant_mems = fileConstantMems;
//     loadArgs.need_clear_dfx_cache = handle->withoutGraph;
//     return acl::ModelLoadFromFileWithMem(handle->loadPath.c_str(), modelId, loadArgs, handle->priority);
// }

// static aclError LoadFromFileWithMem(const aclmdlConfigHandle *handle, const std::vector<ge::FileConstantMem> &fileConstantMems,
//                                     uint32_t *const modelId)
// {
//     bool isSupportRT2 = false;
//     bool isSupportOm2 = false;
//     ACL_REQUIRES_OK(acl::DetectModelTypeInLoadWithConfig(handle, handle->loadPath.c_str(), nullptr, 0, isSupportRT2,
//                                                          isSupportOm2));
//     if (isSupportOm2) {
//         ACL_REQUIRES_OK(CheckOm2UserLoadConfigOptValid(handle));
//         gert::Om2ModelLoadArg loadArgs;
//         ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(handle->workPtr, handle->workSize, handle->weightPtr,
//             handle->weightSize, loadArgs, nullptr, fileConstantMems));
//         return acl::Om2ModelLoadFromFileWithMem(handle->loadPath.c_str(), modelId, loadArgs);
//     }
//     if (isSupportRT2) {
//         return acl::RuntimeV2ModelLoadFromFileWithMem(handle->loadPath.c_str(), modelId, handle->weightPtr,
//                                                       handle->weightSize, handle->priority,
//                                                       fileConstantMems);
//     }
//     const auto loadArgs = ConstructGeModelLoadArg(handle->workPtr, handle->workSize, handle->weightPtr,
//         handle->weightSize, nullptr, fileConstantMems, handle->withoutGraph);
//     return acl::ModelLoadFromFileWithMem(handle->loadPath.c_str(), modelId, loadArgs, handle->priority);
// }

// static aclError LoadFromMem(const aclmdlConfigHandle *handle, const std::vector<ge::FileConstantMem> &fileConstantMems,
//                             uint32_t *const modelId)
// {
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(handle->mdlAddr);
//     bool isSupportRT2 = false;
//     bool isSupportOm2 = false;
//     ACL_REQUIRES_OK(acl::DetectModelTypeInLoadWithConfig(handle, nullptr, handle->mdlAddr, handle->mdlSize,
//                                                      isSupportRT2, isSupportOm2));
//     if (isSupportOm2) {
//         ACL_REQUIRES_OK(CheckOm2UserLoadConfigOptValid(handle));
//         gert::Om2ModelLoadArg loadArgs;
//         ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs, nullptr, fileConstantMems));
//         return acl::Om2ModelLoadFromMemWithMem(handle->mdlAddr, handle->mdlSize, modelId, loadArgs);
//     }
//     if (isSupportRT2) {
//         return acl::RuntimeV2ModelLoadFromMemWithMem(handle->mdlAddr, handle->mdlSize, handle->loadPath, modelId,
//                                                      nullptr, 0U, handle->weightPath.c_str(), handle->priority,
//                                                      fileConstantMems);
//     }
//     ge::ModelLoadArg loadArgs{};
//     loadArgs.file_constant_mems = fileConstantMems;
//     loadArgs.need_clear_dfx_cache = handle->withoutGraph;
//     return acl::ModelLoadFromMemWithMem(handle->mdlAddr, handle->mdlSize, "", modelId, loadArgs,
//                                         handle->weightPath.c_str(), handle->priority);
// }

// static aclError LoadFromMemWithMem(const aclmdlConfigHandle *handle, const std::vector<ge::FileConstantMem> &fileConstantMems,
//                                    uint32_t *const modelId)
// {
//     ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(handle->mdlAddr);
//     bool isSupportRT2 = false;
//     bool isSupportOm2 = false;
//     ACL_REQUIRES_OK(acl::DetectModelTypeInLoadWithConfig(handle, nullptr, handle->mdlAddr, handle->mdlSize,
//                                                      isSupportRT2, isSupportOm2));
//     if (isSupportOm2) {
//         ACL_REQUIRES_OK(CheckOm2UserLoadConfigOptValid(handle));
//         gert::Om2ModelLoadArg loadArgs;
//         ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(handle->workPtr, handle->workSize, handle->weightPtr,
//             handle->weightSize, loadArgs, nullptr, fileConstantMems));
//         return acl::Om2ModelLoadFromMemWithMem(handle->mdlAddr, handle->mdlSize, modelId, loadArgs);
//     }
//     if (isSupportRT2) {
//         return acl::RuntimeV2ModelLoadFromMemWithMem(handle->mdlAddr, handle->mdlSize, handle->loadPath, modelId,
//                                                      handle->weightPtr, handle->weightSize,
//                                                      handle->weightPath.c_str(), handle->priority, fileConstantMems);
//     }
//     const auto loadArgs = ConstructGeModelLoadArg(handle->workPtr, handle->workSize, handle->weightPtr,
//         handle->weightSize, nullptr, fileConstantMems, handle->withoutGraph);
//     return acl::ModelLoadFromMemWithMem(handle->mdlAddr, handle->mdlSize, handle->loadPath, modelId, loadArgs,
//                                         handle->weightPath.c_str(), handle->priority);
// }

// static aclError LoadFromFileWithQ(const aclmdlConfigHandle *handle,
//                                   const std::vector<ge::FileConstantMem> &fileConstantMems,
//                                   uint32_t *const modelId)
// {
//     if (aclmdlCheckQueueParam(handle->inputQ, handle->inputQNum, handle->outputQ, handle->outputQNum) !=
//         ACL_SUCCESS) {
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     bool isSupportOm2 = false;
//     ACL_REQUIRES_OK(gert::IsOm2Model(handle->loadPath.c_str(), isSupportOm2));
//     if (isSupportOm2) {
//         ACL_LOG_INNER_ERROR("[Load][Model]model load type[%zu] is not supported in om2", handle->mdlLoadType);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     std::vector<uint32_t> inputQVec(handle->inputQ, handle->inputQ + handle->inputQNum);
//     std::vector<uint32_t> outputQVec(handle->outputQ, handle->outputQ + handle->outputQNum);
//     ge::ModelQueueArg args{std::move(inputQVec), std::move(outputQVec),
//                         fileConstantMems, handle->withoutGraph};
//     return acl::ModelLoadFromFileWithQ(handle->loadPath.c_str(), modelId, args, handle->priority);
// }

// static aclError LoadFromMemWithQ(const aclmdlConfigHandle *handle,
//                                  const std::vector<ge::FileConstantMem> &fileConstantMems,
//                                 uint32_t *const modelId)
// {
//     if (aclmdlCheckQueueParam(handle->inputQ, handle->inputQNum, handle->outputQ, handle->outputQNum) !=
//         ACL_SUCCESS) {
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     bool isSupportOm2 = false;
//     ACL_REQUIRES_OK(gert::IsOm2Model(handle->mdlAddr, handle->mdlSize, isSupportOm2));
//     if (isSupportOm2) {
//         ACL_LOG_INNER_ERROR("[Load][Model] model load type[%zu] is not supported in om2", handle->mdlLoadType);
//         return ACL_ERROR_INVALID_PARAM;
//     }
//
//     std::vector<uint32_t> inputQVec(handle->inputQ, handle->inputQ + handle->inputQNum);
//     std::vector<uint32_t> outputQVec(handle->outputQ, handle->outputQ + handle->outputQNum);
//     ge::ModelQueueArg que_args{std::move(inputQVec), std::move(outputQVec),
//             fileConstantMems, handle->withoutGraph};
//     return acl::ModelLoadFromMemWithQ(handle->mdlAddr, handle->mdlSize, modelId, que_args, handle->priority);
// }

aclError aclmdlLoadWithConfigImplV2(const aclmdlConfigHandle *handle, uint32_t *modelId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetTensorRealNameImplV2(const aclmdlDesc *modelDesc, const char *name)
{
    return nullptr;
}

aclError aclRecoverAllHcclTasksImplV2(int32_t deviceId)
{
    return ACL_ERROR_API_NOT_SUPPORT;
}
