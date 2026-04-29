/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "model/acl_model_impl_v2.h"
#include "model_desc_internal.h"
#include "common/prof_api_reg.h"
#include "common/log_inner.h"
#include "common/error_codes_inner.h"
#include "acl_resource_manager.h"
#include "acl_resource_manager_v2.h"
#include "framework/runtime/om2_context.h"
#include "framework/runtime/om2_model_executor.h"
#include "framework/runtime/gert_api.h"
#include "types/tensor_desc_internal.h"
#include "types/data_buffer_internal.h"
#include "acl/acl_rt.h"
#include "model_common.h"
#include "securec.h"

namespace {
constexpr int32_t DEFAULT_SYNC_TIMEOUT = -1;
constexpr size_t DYNAMIC_BATCH_SIZE = 1U;
constexpr size_t DYNAMIC_HW_SIZE = 2U;

// OM2 supported load config options
const std::unordered_set<aclmdlConfigAttr> kOm2SupportedLoadConfigOpts = {
    ACL_MDL_LOAD_TYPE_SIZET,
    ACL_MDL_PATH_PTR,
    ACL_MDL_MEM_ADDR_PTR,
    ACL_MDL_MEM_SIZET,
    ACL_MDL_WEIGHT_ADDR_PTR,
    ACL_MDL_WEIGHT_SIZET,
    ACL_MDL_WORKSPACE_ADDR_PTR,
    ACL_MDL_WORKSPACE_SIZET
};

// Helper function to set device ID in OM2 model load argument
aclError SetOm2ModelLoadArgDevice(gert::Om2ModelLoadArg &loadArgs) {
    int32_t deviceId = -1;
    const auto ret = aclrtGetDevice(&deviceId);
    if ((ret != ACL_SUCCESS) || (deviceId < 0)) {
        ACL_LOG_ERROR("[OM2][GetDevice] aclrtGetDevice failed, ret[%u], deviceId[%d]", ret, deviceId);
        return ret == ACL_SUCCESS ? ACL_ERROR_INVALID_PARAM : ret;
    }
    loadArgs.device_id = deviceId;
    return ACL_SUCCESS;
}

gert::Shape ConstructRtShapeFromShape(const ge::Shape &shape)
{
    std::vector<int64_t> dims;
    for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
        dims.push_back(shape.GetDim(i));
    }
    // Use the vector constructor for gert::Shape
    gert::Shape rtShape;
    for (const auto &dim : dims) {
        rtShape.AppendDim(dim);
    }
    return rtShape;
}

aclError PrepareOm2Tensor(std::vector<gert::Tensor> &tensor, std::vector<gert::Tensor *> &vec,
    const size_t inputNum, const aclmdlDataset *const dataset, const std::vector<ge::TensorDesc> &tensorDesc,
    const uint32_t modelId)
{
    for (size_t i = 0UL; i < inputNum; ++i) {
        const auto dataBuffer = dataset->blobs[i].dataBuf;
        if (dataBuffer == nullptr) {
            ACL_LOG_ERROR("[Check][dataBuffer]input dataset blobs is null, modelId[%d], index[%zu]", modelId, i);
            return ACL_ERROR_INVALID_PARAM;
        }
        tensor[i].MutableTensorData().SetPlacement(gert::kOnDeviceHbm);
        (void)tensor[i].MutableTensorData().SetAddr(dataBuffer->data, nullptr);
        tensor[i].MutableTensorData().SetSize(dataBuffer->length);
        tensor[i].MutableOriginShape() = ConstructRtShapeFromShape(tensorDesc[i].GetOriginShape());
        tensor[i].MutableStorageShape() = ConstructRtShapeFromShape(tensorDesc[i].GetShape());
        tensor[i].SetStorageFormat(tensorDesc[i].GetFormat());
        tensor[i].SetOriginFormat(tensorDesc[i].GetOriginFormat());
        tensor[i].SetDataType(tensorDesc[i].GetDataType());
        vec[i] = &(tensor[i]);
    }
    return ACL_SUCCESS;
}

aclError Om2GetModelTensorDesc(std::vector<ge::TensorDesc> &inputDesc, std::vector<ge::TensorDesc> &outputDesc,
    size_t &inputNum, size_t &outputNum, const std::shared_ptr<gert::Om2ModelExecutor> &executor,
    const aclmdlDataset *const input, const aclmdlDataset *const output, const uint32_t modelId)
{
    ge::Status getDescRet = executor->GetModelDescInfo(inputDesc, outputDesc);
    if (getDescRet != ge::SUCCESS) {
        ACL_LOG_ERROR("[Get][ModelDesc]Get model desc info failed, ge result[%u], modelId[%u]", getDescRet, modelId);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(getDescRet));
    }

    inputNum = inputDesc.size();
    outputNum = outputDesc.size();
    ACL_LOG_INFO("Om2GetModelTensorDesc get model input num %zu, output num %zu, input blobs num %zu, output blobs num %zu",
                 inputNum, outputNum, input->blobs.size(), output->blobs.size());
    if (input->blobs.size() != inputNum) {
        ACL_LOG_ERROR("Input blobs size mismatch. actual_size[%zu], expected_size[%zu]", input->blobs.size(), inputNum);
        return ACL_ERROR_INVALID_PARAM;
    }

    if (output->blobs.size() != outputNum) {
        ACL_LOG_ERROR("Output blobs size mismatch. actual_size[%zu], expected_size[%zu]", output->blobs.size(),
                      outputNum);
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

aclError Om2UpdateOutputTensorDesc(aclmdlDataset *const &output, std::vector<gert::Tensor> &outputTensor, const bool isAsync)
{
    for (size_t i = 0UL; i < output->blobs.size(); ++i) {
        if (output->blobs[i].tensorDesc != nullptr) {
            aclDestroyTensorDesc(output->blobs[i].tensorDesc);
        }
        output->blobs[i].tensorDesc = aclCreateTensorDesc(ACL_DT_UNDEFINED, 0, nullptr, ACL_FORMAT_UNDEFINED);
    }

    for (size_t i = 0UL; i < outputTensor.size(); ++i) {
        if (output->blobs[i].tensorDesc != nullptr) {
            output->blobs[i].tensorDesc->dims.clear();
            const ge::Format format = outputTensor[i].GetFormat().GetStorageFormat();
            const ge::DataType dataType = outputTensor[i].GetDataType();
            for (size_t idx = 0U; idx < outputTensor[i].MutableStorageShape().GetDimNum(); ++idx) {
                output->blobs[i].tensorDesc->dims.push_back(outputTensor[i].MutableStorageShape().GetDim(idx));
            }
            if (format != ge::FORMAT_RESERVED) {
                output->blobs[i].tensorDesc->format = static_cast<aclFormat>(format);
            }
            if (dataType != ge::DT_UNDEFINED) {
                output->blobs[i].tensorDesc->dataType = static_cast<aclDataType>(dataType);
            }
        }

        auto &dataBuffer = output->blobs[i].dataBuf;
        if ((dataBuffer->data == nullptr) && (!isAsync)) {
            ACL_REQUIRES_NOT_NULL(outputTensor[i].MutableTensorData().GetAddr());
            const auto outputSize = outputTensor[i].MutableTensorData().GetSize();
            ACL_REQUIRES_CALL_RTS_OK(
                aclrtMalloc(reinterpret_cast<void **>(&dataBuffer->data), outputSize, ACL_MEM_TYPE_HIGH_BAND_WIDTH),
                aclrtMalloc);
            ACL_REQUIRES_CALL_RTS_OK(
                aclrtMemcpy(dataBuffer->data, outputSize, outputTensor[i].MutableTensorData().GetAddr(), outputSize,
                            ACL_MEMCPY_DEVICE_TO_DEVICE),
                aclrtMemcpy);
            dataBuffer->length = outputSize;
            ACL_LOG_DEBUG("ModelExecute, assign acl-malloced output addr to user-defined buffer, addr:[%p], len:[%lu]",
                          dataBuffer->data, dataBuffer->length);
        }
    }
    return ACL_SUCCESS;
}

// Internal OM2 model loading functions
aclError ConstructOm2ModelLoadArg(void *workPtr, size_t workSize, void *weightPtr, size_t weightSize,
    gert::Om2ModelLoadArg &loadArgs, gert::RtSession *rtSession = nullptr,
    const std::vector<ge::FileConstantMem> &fileConstantMems = std::vector<ge::FileConstantMem>()) {
    loadArgs = {};
    loadArgs.work_ptr = workPtr;
    loadArgs.work_size = workSize;
    loadArgs.weight_ptr = weightPtr;
    loadArgs.weight_size = weightSize;
    loadArgs.rt_session = rtSession;
    loadArgs.file_constant_mems = fileConstantMems;
    return SetOm2ModelLoadArgDevice(loadArgs);
}

aclError Om2ModelLoadFromFileWithMem(const char_t *const modelPath, uint32_t *const modelId,
                                            const gert::Om2ModelLoadArg &loadArgs) {
    auto rtSession = acl::AclResourceManager::GetInstance().CreateRtSession();
    ACL_REQUIRES_NOT_NULL(rtSession);
    ge::ModelData modelData;
    auto ret = gert::LoadOm2DataFromFile(modelPath, modelData);
    std::shared_ptr<void> dataGuarder;
    dataGuarder.reset(modelData.model_data, [](const void *const p) {
        if (p != nullptr) {
            delete[] static_cast<const uint8_t *>(p);
        }
    });
    if (ret != ge::SUCCESS) {
      ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadOm2DataFromFile failed, ge result[%u]", ret);
      return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    std::unique_ptr<gert::Om2ModelExecutor> executor = gert::LoadOm2ExecutorFromData(modelData, loadArgs, ret);
    if (ret != ge::SUCCESS) {
      ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadOm2ExecutorFromData failed, ge result[%u]", ret);
      return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }
    ACL_REQUIRES_NOT_NULL(executor);
    acl::AclResourceManagerV2::GetInstance().AddOm2Executor(*modelId , std::move(executor), rtSession);
    return ACL_SUCCESS;
}

aclError Om2ModelLoadFromMemWithMem(const void *const model, const size_t modelSize,
                                           uint32_t *const modelId, const gert::Om2ModelLoadArg &loadArgs) {
    ge::ModelData modelData = {};
    modelData.model_data = const_cast<void *>(model);
    modelData.model_len = static_cast<uint64_t>(modelSize);
    ge::Status errorStatus = ge::SUCCESS;
    std::unique_ptr<gert::Om2ModelExecutor> executor = gert::LoadOm2ExecutorFromData(modelData, loadArgs, errorStatus);
    if (errorStatus != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Model][FromData]call gert::LoadOm2ExecutorFromData failed, ge result[%u]", errorStatus);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(errorStatus));
    }
    ACL_REQUIRES_NOT_NULL(executor);
    acl::AclResourceManagerV2::GetInstance().AddOm2Executor(*modelId, std::move(executor), nullptr);
    return ACL_SUCCESS;
}

// FillModelDescFromTensorDescs - internal helper for populating aclmdlDesc
aclError FillModelDescFromTensorDescs(aclmdlDesc *modelDesc,
                                      const std::vector<ge::TensorDesc> &inputDesc,
                                      const std::vector<ge::TensorDesc> &outputDesc,
                                      const std::vector<ge::TensorDesc> &inputDescV2,
                                      const std::vector<ge::TensorDesc> &outputDescV2)
{
    // Check size consistency
    if ((inputDescV2.size() < inputDesc.size()) || (outputDescV2.size() < outputDesc.size())) {
        ACL_LOG_CALL_ERROR("[Get][ModelDescInfo]description v2 size less than description v1 size");
        return ACL_ERROR_FAILURE;
    }

    // Fill input descriptions
    for (size_t i = 0U; i < inputDesc.size(); ++i) {
        ge::AscendString inputName;
        aclmdlTensorDesc tensorDesc;
        tensorDesc.size = static_cast<size_t>(inputDesc[i].GetSize());
        const ge::graphStatus retStatus = inputDesc[i].GetName(inputName);
        if (retStatus != ge::GRAPH_SUCCESS) {
            ACL_LOG_CALL_ERROR("[Get][TensorName]the %zu input tensor GetName failed.", i);
            return ACL_GET_ERRCODE_GE(static_cast<int32_t>(retStatus));
        }
        std::string inputStr;
        if (inputName.GetString() != nullptr) {
            inputStr = std::string(inputName.GetString());
        }
        tensorDesc.name = inputStr;
        tensorDesc.format = static_cast<aclFormat>(inputDesc[i].GetFormat());
        tensorDesc.dataType = static_cast<aclDataType>(inputDesc[i].GetDataType());
        const ge::Shape shape = inputDesc[i].GetShape();
        tensorDesc.dims = shape.GetDims();
        const ge::Shape shapeV2 = inputDescV2[i].GetShape();
        tensorDesc.dimsV2 = shapeV2.GetDims();
        (void)inputDesc[i].GetShapeRange(tensorDesc.shapeRanges);
        modelDesc->inputDesc.push_back(tensorDesc);
    }

    // Fill output descriptions
    for (size_t i = 0U; i < outputDesc.size(); ++i) {
        ge::AscendString outputName;
        aclmdlTensorDesc tensorDesc;
        tensorDesc.size = static_cast<size_t>(outputDesc[i].GetSize());
        const ge::graphStatus retStatus = outputDesc[i].GetName(outputName);
        if (retStatus != ge::GRAPH_SUCCESS) {
            ACL_LOG_CALL_ERROR("[Get][TensorName]the %zu output tensor GetName failed.", i);
            return ACL_GET_ERRCODE_GE(static_cast<int32_t>(retStatus));
        }
        std::string outputStr;
        if (outputName.GetString() != nullptr) {
            outputStr = std::string(outputName.GetString());
        }
        tensorDesc.name = outputStr;
        tensorDesc.format = static_cast<aclFormat>(outputDesc[i].GetFormat());
        tensorDesc.dataType = static_cast<aclDataType>(outputDesc[i].GetDataType());
        const ge::Shape shape = outputDesc[i].GetShape();
        tensorDesc.dims = shape.GetDims();
        const ge::Shape shapeV2 = outputDescV2[i].GetShape();
        tensorDesc.dimsV2 = shapeV2.GetDims();
        (void)outputDesc[i].GetShapeRange(tensorDesc.shapeRanges);
        modelDesc->outputDesc.push_back(tensorDesc);
    }

    return ACL_SUCCESS;
}

// PopulateDescFromOm2Data - internal helper for populating aclmdlDesc from OM2 data
aclError PopulateDescFromOm2Data(aclmdlDesc *modelDesc, const ge::ModelData &om2Data)
{
    ACL_LOG_INFO("Populating aclmdlDesc from OM2 data");

    // Create temporary executor from OM2 data
    gert::Om2ModelLoadArg loadArgs;
    ge::graphStatus ret = ge::GRAPH_SUCCESS;
    // Remove const qualifier for LoadOm2ExecutorFromData call
    ge::ModelData &mutableOm2Data = const_cast<ge::ModelData &>(om2Data);
    std::unique_ptr<gert::Om2ModelExecutor> executor = gert::LoadOm2ExecutorFromData(mutableOm2Data, loadArgs, ret);
    if (executor == nullptr) {
        ACL_LOG_CALL_ERROR("[Load][Om2Executor]create temporary OM2 executor failed, ge result[%u]", ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    // Get model desc info (v1)
    std::vector<ge::TensorDesc> inputDesc;
    std::vector<ge::TensorDesc> outputDesc;
    ret = executor->GetModelDescInfo(inputDesc, outputDesc);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Get][ModelDescInfo]get om2 model description failed, ge result[%u]", ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    // Get model desc info (v2)
    std::vector<ge::TensorDesc> inputDescV2;
    std::vector<ge::TensorDesc> outputDescV2;
    ret = executor->GetModelDescInfo(inputDescV2, outputDescV2, true);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Get][ModelDescInfo]get om2 model description v2 failed, ge result[%u]", ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    // Fill aclmdlDesc using common helper
    ACL_REQUIRES_OK(FillModelDescFromTensorDescs(modelDesc, inputDesc, outputDesc, inputDescV2, outputDescV2));

    ACL_LOG_INFO("Successfully populated aclmdlDesc from OM2 data");
    return ACL_SUCCESS;
}

// Om2ModelExecuteCommon - internal function for executing OM2 models
aclError Om2ModelExecuteCommon(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                               bool isAsync, aclrtStream stream)
{
    ACL_LOG_INFO("start to execute Om2ModelExecuteCommon, modelId[%u]", modelId);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(input);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(output);

    auto const executor = acl::AclResourceManager::GetInstance().GetOm2Executor(modelId);
    if (executor == nullptr) {
        ACL_LOG_ERROR("input modelId[%u] is invalid, please make sure model has been loaded", modelId);
        return static_cast<aclError>(ACL_ERROR_GE_EXEC_MODEL_ID_INVALID);
    }

    // Get model description info
    std::vector<ge::TensorDesc> inputDesc;
    std::vector<ge::TensorDesc> outputDesc;
    size_t inputNum = 0;
    size_t outputNum = 0;
    auto ret = Om2GetModelTensorDesc(inputDesc, outputDesc, inputNum, outputNum, executor, input, output, modelId);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("Get model TensorDesc failed.");
        return ret;
    }

    // Prepare input tensors
    std::vector<gert::Tensor> inputTensor(inputNum);
    std::vector<gert::Tensor *> inputVec(inputNum);
    ret = PrepareOm2Tensor(inputTensor, inputVec, inputNum, input, inputDesc, modelId);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("Prepare input tensors failed.");
        return ret;
    }

    // Prepare output tensors
    std::vector<gert::Tensor> outputTensor(outputNum);
    std::vector<gert::Tensor *> outputVec(outputNum);
    ret = PrepareOm2Tensor(outputTensor, outputVec, outputNum, output, outputDesc, modelId);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("Prepare output tensors failed.");
        return ret;
    }

    // Call executor run with tensor pointers
    ge::Status run_ret = ge::GRAPH_SUCCESS;
    if (isAsync) {
        run_ret = executor->RunAsync(stream, inputVec, outputVec);
    } else {
        run_ret = executor->Run(inputVec, outputVec);
    }
    if (run_ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Exec][Model]Execute model failed, ge result[%u], modelId[%u]", run_ret, modelId);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(run_ret));
    }

    // Update output tensor descriptions
    ret = Om2UpdateOutputTensorDesc(output, outputTensor, isAsync);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("Update output tensors descriptions failed.");
        return ret;
    }

    ACL_LOG_INFO("successfully execute Om2ModelExecuteCommon, modelId[%u]", modelId);
    return ACL_SUCCESS;
}
} // namespace

aclmdlDesc *aclmdlCreateDescImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDescImplV2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDescImplV2(aclmdlDesc *modelDesc, uint32_t modelId)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlGetDesc);
    ACL_LOG_INFO("[OM2] start to execute aclmdlGetDesc, modelId[%u]", modelId);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelDesc);
    modelDesc->Clear();

    // Get OM2 executor from resource manager
    auto &rm = acl::AclResourceManagerV2::GetInstance();
    auto executor = rm.GetOm2Executor(modelId);
    ACL_REQUIRES_NOT_NULL(executor);

    // Get model desc info (v1)
    std::vector<ge::TensorDesc> inputDesc;
    std::vector<ge::TensorDesc> outputDesc;
    ge::Status ret = executor->GetModelDescInfo(inputDesc, outputDesc);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Get][ModelDescInfo]get om2 model description failed, ge result[%u], modelId[%u]",
                           ret, modelId);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    // Get model desc info (v2)
    std::vector<ge::TensorDesc> inputDescV2;
    std::vector<ge::TensorDesc> outputDescV2;
    ret = executor->GetModelDescInfo(inputDescV2, outputDescV2, true);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Get][ModelDescInfo]get om2 model description v2 failed, ge result[%u], modelId[%u]",
                           ret, modelId);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    // Fill aclmdlDesc using common helper
    ACL_REQUIRES_OK(FillModelDescFromTensorDescs(modelDesc, inputDesc, outputDesc, inputDescV2, outputDescV2));

    modelDesc->modelId = modelId;
    ACL_LOG_INFO("[OM2] successfully execute aclmdlGetDesc, modelId[%u]", modelId);
    return ACL_SUCCESS;
}

aclError aclmdlGetDescFromFileImplV2(aclmdlDesc *modelDesc, const char *modelPath)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlGetDesc);
    ACL_LOG_INFO("[OM2] start to execute aclmdlGetDescFromFile, path[%s]", modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelDesc);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    modelDesc->Clear();

    // Load OM2 package from file
    ge::ModelData om2Data;
    ge::Status ret = gert::LoadOm2DataFromFile(std::string(modelPath), om2Data);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Load][Om2File]load OM2 from file[%s] failed, ge result[%u]", modelPath, ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    // Create shared_ptr guard to manage memory lifecycle
    std::shared_ptr<void> dataGuarder(om2Data.model_data, [](const void *const p) {
        if (p != nullptr) {
            delete[] static_cast<const uint8_t *>(p);
        }
    });

    // Populate desc from OM2 data
    ACL_REQUIRES_OK(PopulateDescFromOm2Data(modelDesc, om2Data));

    ACL_LOG_INFO("[OM2] successfully execute aclmdlGetDescFromFile, path[%s]", modelPath);
    return ACL_SUCCESS;
}

aclError aclmdlGetDescFromMemImplV2(aclmdlDesc *modelDesc, const void *model, size_t modelSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlGetDesc);
    ACL_LOG_INFO("[OM2] start to execute aclmdlGetDescFromMem, modelSize[%zu]", modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelDesc);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_POSITIVE_WITH_INPUT_REPORT(modelSize);
    modelDesc->Clear();

    // Create OM2 model data
    ge::ModelData om2Data;
    om2Data.model_data = const_cast<void *>(model);
    om2Data.model_len = static_cast<uint64_t>(modelSize);

    // Populate desc from OM2 data
    ACL_REQUIRES_OK(PopulateDescFromOm2Data(modelDesc, om2Data));

    ACL_LOG_INFO("[OM2] successfully execute aclmdlGetDescFromMem, modelSize[%zu]", modelSize);
    return ACL_SUCCESS;
}

size_t aclmdlGetNumInputsImplV2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return 0;
}

size_t aclmdlGetNumOutputsImplV2(aclmdlDesc *modelDesc)
{
    (void)modelDesc;
    return 0;
}

size_t aclmdlGetInputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return 0;
}

size_t aclmdlGetOutputSizeByIndexImplV2(aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return 0;
}

aclmdlExecConfigHandle *aclmdlCreateExecConfigHandleImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyExecConfigHandleImplV2(const aclmdlExecConfigHandle *handle)
{
    (void)handle;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlDataset *aclmdlCreateDatasetImplV2()
{
    return nullptr;
}

aclError aclmdlDestroyDatasetImplV2(const aclmdlDataset *dataset)
{
    (void)dataset;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlAddDatasetBufferImplV2(aclmdlDataset *dataset, aclDataBuffer *dataBuffer)
{
    (void)dataset;
    (void)dataBuffer;
    return ACL_ERROR_API_NOT_SUPPORT;
}

size_t aclmdlGetDatasetNumBuffersImplV2(const aclmdlDataset *dataset)
{
    (void)dataset;
    return 0;
}

aclDataBuffer *aclmdlGetDatasetBufferImplV2(const aclmdlDataset *dataset, size_t index)
{
    (void)dataset;
    (void)index;
    return nullptr;
}

aclTensorDesc *aclmdlGetDatasetTensorDescImplV2(const aclmdlDataset *dataset, size_t index)
{
    (void)dataset;
    (void)index;
    return nullptr;
}

aclError aclmdlSetDatasetTensorDescImplV2(aclmdlDataset *dataset, aclTensorDesc *tensorDesc, size_t index)
{
    (void)dataset;
    (void)tensorDesc;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromFileImplV2(const char *modelPath, uint32_t *bundleId)
{
    (void)modelPath;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadFromMemImplV2(const void *model,  size_t modelSize, uint32_t *bundleId)
{
    (void)model;
    (void)modelSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromFile);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs));

    const aclError ret = Om2ModelLoadFromFileWithMem(modelPath, modelId, loadArgs);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Load OM2 model from file failed, path [%s], errorCode [%u]", modelPath, ret);
    } else {
        ACL_LOG_INFO("[OM2] Successfully execute aclmdlLoadFromFile, modelId[%u], modelPath[%s]", *modelId, modelPath);
    }
    return ret;
}

aclError aclmdlLoadFromFileWithMemImplV2(const char *modelPath, uint32_t *modelId,
                                         void *workPtr, size_t workSize,
                                         void *weightPtr, size_t weightSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromFileWithMem);
    ACL_LOG_INFO("[OM2] start to execute aclmdlLoadFromFileWithMem, workSize[%zu], weightSize[%zu]",
                 workSize, weightSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(workPtr, workSize, weightPtr, weightSize, loadArgs));

    const auto ret = Om2ModelLoadFromFileWithMem(modelPath, modelId, loadArgs);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Load OM2 model from file with mem failed, path [%s], errorCode [%u]", modelPath, ret);
    } else {
        ACL_LOG_INFO("[OM2] Load model from file[%s] with memory success, modelId[%u]", modelPath, *modelId);
    }
    return ret;
}

aclError aclmdlLoadFromMemImplV2(const void *model, size_t modelSize, uint32_t *modelId)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromMem);
    ACL_LOG_INFO("[OM2] start to execute aclmdlLoadFromMem, modelSize[%zu]", modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_POSITIVE_WITH_INPUT_REPORT(modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs));

    return Om2ModelLoadFromMemWithMem(model, modelSize, modelId, loadArgs);
}

aclError aclmdlBundleGetModelNumImplV2(uint32_t bundleId, size_t *modelNum)
{
    (void)bundleId;
    (void)modelNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetModelIdImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclmdlBundleQueryInfo *aclmdlBundleCreateQueryInfoImplV2()
{
    return nullptr;
}

aclError aclmdlBundleDestroyQueryInfoImplV2(aclmdlBundleQueryInfo *queryInfo)
{
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromFileImplV2(const char *fileName, aclmdlBundleQueryInfo *queryInfo)
{
    (void)fileName;
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleQueryInfoFromMemImplV2(const void *model, size_t modelSize, aclmdlBundleQueryInfo *queryInfo)
{
    (void)model;
    (void)modelSize;
    (void)queryInfo;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetQueryModelNumImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *modelNum)
{
    (void)queryInfo;
    (void)modelNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetVarWeightSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t *variableWeightSize)
{
    (void)queryInfo;
    (void)variableWeightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleGetSizeImplV2(const aclmdlBundleQueryInfo *queryInfo, size_t index, size_t *workSize,
                                   size_t *constWeightSize)
{
    (void)queryInfo;
    (void)index;
    (void)workSize;
    (void)constWeightSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromFileImplV2(const char *modelPath, void *varWeightPtr, size_t varWeightSize,
                                        uint32_t *bundleId)
{
    (void)modelPath;
    (void)varWeightPtr;
    (void)varWeightSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleInitFromMemImplV2(const void *model, size_t modelSize, void *varWeightPtr,
                                       size_t varWeightSize, uint32_t *bundleId)
{
    (void)model;
    (void)modelSize;
    (void)varWeightPtr;
    (void)varWeightSize;
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelImplV2(uint32_t bundleId, size_t index, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithMemImplV2(uint32_t bundleId, size_t index, void *workPtr, size_t workSize,
                                            void *weightPtr, size_t weightSize, uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)workPtr;
    (void)workSize;
    (void)weightPtr;
    (void)weightSize;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleLoadModelWithConfigImplV2(uint32_t bundleId, size_t index, aclmdlConfigHandle *handle,
                                               uint32_t *modelId)
{
    (void)bundleId;
    (void)index;
    (void)handle;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadModelImplV2(uint32_t bundleId, uint32_t modelId)
{
    (void)bundleId;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithMemImplV2(const void *model, size_t modelSize,
                                        uint32_t *modelId, void *workPtr, size_t workSize,
                                        void *weightPtr, size_t weightSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlLoadFromMemWithMem);
    ACL_LOG_INFO("[OM2] start...");
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(workPtr, workSize, weightPtr, weightSize, loadArgs));

    const aclError ret = Om2ModelLoadFromMemWithMem(model, modelSize, modelId, loadArgs);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Load OM2 model from memory with mem failed, errorCode [%u]", ret);
    } else {
        ACL_LOG_INFO("[OM2] Successfully execute aclmdlLoadFromMemWithMem, modelId[%u]", *modelId);
    }
    return ret;
}

aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId, const uint32_t *inputQ,
                                       size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    (void)modelPath;
    (void)modelId;
    (void)inputQ;
    (void)inputQNum;
    (void)outputQ;
    (void)outputQNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithQImplV2(const void *model, size_t modelSize, uint32_t *modelId,
    const uint32_t *inputQ, size_t inputQNum, const uint32_t *outputQ, size_t outputQNum)
{
    (void)model;
    (void)modelSize;
    (void)modelId;
    (void)inputQ;
    (void)inputQNum;
    (void)outputQ;
    (void)outputQNum;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlExecute);
    ACL_LOG_INFO("[OM2] start...");

    const aclError ret = Om2ModelExecuteCommon(modelId, input, output, false, nullptr);
    if (ret == ACL_SUCCESS) {
        ACL_LOG_INFO("[OM2] aclmdlExecute success...");
    }
    return ret;
}

aclError aclmdlExecuteV2ImplV2(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output, aclrtStream stream,
                               const aclmdlExecConfigHandle *handle)
{
    ACL_LOG_INFO("[OM2] start...");

    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(handle);
    if (handle->streamSyncTimeout >= DEFAULT_SYNC_TIMEOUT) {
        ACL_LOG_INFO("stream synchronize timeout = %dms", handle->streamSyncTimeout);
        gert::GetOm2ThreadLocalContext().SetStreamSyncTimeout(handle->streamSyncTimeout);
    }
    if (handle->eventSyncTimeout >= DEFAULT_SYNC_TIMEOUT) {
        ACL_LOG_INFO("event synchronize timeout = %dms", handle->eventSyncTimeout);
        gert::GetOm2ThreadLocalContext().SetEventSyncTimeout(handle->eventSyncTimeout);
    }

    return Om2ModelExecuteCommon(modelId, input, output, false, stream);
}

aclError aclmdlExecuteAsyncImplV2(uint32_t modelId, const aclmdlDataset *input,
                                  aclmdlDataset *output, aclrtStream stream)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlExecuteAsync);
    ACL_LOG_INFO("[OM2] start...");

    return Om2ModelExecuteCommon(modelId, input, output, true, stream);
}

aclError aclmdlUnloadImplV2(uint32_t modelId)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlUnload);
    ACL_LOG_INFO("[OM2] start...");

    auto &resourceManagerV2 = acl::AclResourceManagerV2::GetInstance();
    if (resourceManagerV2.IsBundleInnerId(modelId)) {
        ACL_LOG_ERROR("[OM2] bundle inner modelId %u, please use aclmdlBundleUnload api instead", modelId);
        return ACL_ERROR_INVALID_PARAM;
    }

    return resourceManagerV2.DeleteOm2Executor(modelId);
}

aclError aclmdlBundleUnloadImplV2(uint32_t bundleId)
{
    (void)bundleId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlQuerySizeImplV2(const char *fileName, size_t *workSize, size_t *weightSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlQuerySize);
    ACL_LOG_INFO("[OM2] start to execute aclmdlQuerySize");
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(fileName);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(workSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(weightSize);

    const std::string path(fileName);
    size_t work;
    size_t weight;
    const ge::Status ret = gert::GetOm2MemAndWeightSize(path, work, weight);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Get][MemAndWeightSize]query size failed, ge result[%u]", ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    *workSize = work;
    *weightSize = weight;
    ACL_LOG_INFO("[OM2] success to get size from file[%s], work size[%zu] bytes, weight size[%zu] bytes",
                 fileName, *workSize, *weightSize);

    return ACL_SUCCESS;
}

aclError aclmdlQuerySizeFromMemImplV2(const void *model, size_t modelSize, size_t *workSize, size_t *weightSize)
{
    ACL_PROFILING_REG(acl::AclProfType::AclmdlQuerySizeFromMem);
    ACL_LOG_INFO("[OM2] start to execute aclmdlQuerySizeFromMem, modelSize[%zu]", modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(workSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(weightSize);

    size_t work;
    size_t weight;
    const ge::Status ret = gert::GetOm2MemAndWeightSize(model, modelSize, work, weight);
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[Get][MemAndWeightSize]query size from mem failed, ge result[%u]", ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    *workSize = work;
    *weightSize = weight;
    ACL_LOG_INFO("[OM2] success to get size from mem, work size[%zu] bytes, weight size[%zu] bytes",
                 *workSize, *weightSize);

    return ACL_SUCCESS;
}

aclError aclmdlSetDynamicBatchSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, uint64_t batchSize)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)batchSize;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetDynamicHWSizeImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index,
    uint64_t height, uint64_t width)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)height;
    (void)width;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputDynamicDimsImplV2(uint32_t modelId, aclmdlDataset *dataset, size_t index, const aclmdlIODims *dims)
{
    (void)modelId;
    (void)dataset;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsV2ImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDimsRangeImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODimsRange *dimsRange)
{
    (void)modelDesc;
    (void)index;
    (void)dimsRange;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetCurOutputDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims)
{
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelDesc);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(dims);

    // OM2 currently only supports static models, directly return static dims
    ACL_LOG_DEBUG("[OM2] OM2 model detected, using static dims, modelId[%u]", modelDesc->modelId);
    aclError aclRet = GetDimsFromModelDesc(modelDesc, TensorType::OUTPUT_TENSOR_TYPE, DimsType::DIMS_TYPE_V1, index, dims);
    ACL_REQUIRES_OK_WITH_INNER_MESSAGE(aclRet,
        "[Get][Dims]get output dims failed for OM2 model, result[%d], index[%zu], modelId[%u]",
        aclRet, index, modelDesc->modelId);
    return ACL_SUCCESS;
}

const char *aclmdlGetOpAttrImplV2(aclmdlDesc *modelDesc, const char *opName, const char *attr)
{
    (void)modelDesc;
    (void)opName;
    (void)attr;
    return nullptr;
}

const char *aclmdlGetInputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return nullptr;
}

const char *aclmdlGetOutputNameByIndexImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return nullptr;
}

aclFormat aclmdlGetInputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_FORMAT_UNDEFINED;
}

aclFormat aclmdlGetOutputFormatImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_FORMAT_UNDEFINED;
}

aclDataType aclmdlGetInputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_DT_UNDEFINED;
}

aclDataType aclmdlGetOutputDataTypeImplV2(const aclmdlDesc *modelDesc, size_t index)
{
    (void)modelDesc;
    (void)index;
    return ACL_DT_UNDEFINED;
}

aclError aclmdlGetInputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    (void)modelDesc;
    (void)name;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetOutputIndexByNameImplV2(const aclmdlDesc *modelDesc, const char *name, size_t *index)
{
    (void)modelDesc;
    (void)name;
    (void)index;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicBatchImplV2(const aclmdlDesc *modelDesc, aclmdlBatch *batch)
{
    (void)modelDesc;
    (void)batch;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetDynamicHWImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlHW *hw)
{
    (void)modelDesc;
    (void)index;
    (void)hw;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicGearCountImplV2(const aclmdlDesc *modelDesc, size_t index, size_t *gearCount)
{
    (void)modelDesc;
    (void)index;
    (void)gearCount;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetInputDynamicDimsImplV2(const aclmdlDesc *modelDesc, size_t index, aclmdlIODims *dims, size_t gearCount)
{
    (void)modelDesc;
    (void)index;
    (void)dims;
    (void)gearCount;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlCreateAndGetOpDescImplV2(uint32_t deviceId, uint32_t streamId, uint32_t taskId, char *opName,
    size_t opNameLen, aclTensorDesc **inputDesc, size_t *numInputs, aclTensorDesc **outputDesc, size_t *numOutputs)
{
    (void)deviceId;
    (void)streamId;
    (void)taskId;
    (void)opName;
    (void)opNameLen;
    (void)inputDesc;
    (void)numInputs;
    (void)outputDesc;
    (void)numOutputs;
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadWithConfigImplV2(const aclmdlConfigHandle *handle, uint32_t *modelId)
{
    (void)handle;
    (void)modelId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

const char *aclmdlGetTensorRealNameImplV2(const aclmdlDesc *modelDesc, const char *name)
{
    (void)modelDesc;
    (void)name;
    return nullptr;
}

aclError aclRecoverAllHcclTasksImplV2(int32_t deviceId)
{
    (void)deviceId;
    return ACL_ERROR_API_NOT_SUPPORT;
}

