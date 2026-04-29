/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACL_MODEL_SRC_MODEL_MODEL_COMMON_H_
#define ACL_MODEL_SRC_MODEL_MODEL_COMMON_H_

#include <cstddef>
#include <cstdint>
#include <vector>
#include "acl/acl_base.h"
#include "graph/tensor.h"

// Forward declarations
struct aclmdlDesc;
struct aclmdlDataset;
struct aclmdlIODims;

// Common enums for tensor/dims operations
enum class TensorType : std::uint8_t {
    INPUT_TENSOR_TYPE = 0,
    OUTPUT_TENSOR_TYPE
};

enum class DimsType : std::uint8_t {
    DIMS_TYPE_V1 = 0,
    DIMS_TYPE_V2
};

namespace gert {
struct Om2ModelLoadArg;
class Om2ModelExecutor;
class RtSession;
}

namespace ge {
struct FileConstantMem;
class ModelData;
}

/**
 * @brief Check if a model file is OM2 format by reading file path
 * @param modelPath Model file path
 * @param isOm2 Output parameter, true if OM2 format
 * @return ACL_SUCCESS on success, error code otherwise
 */
ACL_FUNC_VISIBILITY aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2);

/**
 * @brief Check if model data is OM2 format by reading memory
 * @param modelData Model data pointer
 * @param modelSize Model data size
 * @param isOm2 Output parameter, true if OM2 format
 * @return ACL_SUCCESS on success, error code otherwise
 */
ACL_FUNC_VISIBILITY aclError IsOm2ModelByData(const void *modelData, size_t modelSize, bool *isOm2);

/**
 * @brief Check if a loaded model is OM2 format by model ID
 * @param modelId Model ID
 * @return true if OM2 format, false otherwise
 */
ACL_FUNC_VISIBILITY bool IsOm2ModelById(uint32_t modelId);

/**
 * @brief Check if a loaded bundle is OM2 format by bundle ID
 * @param bundleId Bundle ID
 * @return true if OM2 format, false otherwise
 */
ACL_FUNC_VISIBILITY bool IsOm2BundleById(uint32_t bundleId);

/**
 * @brief Fill aclmdlDesc from TensorDescs (v1 and v2 versions)
 * @param modelDesc Model description to fill
 * @param inputDesc Input tensor descriptions (v1)
 * @param outputDesc Output tensor descriptions (v1)
 * @param inputDescV2 Input tensor descriptions (v2)
 * @param outputDescV2 Output tensor descriptions (v2)
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError FillModelDescFromTensorDescs(aclmdlDesc *modelDesc,
                                      const std::vector<ge::TensorDesc> &inputDesc,
                                      const std::vector<ge::TensorDesc> &outputDesc,
                                      const std::vector<ge::TensorDesc> &inputDescV2,
                                      const std::vector<ge::TensorDesc> &outputDescV2);

/**
 * @brief OM2 model execute function
 * @param modelId Model ID
 * @param input Input dataset
 * @param output Output dataset
 * @param isAsync Async flag
 * @param stream ACL stream
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError Om2ModelExecuteCommon(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                               bool isAsync, aclrtStream stream);

/**
 * @brief Populate aclmdlDesc from OM2 model data
 * @param modelDesc Model description to populate
 * @param om2Data OM2 model data
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError PopulateDescFromOm2Data(aclmdlDesc *modelDesc, const ge::ModelData &om2Data);

/**
 * @brief Get dims from model description
 * @param modelDesc Model description
 * @param tensorType Tensor type (input/output)
 * @param dimsType Dims type (v1/v2)
 * @param idx Index
 * @param dims Output dims
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError GetDimsFromModelDesc(const aclmdlDesc *modelDesc, TensorType tensorType,
                              DimsType dimsType, size_t idx, aclmdlIODims *dims);

// Forward declaration for config handle
struct aclmdlConfigHandle;

/**
 * @brief Check if user load config options are valid for OM2
 * @param handle Config handle
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError CheckOm2UserLoadConfigOptValid(const aclmdlConfigHandle* handle);

namespace acl {
/**
 * @brief OM2 model execute wrapper
 * @param modelId Model ID
 * @param input Input dataset
 * @param output Output dataset
 * @param isAsync Async flag
 * @param stream ACL stream
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError Om2ModelExecute(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                         bool isAsync, aclrtStream stream);

/**
 * @brief Construct OM2 model load argument
 * @param workPtr Work memory pointer
 * @param workSize Work memory size
 * @param weightPtr Weight memory pointer
 * @param weightSize Weight memory size
 * @param loadArgs Output load argument
 * @param rtSession Runtime session (optional, default nullptr)
 * @param fileConstantMems File constant memories (optional, default empty)
 * @return ACL_SUCCESS on success, error code otherwise
 */
aclError ConstructOm2ModelLoadArg(void *workPtr, size_t workSize, void *weightPtr, size_t weightSize,
                                  gert::Om2ModelLoadArg &loadArgs, gert::RtSession *rtSession = nullptr,
                                  const std::vector<ge::FileConstantMem> &fileConstantMems = {});

/**
 * @brief OM2 model load from file with memory
 * @param modelPath Model file path
 * @param modelId Model ID output
 * @param loadArgs Load argument
 * @param rtSessionExternal External runtime session (optional)
 * @return ACL_SUCCESS on success, error code otherwise
 */
ACL_FUNC_VISIBILITY aclError Om2ModelLoadFromFileWithMem(const char *modelPath, uint32_t *modelId,
                                     const gert::Om2ModelLoadArg &loadArgs);

/**
 * @brief OM2 model load from memory with memory
 * @param model Model data
 * @param modelSize Model data size
 * @param modelId Model ID output
 * @param loadArgs Load argument
 * @param rtSessionExternal External runtime session (optional)
 * @return ACL_SUCCESS on success, error code otherwise
 */
ACL_FUNC_VISIBILITY aclError Om2ModelLoadFromMemWithMem(const void *model, size_t modelSize, uint32_t *modelId,
                                    const gert::Om2ModelLoadArg &loadArgs);

/**
 * @brief OM2 model execute
 * @param modelId Model ID
 * @param input Input dataset
 * @param output Output dataset
 * @param isAsync Async flag
 * @param stream ACL stream
 * @return ACL_SUCCESS on success, error code otherwise
 */
ACL_FUNC_VISIBILITY aclError Om2ModelExecute(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output,
                             bool isAsync, aclrtStream stream);

} // namespace acl

// PopulateDescFromOm2Data is defined in model.cpp (static function)
// Forward declaration removed - not needed in header

#endif // ACL_MODEL_SRC_MODEL_MODEL_COMMON_H_
