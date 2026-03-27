/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "graph/tensor.h"
#include "common/checker.h"
#include "ge_api_c_wrapper_utils.h"
#include "graph/utils/tensor_value_utils.h"
#include "graph/utils/type_utils.h"
#include "acl/acl_rt.h"
#include <memory>
#include <vector>

#ifdef __cplusplus

using namespace ge;
using namespace ge::c_wrapper;
extern "C" {
#endif
struct EsCTensor;

namespace {
size_t GetTensorStorageSize(const Tensor &tensor) {
  const auto data_size = tensor.GetSize();
  if (data_size != 0U) {
    return data_size;
  }

  const auto desc_size = tensor.GetTensorDesc().GetSize();
  if (desc_size > 0) {
    return static_cast<size_t>(desc_size);
  }

  const auto shape_size = tensor.GetTensorDesc().GetShape().GetShapeSize();
  if (shape_size <= 0) {
    return 0U;
  }

  uint32_t type_length = 0U;
  if (!TypeUtils::GetDataTypeLength(tensor.GetDataType(), type_length)) {
    return 0U;
  }
  return static_cast<size_t>(shape_size) * type_length;
}
}  // namespace

graphStatus GeApiWrapper_Tensor_SetFormat(EsCTensor *tensor, const ge::Format &format) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->SetFormat(format);
}

ge::Format GeApiWrapper_Tensor_GetFormat(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->GetFormat();
}

graphStatus GeApiWrapper_Tensor_SetDataType(EsCTensor *tensor, const ge::DataType &dtype) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->SetDataType(dtype);
}

ge::DataType GeApiWrapper_Tensor_GetDataType(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->GetDataType();
}

graphStatus GeApiWrapper_Tensor_SetShape(EsCTensor *tensor, const int64_t *dims, size_t dims_num) {
  GE_ASSERT_NOTNULL(tensor);
  if ((dims_num != 0U) && (dims == nullptr)) {
    return GRAPH_PARAM_INVALID;
  }

  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  auto ret = ts->SetShapeDimNum(dims_num);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }
  ret = ts->SetOriginShapeDimNum(dims_num);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }
  for (size_t i = 0U; i < dims_num; ++i) {
    ret = ts->SetShapeDim(i, dims[i]);
    if (ret != GRAPH_SUCCESS) {
      return ret;
    }
    ret = ts->SetOriginShapeDim(i, dims[i]);
    if (ret != GRAPH_SUCCESS) {
      return ret;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus GeApiWrapper_Tensor_SetDeviceData(EsCTensor *tensor, void *data, size_t size) {
  GE_ASSERT_NOTNULL(tensor);
  if (data == nullptr || size == 0U) {
    return GRAPH_PARAM_INVALID;
  }

  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->SetData(static_cast<uint8_t *>(data), size, [](uint8_t *ptr) {
    if (ptr == nullptr) {
      return;
    }
    (void)aclrtFree(static_cast<void *>(ptr));
  });
}

graphStatus GeApiWrapper_Tensor_InitDeviceStorage(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  const auto size = GetTensorStorageSize(*ts);
  if (size == 0U) {
    return GRAPH_SUCCESS;
  }

  void *device_ptr = nullptr;
  const auto malloc_ret = aclrtMalloc(&device_ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY);
  if (malloc_ret != ACL_SUCCESS) {
    return GRAPH_FAILED;
  }

  const auto *host_ptr = ts->GetData();
  if (host_ptr != nullptr) {
    const auto memcpy_ret = aclrtMemcpy(device_ptr, size, host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (memcpy_ret != ACL_SUCCESS) {
      (void)aclrtFree(device_ptr);
      return GRAPH_FAILED;
    }
  }

  const auto ret = GeApiWrapper_Tensor_SetDeviceData(tensor, device_ptr, size);
  if (ret != GRAPH_SUCCESS) {
    (void)aclrtFree(device_ptr);
    return ret;
  }
  return GRAPH_SUCCESS;
}

graphStatus GeApiWrapper_Tensor_SetPlacement(EsCTensor *tensor, int32_t placement) {
  GE_ASSERT_NOTNULL(tensor);
  if ((placement != static_cast<int32_t>(ge::Placement::kPlacementHost)) &&
      (placement != static_cast<int32_t>(ge::Placement::kPlacementDevice))) {
    return GRAPH_PARAM_INVALID;
  }

  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->SetPlacement(static_cast<ge::Placement>(placement));
}

int32_t GeApiWrapper_Tensor_GetPlacement(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return static_cast<int32_t>(ts->GetPlacement());
}

EsCTensor *GeApiWrapper_Tensor_ToHostTensor(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *src = static_cast<Tensor *>(static_cast<void *>(tensor));
  auto *host_tensor = new (std::nothrow) ge::Tensor(src->GetTensorDesc());
  GE_ASSERT_NOTNULL(host_tensor);
  if (host_tensor->SetPlacement(ge::Placement::kPlacementHost) != GRAPH_SUCCESS) {
    delete host_tensor;
    return nullptr;
  }

  const auto size = src->GetSize();
  if (size == 0U) {
    return static_cast<EsCTensor *>(static_cast<void *>(host_tensor));
  }

  std::vector<uint8_t> host_data(size);

  const auto memcpy_ret = aclrtMemcpy(host_data.data(), size, src->GetData(), size, ACL_MEMCPY_DEVICE_TO_HOST);
  if (memcpy_ret != ACL_SUCCESS) {
    delete host_tensor;
    return nullptr;
  }

  const auto ret = host_tensor->SetData(std::move(host_data));
  if (ret != GRAPH_SUCCESS) {
    delete host_tensor;
    return nullptr;
  }
  return static_cast<EsCTensor *>(static_cast<void *>(host_tensor));
}

EsCTensor *GeApiWrapper_Tensor_CreateTensor() {
  auto tensor = new (std::nothrow) ge::Tensor();
  GE_ASSERT_NOTNULL(tensor);
  return static_cast<EsCTensor *>(static_cast<void *>(tensor));
}

void GeApiWrapper_Tensor_DestroyEsCTensor(EsCTensor *tensor) {
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  delete ts;
}

size_t GeApiWrapper_Tensor_GetSize(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return ts->GetSize();
}

void *GeApiWrapper_Tensor_GetDataPtr(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  return static_cast<void *>(ts->GetData());
}

graphStatus GeApiWrapper_Tensor_GetShape(EsCTensor *tensor, int64_t **dims, size_t *dims_num) {
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  auto dims_vec = ts->GetTensorDesc().GetShape().GetDims();
  *dims = VecDimsToArray(dims_vec, dims_num);
  return GRAPH_SUCCESS;
}

void GeApiWrapper_Tensor_FreeDimsArray(int64_t *dims) {
  delete[] dims;
}

const char *GeApiWrapper_Tensor_GetData(EsCTensor *tensor) {
  GE_ASSERT_NOTNULL(tensor);
  auto *ts = static_cast<Tensor *>(static_cast<void *>(tensor));
  auto data_type = ts->GetDataType();
  auto str_val = TensorValueUtils::ConvertTensorValue(*ts, data_type, ",", false);
  AscendString asc(str_val.c_str());
  return AscendStringToChar(asc);
}
#ifdef __cplusplus
}
#endif
