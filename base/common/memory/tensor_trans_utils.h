/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_TENSOR_TRANS_UTILS_H
#define CANN_GRAPH_ENGINE_TENSOR_TRANS_UTILS_H
#include "ge_common/ge_api_types.h"
#include "ge/ge_allocator.h"
#include "exe_graph/runtime/tensor.h"
#include "graph/tensor.h"
#include "graph/ge_tensor.h"
namespace ge {
class TensorTransUtils {
 public:
  static Status TransHostTensorToDeviceGertTensor(ge::Allocator *const allocator, const Tensor &tensor,
                                                  gert::Tensor &rt_tensor, MemBlock *&mem_block_to_keep);
  static Status HostTensorToDeviceGertTensor(ge::Allocator *const allocator, void *host_addr, uint64_t length,
                                             gert::Tensor &tensor, MemBlock *&mem_block_to_keep);

  static gert::Tensor TransGeTensorToRtTensor(const GeTensor &input){
    (void)input;
    return gert::Tensor();
  }
  static GeTensor TransRtTensorToGeTensor(const gert::Tensor &input);
  static Status TransRtTensorToGeTensor(const gert::Tensor &src, GeTensor &dst);

  static Status TransGeTensorsToRtTensors(const std::vector<GeTensor> &srcs, std::vector<gert::Tensor> &dsts){
    (void)srcs;
    (void)dsts;
    return {};
  }
  static Status TransRtTensorToGeTensor(const std::vector<gert::Tensor> &srcs, std::vector<GeTensor> &dsts){
    (void)srcs;
    (void)dsts;
    return {};
  }
  // todo change name to DeviceRtTensorToHostTensor
  // before call this, make sure device tensor is ready, which means stream has been syncronized
  static Status TransRtTensorToTensor(const std::vector<gert::Tensor> &srcs, std::vector<Tensor> &dsts,
                                      bool with_value);
};
} // ge
#endif  // CANN_GRAPH_ENGINE_TENSOR_TRANS_UTILS_H
