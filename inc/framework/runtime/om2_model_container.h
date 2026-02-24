/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_CONTAINER_H_
#define AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_CONTAINER_H_
#include <mutex>
#include "common/ge_visibility.h"
#include "common/ge_common/ge_types.h"
#include "graph/ge_tensor.h"
#include "graph/tensor.h"
#include "runtime/rts/rts_stream.h"
#include <memory>

namespace ge {
class JsonFile;
}

namespace gert {
using Om2ModelHandle = void *;
using CreateFunc = ge::graphStatus (*)(Om2ModelHandle *, const char **, const void **, size_t *, int, void *, uint64_t *, uint64_t *);
using DestroyFunc = ge::graphStatus (*)(Om2ModelHandle *);
using RunFunc = ge::graphStatus (*)(Om2ModelHandle *, int, gert::Tensor **, int, gert::Tensor **);
using RunAsyncFunc = ge::graphStatus (*)(Om2ModelHandle *, rtStream_t, int, gert::Tensor **, int, gert::Tensor **);

struct RunModelInfo {
  std::string so_file;
  std::unique_ptr<ge::JsonFile> model_meta_json;
  void *so_handle;
  std::string model_name;
  Om2ModelHandle model_handle;
  CreateFunc create_func;
  DestroyFunc destroy_func;
  RunFunc run_func;
  RunAsyncFunc run_async_func;

  ~RunModelInfo();
  RunModelInfo() = default;
  RunModelInfo(const RunModelInfo&) = delete;
  RunModelInfo& operator=(const RunModelInfo&) = delete;
  RunModelInfo(RunModelInfo&&) noexcept = default;
  RunModelInfo& operator=(RunModelInfo&&) noexcept = default;
};

struct KernelBinInfo {
  std::string file;
  ge::UniqueByteBuffer data;
  size_t data_size;
};

class VISIBILITY_EXPORT Om2ModelContainer {
 public:
  ~Om2ModelContainer();
  ge::Status ParseModel(ge::ModelData &model_data);
  ge::Status LoadSharedObject();
  ge::Status ResolveSymbols();
  ge::graphStatus CreateModel();
  ge::graphStatus Run(std::vector<gert::Tensor *> &inputs, std::vector<gert::Tensor *> &outputs);
  ge::graphStatus RunAsync(void *stream, std::vector<gert::Tensor *> &inputs,
                           std::vector<gert::Tensor *> &outputs);
  ge::Status GetModelDescInfo(std::vector<ge::TensorDesc> &input_desc, std::vector<ge::TensorDesc> &output_desc,
                                   bool new_model_desc = false) const;
  ge::Status GetModelAttrs(std::vector<std::string> &dynamic_output_shape) const;
  ge::Status GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info, int32_t &dynamic_type) const;
  ge::Status GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order) const;
  uint64_t GetSessionId(uint64_t &session_id);
 private:
  std::string ws_dir_;
  std::string kernel_bin_dir_;
  std::vector<RunModelInfo> model_info_list_;
  ge::UniqueByteBuffer weight_buf_;
  std::vector<KernelBinInfo> kernel_bin_info_;
  std::mutex mutex_;
};
} // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_CONTAINER_H_