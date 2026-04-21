/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __CODEGEN_API_PARAM_H__
#define __CODEGEN_API_PARAM_H__

#include <variant>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>

namespace codegen {

struct MergeAxesInfo {
  std::vector<std::string> repeats_;
  std::vector<std::string> gm_strides_;
  std::vector<std::string> ub_strides_;
};
struct DataCopyBaseParams {
  std::string block_count_ = "1";
  std::string block_len_ = "1";
  std::string src_stride_ = "0";
  std::string dst_stride_ = "0";
};
struct DataCopyLoopModeParams {
  // loop1Size, loop2Size, loop1是内层循环, loop2是外层循环
  std::vector<std::string> loop_size_;
  // loop1SrcStride, loop2SrcStride 单位: 数字个数，在拼接参数时，会转换成字节数
  std::vector<std::string> loop_src_stride_;
  // loop1DrcStride, loop2DstStride单位: 数字个数，在拼接参数时，会转换成字节数
  std::vector<std::string> loop_dst_stride_;
};
struct DmaSpecificParams {
  MergeAxesInfo merge_axes_info_;
  DataCopyBaseParams data_copy_params_;
  DataCopyLoopModeParams loop_mode_params_;
};
struct ReduceSpecificParams {
  std::string reduce_type_;
};
struct BroadcastSpecificParams {
  std::string broadcast_type_;
};

struct CodegenApiParam {
  std::string api_name_;
  std::vector<std::string> template_params_;

  struct TensorParam {
    TensorParam() = default;
    TensorParam(const std::string& name, bool is_tensor, const std::string& offset)
                : name_(name), is_tensor_(is_tensor), offset_(offset) {}
    std::string name_;
    bool is_tensor_ = true;
    std::string offset_;
  };

  std::vector<std::string> outer_loop_axes_;

  std::vector<TensorParam> input_params_;
  std::vector<TensorParam> output_params_;

  std::string tmp_buf_name_;
  std::string cal_count_;

  using AnySpecificParams = std::variant<
    std::monostate,
    DmaSpecificParams,
    ReduceSpecificParams,
    BroadcastSpecificParams
  >;
  AnySpecificParams specific_params_;
};

class CodegenApiParamRegistry {
 public:
  static CodegenApiParamRegistry &GetInstance();
  void Register(const std::string &graph_name, const std::string &node_name, CodegenApiParam& api_param);
  void UnRegister(const std::string &graph_name);
  const CodegenApiParam* GetApiParam(const std::string &graph_name, const std::string &node_name);
 private:
  std::map<std::pair<std::string, std::string>, std::unique_ptr<CodegenApiParam>> api_param_map_;
  mutable std::shared_mutex mutex_;
};
} // namespace codegen
#endif