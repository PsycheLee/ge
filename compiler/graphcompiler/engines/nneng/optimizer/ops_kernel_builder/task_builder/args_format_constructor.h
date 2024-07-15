/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_OPS_KERNEL_BUILDER_TASK_BUILDER_ARGS_FROMAT_CONSTRUCTOR_H_
#define GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_OPS_KERNEL_BUILDER_TASK_BUILDER_ARGS_FROMAT_CONSTRUCTOR_H_
#include <vector>
#include "common/fe_log.h"
#include "proto/task.pb.h"
#include "inc/ffts_type.h"
#include "graph/utils/node_utils.h"
#include "graph/compute_graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/args_format_desc.h"

namespace fe {
class ArgsFormatConstructor {
 public:
  ArgsFormatConstructor(const ge::OpDescPtr &op_desc, bool is_ffts_plus) :
      op_desc_(op_desc), is_ffts_plus_(is_ffts_plus) {};
  ~ArgsFormatConstructor() {};
  Status ConstructNodeArgsDesc();
  Status GetArgsSize(size_t &args_size);
  std::string GetArgsFormatString();
 private:
  Status ConstructDynOutArgsDesc(size_t id, size_t &arg_id,
      const std::vector<std::pair<std::string, ge::IrOutputType>> &ir_outputs);
  Status ConstructDynInArgsDesc(size_t id, size_t &arg_id,
      const std::vector<std::pair<std::string, ge::IrInputType>> &ir_inputs);
  Status ConstructOutArgsDesc();
  Status ConstructInArgsDesc();
  void AddDynamicInputDesc(const std::pair<size_t, size_t> &range, size_t &arg_id);
  Status ConstructInArgsDescByIR(const std::vector<std::pair<std::string, ge::IrInputType>> &ir_inputs);
  const ge::OpDescPtr op_desc_{nullptr};
  ge::ArgsFormatDesc format_desc_;
  std::vector<int64_t> dyn_io_v_;
  std::vector<std::vector<int64_t>> dyn_io_vv_;
  size_t dyn_num_{0};
  size_t dyn_group_{0};
  bool pre_is_dyn_{false};
  bool is_dy_folded_{false};
  bool is_gen_place_{false};
  bool is_ffts_plus_{false};
};

}  // namespace fe
#endif  // GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_OPS_KERNEL_BUILDER_TASK_BUILDER_ARGS_FROMAT_CONSTRUCTOR_H_
