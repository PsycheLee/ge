 /*
 * Copyright (c) 2025 Huawei Technologies Co. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef __COMMON_UTILS_H__
#define __COMMON_UTILS_H__

#include <string>
#include "graph/symbolizer/symbolic.h"
#include "external/ge_common/ge_api_types.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "graph/ascendc_ir/ascir_registry.h"
#include "ascir.h"
#include "schedule_result.h"
#include "symbolizer/symbolic_utils.h"

namespace ascgen_utils {
  const string INVALID_TILING = "invalid_tiling";
  constexpr int32_t NOT_SUPPORT_BRC_INLINE = -1;
  const std::string kKernelTaskTypeAIVOnly = "KERNEL_TYPE_AIV_ONLY";
  const std::string kKernelTaskTypeMixAIVOneZero = "KERNEL_TYPE_MIX_AIV_1_0";

  std::string CamelToLowerSneak(const std::string& str);
  std::string SubStringReplace(std::string& ori, const std::string& from, const std::string& to);
  std::string GenValidName(const std::string& t_name);
  bool GetRealPath(const std::string& file_path, std::string& real_file_path);
  bool IsEmptyTensorSence(const ascir::FusedScheduledResult& fused_schedule_result);

  template <typename T>
  static std::string VectorToStr(const std::vector<T> &vec) {
    std::string result = "[";
    for (size_t i = 0; i < vec.size(); ++i) {
      if constexpr (std::is_same<T, ge::Expression>::value) {
        result += (vec[i].Str().get());
      } else {
        result += std::to_string(vec[i]);
      }
      if (i < vec.size() - 1) {
        result += ", ";
      }
    }
    result += "]";
    return result;
  }
  ge::Expression GetTensorSize(const ge::AscTensor &tensor);
  ge::Expression CalculateOneWorkspaceSize(const ge::AscNodePtr &workspace_nodes);
  ge::Expression CalculateWorkspaceSize(const std::vector<ge::AscNodePtr> &workspace_node);
  ge::Expression CalcExtraTmpBufForAscGraph(const ascir::ImplGraph &graph);

  ge::Status GetApiTilingTypeName(const ascir::NodeView& node, std::string& type_name);
  ge::Status GetApiTilingFieldName(const ascir::NodeView& node, std::string& field_name);
  void GetApiExtractDupSet(const ascir::ImplGraph &graph,
                         std::set<std::pair<std::string, std::string>> &pre_api_extract_dup,
                         uint32_t& total_blk_num);
  bool IsScalarNextNodeSupportBlkTensor(const ge::AscNodePtr &node);
  bool IsUbScalarLoad(const ge::AscNodePtr &node);
  bool IsStaticSchedResult(const ascir::FusedScheduledResult& fused_schedule_result);
  ge::Status ScalarValuePreProcess(const std::string& ori_value,
                                 const std::string& dtype,
                                 std::string& after_pre_pro_value);
  void MergeBrcAxisRepeats(const std::vector<ge::Expression> &input0_repeats,  // 输入0的vector_repeats, 带广播
                           const std::vector<ge::Expression> &input1_repeats,  // 输入1的vector_repeats, 不带广播
                           const std::vector<ge::Expression> &input1_strides,  // 输入1的vector_strides
                           std::vector<ge::Expression> &i0_meger_repeates,     // 输入0，合并后的vector_repeats
                           std::vector<ge::Expression> &i1_meger_repeates);    // 输入1，合并后的vector_repeats
  bool IsGeneralizeBrcInlineScene(const ge::AscNodePtr &node);
  bool IsGeneralizeBrcInlineScene(const ge::AscNodePtr &node, std::vector<uint8_t> &input_idx_2_brc_inline);
  bool IsGeneralizeBrcInlineScene(const ge::AscNodePtr &node, const ge::AscTensor &input0,
                                  const ge::AscTensor &input1, std::vector<uint8_t> &input_idx_2_brc_inline);
  bool IsSupportBlkTensorInput(const ge::AscNodePtr &next_node);
  int32_t GetBrcInlineIndex(const ge::AscNodePtr &node);
  bool IsLinkToBrdcst(const ascir::NodeView &node);

  std::string FormatExpression(const std::string &expression);
  template<typename T>
  T Gcd(T a, T b) {
    while (b != 0) {
      T tmp = b;
      b = a % b;
      a = tmp;
    }
    return a;
  }

  std::unique_ptr<ge::ascir::AscIrAtt> GetAscIrAttImpl(const string &ascir_type);
  std::unique_ptr<ge::ascir::AscIrCodegen> GetAscIrCodegenImpl(const string &ascir_type);

  bool IsScalarInput(const std::vector<ge::Expression> &repeats);
  bool IsNodeSupportsVectorFunction(const ge::AscNodePtr &node);
  bool IsNodeSupportsScalarInput(const ge::AscNodePtr &node, const std::vector<bool> &is_scalar_list);
  bool IsNodeSupportsAllScalar(const ge::AscNodePtr &node);
  bool IsNodeSupportsScalarIfExchangeInputs(const ge::AscNodePtr &node, const std::vector<bool> &is_scalar_list);
  bool IsNodeSupportsInplace(const ge::AscNodePtr &node);

  inline bool ExpressEq(const ge::Expression &e1, const ge::Expression &e2) {
    return ge::SymbolicUtils::StaticCheckEq(e1, e2) == ge::kTrue;
  }

  ge::ExecuteCondition GetNodeExecCondition(const ge::NodePtr &node);
  bool IsNodeCacheable(const ge::NodePtr &node);
  bool IsSingleGroup(const ascir::FusedScheduledResult &fused_schedule_result);
  bool CanUseTilingKey(const ascir::FusedScheduledResult &fused_schedule_result);
}  // ascgen_utils

#endif
