/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_JSON_PARSER_TBE_SGT_JSON_PARSE_H_
#define AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_JSON_PARSER_TBE_SGT_JSON_PARSE_H_

#include <climits>
#include <string>
#include <vector>
#include "common/fe_inner_attr_define.h"
#include "common/fe_inner_error_codes.h"
#include "framework/omg/omg_inner_types.h"
#include "graph/op_desc.h"
#include "graph/utils/attr_utils.h"
#include "graph_optimizer/json_parser/tbe_json_parse_impl.h"
#include "common/ffts_plus_type.h"

namespace fe {
class TbeSgtJsonFileParse {
 public:
  explicit TbeSgtJsonFileParse(ge::Node& node);

  ~TbeSgtJsonFileParse() {};

  Status PackageTvmJsonInfo(const std::vector<CompileResultInfo> &compile_results);
 private:
  ge::Node& node_;
  ge::OpDescPtr op_desc_;
  /* Here we need to merge all non-tail threads' workspace bytes. */
  ffts::ThreadSliceMapPtr slice_info_ptr_;
  std::vector<TbeJsonFileParseImplPtr> json_parse_impl_vec_;
  std::string core_type_;
  std::string attr_prefix_;
  using parse_func = Status(TbeSgtJsonFileParse::*)();
  std::vector<std::pair<std::string, parse_func>> parse_func_map_ = {
      {kKeyOldCoreType, &TbeSgtJsonFileParse::ParseTvmOldCoreType},
      {kKeyCoreType, &TbeSgtJsonFileParse::ParseTvmCoreType},
      {kKeyMagic, &TbeSgtJsonFileParse::ParseTvmMagic},
      {kKeyBlockDim, &TbeSgtJsonFileParse::ParseTvmBlockDim},
      {kKeyScheduleMode, &TbeSgtJsonFileParse::ParseScheduleMode},
      {kKeyTaskRation, &TbeSgtJsonFileParse::ParseTvmTaskRatio},
      {kKeyModeInArgsFirstField, &TbeSgtJsonFileParse::ParseTvmModeInArgsFirstField},
      {kKeyIntercoreSync, &TbeSgtJsonFileParse::ParseTvmInterCoreSync},
      {kKeyBatchBindOnly, &TbeSgtJsonFileParse::ParseBatchBindOnly},
      {kKeyWorkSpace, &TbeSgtJsonFileParse::ParseTvmWorkSpace},
      {kKeyParameters, &TbeSgtJsonFileParse::ParseTvmParameters},
      {kKeyWspMode, &TbeSgtJsonFileParse::ParseTvmWspMode},
      {kMetaData, &TbeSgtJsonFileParse::ParseTvmMetaData},
      {kKeyKernelName, &TbeSgtJsonFileParse::ParseTvmKernelName},
      {kKeyCompressParameters, &TbeSgtJsonFileParse::ParseConvCompressParameters},
      {kKeyWeightRepeat, &TbeSgtJsonFileParse::ParseWeightRepeat},
      {kKeyOpParaSize, &TbeSgtJsonFileParse::ParseOpParaSize},
      {kBinFile, &TbeSgtJsonFileParse::PackageTvmBinFile},
      {kKeyGlobalWorkspace, &TbeSgtJsonFileParse::ParseGlobleWorkspaceStatus},
      {kKeyKBHit, &TbeSgtJsonFileParse::ParseOpKBHitrate}
  };

  TbeSgtJsonFileParse& operator=(const TbeSgtJsonFileParse& op) {
    if (&op == this) {
      return *this;
    }
    return *this;
  }

  Status PackageTvmBinFile();

  Status ParseTvmMagic();

  Status ParseTvmBlockDim();

  Status ParseBatchBindOnly();

  Status ParseTvmWorkSpace();

  Status ParseTvmParameters();

  Status ParseTvmWspMode();

  Status ParseTvmMetaData();

  Status ParseTvmKernelName();

  Status ParseConvCompressParameters();

  Status ParseOpParaSize();

  Status ParseWeightRepeat();

  Status ParseTvmCoreType();

  Status ParseTvmOldCoreType();

  Status ParseTvmTaskRatio();

  Status ParseTvmStrTaskRatio();

  Status ParseOpKBHitrate();

  Status ParseTvmModeInArgsFirstField();

  Status ParseTvmInterCoreSync();

  Status ParseGlobleWorkspaceStatus();

  Status ParseScheduleMode();

  void GetWorkspaceAtomicFlagAndOutputIndexFlag(const std::vector<int64_t> &parameters_index,
                                                const size_t &workspace_num, const size_t &input_num,
                                                const size_t &output_num, std::vector<int64_t> &output_index,
                                                int64_t &workspace_atomic_flag, bool &output_index_flag) const;

  Status SetAtomicInfo(std::vector<int64_t> &parameters_index,
                       std::vector<int64_t> &ub_atomic_params,
                       int64_t &workspace_atomic_flag,
                       std::vector<int64_t> &output_index);

  void SetAtomicInitInfo(std::vector<std::vector<int64_t>> &ub_atomic_params_vec,
                         std::vector<std::vector<int64_t>> &atomic_ouput_index_vec,
                         std::vector<int64_t> &atomic_workspace_flag_vec,
                         std::vector<AtomicInitInfo> &atomic_init_info_vec);

  bool IsEnhancedMixAiCore();
  bool IsDynamicTaskRatio() const;

  const std::string& GetAttrPrefix() const;
};
}  // namespace fe
#endif  // AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_JSON_PARSER_TBE_SGT_JSON_PARSE_H_
