/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AUTOFUSE_NODE_CONVERTER_H_
#define AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AUTOFUSE_NODE_CONVERTER_H_

#include "register/node_converter_registry.h"
#include "kernel/common_kernel_impl/tiling.h"
#include "mmpa/mmpa_api.h"

namespace gert {
enum class SymbolTilingInputIndex {
  kTilingFunc,
  kLaunchArg,
  kTilingParse, // 需要放到最后一个位置，方便codegen获取
  kEnd
};

enum class CacheableSymbolTilingInput {
  kUsedSymbolSource,
  kCacheableFwkData,
  kTilingParse, // 需要放到最后一个位置，方便codegen获取
  kEnd
};

enum class DlsymKernelInputIndex {
  kFuncName,
  kSoHandles,
  kEnd
};

enum class GetSymbolTilingCacheKeyInput {
  kGetSymbolTilingCacheKeyFunc,
  kAllSymbolNum,
  kNum
};

enum class PrepareSymbolTilingCacheOutput {
  kUsedSymbolSource,
  kCacheableFwkData,
  kNum
};

enum class GetAutofuseFuncsOutput {
  kAutofuseSo,
  kTilingFunc,
  kInferShape,
  kGetTilingCacheKey,
  kTilingParse,
  kDfxInputSymbolInfo,
  kNum
};

class AutofuseNodeConveter {
 public:
  static bg::ValueHolderPtr GetAutofuseHandle(
      LoweringGlobalData &global_data, const ge::NodePtr &node, GetAutofuseFuncsOutput index);
  static std::vector<bg::ValueHolderPtr> GetSymbolInputsWithSize(
      LoweringGlobalData &global_data, const std::vector<bg::ValueHolderPtr> &input_shapes,
      const std::string &graph_name);
  static bg::ValueHolderPtr GetAllSymbolNumHolder(LoweringGlobalData &global_data, const ge::NodePtr &node);
  // todo 兼容上库代码后续删除
  static bool HasDfxInputSymbolInfo(const ge::NodePtr &node) {
    const auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    std::string autofuse_so_path;
    GE_ASSERT_TRUE(ge::AttrUtils::GetStr(op_desc, "bin_file_path", autofuse_so_path));

    char real_path[MMPA_MAX_PATH] = {};
    GE_ASSERT_TRUE(mmRealPath(autofuse_so_path.c_str(), &real_path[0], MMPA_MAX_PATH) == EN_OK);
    auto autofuse_so_handle = mmDlopen(real_path, static_cast<int32_t>(MMPA_RTLD_NOW));
    GE_ASSERT_NOTNULL(autofuse_so_handle);

    std::string dfx_func_name = "DfxInputSymbolInfo";
    auto dfx_func = mmDlsym(autofuse_so_handle, dfx_func_name.c_str());

    (void)mmDlclose(autofuse_so_handle);
    return (dfx_func != nullptr);
  }
};

LowerResult LoweringAutofuseNode(const ge::NodePtr &node, const LowerInput &lower_input);
}
#endif  // AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AUTOFUSE_NODE_CONVERTER_H_
