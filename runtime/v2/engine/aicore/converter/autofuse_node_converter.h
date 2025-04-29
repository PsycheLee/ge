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

namespace gert {
enum class SymbolTilingInputIndex {
  kTilingFunc,
  kLaunchArg,
  // 由于codegen出来的tiling获取不到input_shape的个数，同时还需要使用platform
  // 信息，platform需要放到最后一个位置，方便获取
  kPlatform,
  kEnd
};

enum class CacheableSymbolTilingInput {
  kUsedSymbolSource,
  kCacheableFwkData,
  // 由于codegen出来的tiling获取不到input_shape的个数，同时还需要使用platform
  // 信息，platform需要放到最后一个位置，方便获取
  kPlatform,
  kEnd
};

enum class DlsymKernelInputIndex {
  kFuncName,
  kSoHandles,
  kEnd
};

enum class PrepareSymbolTilingCacheInput {
  kGetSymbolTilingCacheKeyFunc = static_cast<int32_t>(kernel::TilingFwkDataInput::kNum),
  kAllSymbolNum,
  kNum
};

enum class PrepareSymbolTilingCacheOutput {
  kUsedSymbolSource,
  kCacheableFwkData,
  kNum
};

LowerResult LoweringAutofuseNode(const ge::NodePtr &node, const LowerInput &lower_input);
}
#endif  // AIR_CXX_RUNTIME_V2_NODE_CONVERTER_AUTOFUSE_NODE_CONVERTER_H_
