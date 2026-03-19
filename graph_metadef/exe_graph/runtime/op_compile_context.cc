/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge_context.h"
#include "exe_graph/runtime/op_compile_context.h"
#include "platform/platform_info.h"

namespace gert {
graphStatus OpCompileContext::GetOption(const AscendString &option_key, AscendString &option) const {
  std::string option_str;
  const auto ret = ge::GetContext().GetOption(option_key.GetString(), option_str);
  option = AscendString(option_str.c_str());
  return ret;
}
graphStatus OpCompileContext::GetPlatformInfos(fe::PlatFormInfos &platform_info, fe::OptionalInfos& optional_infos) const {
  const auto res = fe::PlatformInfoManager::GeInstance().GetPlatformInfoWithOutSocVersion(platform_info , optional_infos);
  return res;
}
}  // namespace gert
