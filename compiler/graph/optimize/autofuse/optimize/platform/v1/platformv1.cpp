/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "platformv1.h"
#include "alignment_strategy.h"
namespace optimize {
const static std::string kSupportedPlat910B1 = "Ascend910B1";
const static std::string kSupportedPlat910B2 = "Ascend910B2";
const static std::string kSupportedPlat910B2C = "Ascend910B2C";
const static std::string kSupportedPlat910B3 = "Ascend910B3";
const static std::string kSupportedPlat910B4 = "Ascend910B4";
const static std::string kSupportedPlat910C = "Ascend910_93";
ge::Status PlatformV1::MergeSubFunctions(ge::AscGraph &impl_graph) {
  return ge::SUCCESS;
}

std::unique_ptr<BaseAlignmentStrategy> PlatformV1::GetAlignmentStrategy() {
  return ge::ComGraphMakeUnique<AlignmentStrategy>();
}

static PlatformRegistrar<PlatformV1> registrar_910b1(kSupportedPlat910B1);
static PlatformRegistrar<PlatformV1> registrar_910b2(kSupportedPlat910B2);
static PlatformRegistrar<PlatformV1> registrar_910b2c(kSupportedPlat910B2C);
static PlatformRegistrar<PlatformV1> registrar_910b3(kSupportedPlat910B3);
static PlatformRegistrar<PlatformV1> registrar_910b4(kSupportedPlat910B4);
static PlatformRegistrar<PlatformV1> registrar_910c(kSupportedPlat910C);
}  // namespace optimize