/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "template_generator_handler.h"
#include "platform/platform_factory.h"
#include "platform/common/base_template_generator.h"

namespace optimize::autoschedule {
ge::Status TemplateGeneratorHandler::GenerateTemplates(const ge::AscGraph &origin_graph,
                                                       std::vector<AutoScheduleOutput> &tiling_cases) {
  const auto &platform = PlatformFactory::GetInstance().GetPlatform();
  GE_CHECK_NOTNULL(platform, "Platform is not found.");
  const auto &generator = platform->GetTemplateGenerator();
  GE_CHECK_NOTNULL(generator, "Get template generator by platform failed.");
  return generator->GenerateTemplates(origin_graph, tiling_cases);
}
}  // namespace optimize::autoschedule
