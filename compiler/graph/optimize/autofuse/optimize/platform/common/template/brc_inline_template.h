/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_PLATFORM_COMMON_TEMPLATE_BRC_INLINE_TEMPLATE_H
#define OPTIMIZE_PLATFORM_COMMON_TEMPLATE_BRC_INLINE_TEMPLATE_H

#include "platform/common/base_template.h"

namespace optimize {
const std::set<std::string> kBrcInlineSupportedSet = {
    ge::ascir_op::Add::Type,     ge::ascir_op::Sub::Type,     ge::ascir_op::Mul::Type,     ge::ascir_op::Div::Type,
    ge::ascir_op::TrueDiv::Type, ge::ascir_op::Maximum::Type, ge::ascir_op::Minimum::Type,
};

class BrcInlineTemplate : public BaseTemplate {
 public:
  ~BrcInlineTemplate() override = default;
  explicit BrcInlineTemplate() = default;

  std::string GenName(const std::string &general_case_name) override;
  static bool IsNodeSupportBrcInline(const ge::NodePtr &node);
  ge::Status Generate(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                      ge::AscGraph &new_case) override;
  bool NeedDropBasedCase(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                         const ge::AscGraph &new_case) override;

  BrcInlineTemplate(const BrcInlineTemplate &) = delete;
  BrcInlineTemplate &operator=(const BrcInlineTemplate &) = delete;
  BrcInlineTemplate(BrcInlineTemplate &&) = delete;
  BrcInlineTemplate &operator=(BrcInlineTemplate &&) = delete;
};
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_TEMPLATE_BRC_INLINE_TEMPLATE_H
