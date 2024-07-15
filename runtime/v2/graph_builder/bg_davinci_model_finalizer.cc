/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "bg_davinci_model_finalizer.h"

#include "exe_graph/lowering/frame_selector.h"
#include "exe_graph/lowering/value_holder_utils.h"

namespace gert {
namespace bg {
namespace {
const std::string kDavinciModelFinalizer = "DavinciModelFinalizer";
}
ValueHolderPtr DavinciModelFinalizer(const ValueHolderPtr &davinci_model_holder, LoweringGlobalData &global_data) {
  auto builder = []() -> std::vector<bg::ValueHolderPtr> {
    return FrameSelector::OnDeInitRoot([]() -> std::vector<ValueHolderPtr> {
      return {ValueHolder::CreateVoid<ValueHolder>(kDavinciModelFinalizer.c_str(), {})};
    });
  };
  const auto &davinci_model_finalizer_list = global_data.GetOrCreateUniqueValueHolder(kDavinciModelFinalizer, builder);
  GE_ASSERT_TRUE(!davinci_model_finalizer_list.empty());
  const auto &davinci_model_finalizer = davinci_model_finalizer_list[0];
  GE_ASSERT_NOTNULL(davinci_model_finalizer);

  GE_ASSERT_NOTNULL(davinci_model_holder);
  GE_ASSERT_TRUE(ValueHolderUtils::IsNodeValid(davinci_model_holder));
  GE_ASSERT_SUCCESS(davinci_model_finalizer->AppendInputs({davinci_model_holder}));
  GELOGD("Success to add data edge from davinci_model %s to davinci_model_finalizer.",
         ValueHolderUtils::GetNodeNameBarePtr(davinci_model_holder));

  return davinci_model_finalizer;
}
}  // namespace bg
}  // namespace gert
