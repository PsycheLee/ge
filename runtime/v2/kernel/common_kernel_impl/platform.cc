/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "platform.h"
#include "common/checker.h"
#include "framework/common/helper/model_helper.h"
#include "register/kernel_registry.h"

namespace gert {
namespace kernel {
namespace {
constexpr char const *kDefaultCoreType = "AiCore";
const std::map<CoreTypeIndex, std::string> kCoreTypeReflection{
    {CoreTypeIndex::kAiCore, "AiCore"}, {CoreTypeIndex::kVectorCore, "VectorCore"}, {CoreTypeIndex::kMix, "Mix"},
    {CoreTypeIndex::kMixAic, "MIX_AIC"}, {CoreTypeIndex::kMixAiv, "MIX_AIV"},
    {CoreTypeIndex::kMixAiCore, "MIX_AICORE"}, {CoreTypeIndex::kMixAiVector, "MIX_VECTOR_CORE"}};
}  // namespace
ge::graphStatus GetPlatformInfo(KernelContext *context) {
  auto platform_holder = context->GetOutputPointer<fe::PlatFormInfos>(0);
  GE_ASSERT_NOTNULL(platform_holder);
  ge::ModelHelper model_helper;
  return model_helper.HandleDeviceInfo(*platform_holder);
}

ge::graphStatus BuildPlatformOutputs(const ge::FastNode *node, KernelContext *context) {
  (void)node;
  auto platform_chain = context->GetOutput(0);
  GE_ASSERT_NOTNULL(platform_chain);
  auto platform_info = new (std::nothrow) fe::PlatFormInfos();
  platform_chain->SetWithDefaultDeleter(platform_info);

  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(GetPlatformInfo).RunFunc(GetPlatformInfo).OutputsCreator(BuildPlatformOutputs);

ge::graphStatus AppendCoreTypeToPlatform(KernelContext *context) {
  auto platform_holder = context->GetInputValue<fe::PlatFormInfos *>(0);
  GE_ASSERT_NOTNULL(platform_holder);
  auto out_platform_holder = context->GetOutputPointer<fe::PlatFormInfos>(0);
  GE_ASSERT_NOTNULL(out_platform_holder);
  *out_platform_holder = *platform_holder;
  auto core_type_holder = context->GetInputPointer<CoreTypeIndex>(1);
  GE_ASSERT_NOTNULL(core_type_holder);

  const auto iter = kCoreTypeReflection.find(*core_type_holder);
  if (iter != kCoreTypeReflection.end()) {
    out_platform_holder->SetCoreNumByCoreType(iter->second);
    GELOGD("Set core type to %s.", iter->second.c_str());
  } else {
    out_platform_holder->SetCoreNumByCoreType(kDefaultCoreType);
    GELOGD("Set core type to %s.", kDefaultCoreType);
  }

  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(AppendCoreTypeToPlatform).RunFunc(AppendCoreTypeToPlatform).OutputsCreator(BuildPlatformOutputs);
}  // namespace kernel
}  // namespace gert
