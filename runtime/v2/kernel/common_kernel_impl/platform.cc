/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "platform.h"
#include "common/checker.h"
#include "framework/common/helper/model_helper.h"
#include "register/kernel_registry.h"
#include "register/core_num_utils.h"
#include "acl/acl_rt.h"
#include "register/ge_platform_infos_manager.h"
#include "register/kernel_registry.h"
#include <climits>

namespace gert {
namespace kernel {
namespace {
constexpr char const *kDefaultCoreType = "AiCore";
const std::map<CoreTypeIndex, std::string> kCoreTypeReflection{
    {CoreTypeIndex::kAiCore, "AiCore"}, {CoreTypeIndex::kVectorCore, "VectorCore"}, {CoreTypeIndex::kMix, "Mix"},
    {CoreTypeIndex::kMixAic, "MIX_AIC"}, {CoreTypeIndex::kMixAiv, "MIX_AIV"},
    {CoreTypeIndex::kMixAiCore, "MIX_AICORE"}, {CoreTypeIndex::kMixAiVector, "MIX_VECTOR_CORE"}};

ge::graphStatus ResolveRuntimeEffectiveCoreNum(const int32_t serialized_core_num, const int64_t source_value,
                                               const int32_t runtime_baseline, int32_t &effective_core_num) {
  ge::CoreNumSource source = ge::CoreNumSource::kUnset;
  GE_CHK_STATUS_RET(ge::CoreNumUtils::ParseCoreNumSourceValue("core_num_source", source_value, source));
  effective_core_num = ge::CoreNumUtils::ResolveRuntimeCoreNum(serialized_core_num, serialized_core_num >= 0,
                                                               source, runtime_baseline);
  return ge::GRAPH_SUCCESS;
}
}  // namespace
ge::graphStatus GetPlatformInfo(KernelContext *context) {
  auto platform_holder = context->GetOutputPointer<fe::PlatFormInfos>(0);
  GE_ASSERT_NOTNULL(platform_holder);
  ge::ModelHelper model_helper;
  fe::PlatformInfo platform_info;
  GE_ASSERT_SUCCESS(model_helper.HandleDeviceInfo(*platform_holder, platform_info));   // rts刷新过的值认为是默认的platform，取过来
  auto core_num_infos_holder = context->GetOutputPointer<CoreNumInfos>(1);
  GE_ASSERT_NOTNULL(core_num_infos_holder);
  core_num_infos_holder->soc_aicore_num = static_cast<int32_t>(platform_info.soc_info.ai_core_cnt);
  core_num_infos_holder->soc_vec_core_num = static_cast<int32_t>(platform_info.soc_info.vector_core_cnt);
  GE_ASSERT_SUCCESS(ge::CoreNumUtils::ParseCoreNumFromPlatformInfos(*platform_holder, ge::kAiCoreCntIni,
                                                                    core_num_infos_holder->global_aicore_num));
  GE_ASSERT_SUCCESS(ge::CoreNumUtils::ParseCoreNumFromPlatformInfos(*platform_holder, ge::kVectorCoreCntIni,
                                                                    core_num_infos_holder->global_vec_core_num));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildPlatformOutputs(const ge::FastNode *node, KernelContext *context) {
  (void)node;

  auto platform_chain = context->GetOutput(0);
  GE_ASSERT_NOTNULL(platform_chain);
  auto platform_info = new (std::nothrow) fe::PlatFormInfos();
  platform_chain->SetWithDefaultDeleter(platform_info);

  auto core_num_infos_chain = context->GetOutput(1);
  GE_ASSERT_NOTNULL(core_num_infos_chain);
  auto core_num_infos = new (std::nothrow) CoreNumInfos();
  core_num_infos_chain->SetWithDefaultDeleter(core_num_infos);

  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(GetPlatformInfo).RunFunc(GetPlatformInfo).OutputsCreator(BuildPlatformOutputs);

ge::graphStatus AppendCoreTypeToPlatform(KernelContext *context) {
  auto platform_holder = context->GetInputValue<fe::PlatFormInfos *>(0);
  GE_ASSERT_NOTNULL(platform_holder);
  auto core_type_holder = context->GetInputPointer<CoreTypeIndex>(1);
  GE_ASSERT_NOTNULL(core_type_holder);
  const auto op_ai_core_num_holder = context->GetInputValue<int32_t>(2);
  const auto op_vector_core_num_holder = context->GetInputValue<int32_t>(3);
  const auto op_ai_core_source_holder = context->GetInputValue<int64_t>(4);
  const auto op_vector_core_source_holder = context->GetInputValue<int64_t>(5);
  const auto core_num_infos_holder = context->GetInputValue<CoreNumInfos *>(6);
  GE_ASSERT_NOTNULL(core_num_infos_holder);

  int32_t baseline_aicore_num = 0;
  int32_t baseline_vector_num = 0;
  GE_ASSERT_SUCCESS(ge::CoreNumUtils::ParseCoreNumFromPlatformInfos(*platform_holder, ge::kAiCoreCntIni,
                                                                    baseline_aicore_num));
  GE_ASSERT_SUCCESS(ge::CoreNumUtils::ParseCoreNumFromPlatformInfos(*platform_holder, ge::kVectorCoreCntIni,
                                                                    baseline_vector_num));

  int32_t effective_aicore_num = baseline_aicore_num;
  int32_t effective_vector_num = baseline_vector_num;
  GE_ASSERT_SUCCESS(ResolveRuntimeEffectiveCoreNum(op_ai_core_num_holder, op_ai_core_source_holder,
                                                   baseline_aicore_num, effective_aicore_num));
  GE_ASSERT_SUCCESS(ResolveRuntimeEffectiveCoreNum(op_vector_core_num_holder, op_vector_core_source_holder,
                                                   baseline_vector_num, effective_vector_num));

  // 用runtime effective核数刷新第一个输出：PlatformInfos
  auto out_platform_holder = context->GetOutputPointer<fe::PlatFormInfos>(0);
  GE_ASSERT_NOTNULL(out_platform_holder);
  fe::PlatFormInfos *effective_platform_holder =
      ge::GePlatformInfosManager::GetInstance().GetPlatformInfos(effective_aicore_num, effective_vector_num);
  GE_ASSERT_NOTNULL(effective_platform_holder);
  *out_platform_holder = *effective_platform_holder;
  const auto iter = kCoreTypeReflection.find(*core_type_holder);
  if (iter != kCoreTypeReflection.end()) {
    out_platform_holder->SetCoreNumByCoreType(iter->second);
    GELOGD("Set core type to %s.", iter->second.c_str());
  } else {
    out_platform_holder->SetCoreNumByCoreType(kDefaultCoreType);
    GELOGD("Set core type to %s.", kDefaultCoreType);
  }

  // 用runtime effective核数填充第二个输出：CoreNumInfos
  auto out_core_num_infos_holder = context->GetOutputPointer<CoreNumInfos>(1);
  GE_ASSERT_NOTNULL(out_core_num_infos_holder);
  *out_core_num_infos_holder = *core_num_infos_holder;
  out_core_num_infos_holder->op_aicore_num = effective_aicore_num;
  out_core_num_infos_holder->op_vec_core_num = effective_vector_num;

  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(AppendCoreTypeToPlatform).RunFunc(AppendCoreTypeToPlatform).OutputsCreator(BuildPlatformOutputs);
}  // namespace kernel
}  // namespace gert
