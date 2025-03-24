/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TESTS_UT_GE_RUNTIME_V2_SPACE_REGISTRY_FAKER_H_
#define AIR_CXX_TESTS_UT_GE_RUNTIME_V2_SPACE_REGISTRY_FAKER_H_
#include "register/op_impl_registry_api.h"
#include "register/op_impl_registry_holder_manager.h"
#include "register/op_impl_space_registry.h"
#include "graph/any_value.h"
#include "common/debug/ge_log.h"
#include "graph/op_desc.h"
#include "common/util/mem_utils.h"

namespace gert {
int SuperSystem(const char *cmd, char *retmsg, int msg_len);
std::string GetTempOppBasePath();
void DestroyTempOppPath();
std::vector<std::string> CreateSceneInfo();
void CreateVersionInfo();
void DestroyVersionInfo();
void LoadDefaultSpaceRegistry();
void UnLoadDefaultSpaceRegistry();
void CreateOpmasterSoEnvInfoFunc(std::string opp_path);
void CreateVendorsOppSo(const std::string &opp_path, const std::string &customize_1 = "",
                        const std::string &customize_2 = "");

void CreateBuiltInSplitAndUpgradedSo(std::vector<std::string> &paths);

class SpaceRegistryFaker {
 public:
  OpImplSpaceRegistryPtr Build() {
    auto impl_num = GetRegisteredOpNum();
    auto impl_funcs = std::unique_ptr<TypesToImpl[]>(new(std::nothrow) TypesToImpl[impl_num]);
    auto ret = GetOpImplFunctions(reinterpret_cast<TypesToImpl *>(impl_funcs.get()), impl_num);
    if (ret != ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "Get functions from OpImplRegistry failed!");
      return nullptr;
    }
    auto registry_holder = std::make_shared<gert::OpImplRegistryHolder>();
    auto &types_to_impl = registry_holder->GetTypesToImpl();
    for (size_t i = 0U; i < impl_num; ++i) {
      types_to_impl[impl_funcs[i].op_type] = impl_funcs[i].funcs;
    }
    GELOGI("ori size:%zu, after size:%zu", types_to_impl.size(), registry_holder->GetTypesToImpl().size());
    auto space_registry = std::make_shared<gert::OpImplSpaceRegistry>();
    space_registry->AddRegistry(registry_holder);
    return space_registry;
  }

  std::shared_ptr<OpImplSpaceRegistryArray> BuildRegistryArray() {
    auto space_registry_array = ge::MakeShared<OpImplSpaceRegistryArray>();
    if (space_registry_array == nullptr) {
      return nullptr;
    }
    space_registry_array->at(static_cast<size_t>(ge::OppImplVersion::kOpp)) = Build();
    space_registry_array->at(static_cast<size_t>(ge::OppImplVersion::kOppKernel)) = Build();
    return space_registry_array;
  }
  static OpTypesToImplMap *SavePreRegisteredSpaceRegistry();
  static void RestorePreRegisteredSpaceRegistry();
  static void UpdateOpImplToDefaultSpaceRegistry() {
    SavePreRegisteredSpaceRegistry();
    auto space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
    if (space_registry == nullptr) {
      space_registry = std::make_shared<OpImplSpaceRegistry>();
      if (space_registry == nullptr) {
        GELOGE(ge::FAILED, "Create space registry failed!");
        return;
      }
    }
    auto impl_num = GetRegisteredOpNum();
    auto impl_funcs = std::unique_ptr<TypesToImpl[]>(new(std::nothrow) TypesToImpl[impl_num]);
    auto ret = GetOpImplFunctions(reinterpret_cast<TypesToImpl *>(impl_funcs.get()), impl_num);
    if (ret !=  ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "Get functions from OpImplRegistry failed!");
      return;
    }
    auto registry_holder = std::make_shared<gert::OpImplRegistryHolder>();
    auto &types_to_impl = registry_holder->GetTypesToImpl();
    for (size_t i = 0U; i < impl_num; ++i) {
      types_to_impl[impl_funcs[i].op_type] = impl_funcs[i].funcs;
    }
    GELOGI("ori size:%zu, after size:%zu", types_to_impl.size(), registry_holder->GetTypesToImpl().size());

    space_registry->AddRegistry(registry_holder);
    gert::DefaultOpImplSpaceRegistry::GetInstance().SetDefaultSpaceRegistry(space_registry);
    RestorePreRegisteredSpaceRegistry();
  }

  static void SetefaultSpaceRegistryNull() {
    gert::DefaultOpImplSpaceRegistry::GetInstance().SetDefaultSpaceRegistry(nullptr);
  }
};
}  // namespace gert
#endif  //AIR_CXX_TESTS_UT_GE_RUNTIME_V2_SPACE_REGISTRY_FAKER_H_
