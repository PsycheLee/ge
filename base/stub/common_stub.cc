/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "local_engine/engine/host_cpu_engine.h"
#include "common/plugin/runtime_plugin_loader.h"
#include "common/plugin/opp_so_manager.h"
#include "common/omg_util.h"
#include "register/op_impl_space_registry.h"
#include "register/op_impl_registry_holder_manager.h"

namespace ge {
Status GetOriginalType(const ge::NodePtr &node, std::string &type) {
  (void)node;
  (void)type;
  return SUCCESS;
}

Status GetOppImplVersion(const NodePtr &node, OppImplVersion &opp_impl_version) {
  (void)node;
  (void)opp_impl_version;
  return SUCCESS;
}

HostCpuEngine &HostCpuEngine::GetInstance() {
  static HostCpuEngine instance;
  return instance;
}

ge::Status HostCpuEngine::Initialize(const std::string &path_base) {
  (void)path_base;
  initialized_ = true;
  return SUCCESS;
}

void HostCpuEngine::Finalize() const {
  GELOGI("start HostCpuEngine::Finalize");
}

Status HostCpuEngine::PrepareInputs(const ge::ConstOpDescPtr &op_desc,
                                    const std::vector<ConstGeTensorPtr> &inputs,
                                    std::map<std::string, const Tensor> &named_inputs) {
  (void)op_desc;
  (void)inputs;
  (void)named_inputs;
  return SUCCESS;
}

Status HostCpuEngine::PrepareOutputs(const ge::ConstOpDescPtr &op_desc,
                                     std::vector<GeTensorPtr> &outputs,
                                     std::map<std::string, Tensor> &named_outputs) {
  (void)op_desc;
  (void)outputs;
  (void)named_outputs;
  return SUCCESS;
}

Status HostCpuEngine::RunInternal(const ge::OpDescPtr &op_desc, HostCpuOp &op_kernel,
                                  const std::map<std::string, const Tensor> &named_inputs,
                                  std::map<std::string, Tensor> &named_outputs) {
  (void)op_desc;
  (void)op_kernel;
  (void)named_inputs;
  (void)named_outputs;
  return SUCCESS;
}

Status HostCpuEngine::Run(const NodePtr &node, HostCpuOp &kernel, const std::vector<ConstGeTensorPtr> &inputs,
                          std::vector<GeTensorPtr> &outputs) {
  (void)node;
  (void)kernel;
  (void)inputs;
  (void)outputs;
  return SUCCESS;
}

Status HostCpuEngine::ListSoFiles(const std::string &base_dir, std::vector<std::string> &names) {
  (void)base_dir;
  (void)names;
  return SUCCESS;
}

bool HostCpuEngine::IsSoFile(const std::string &file_name) {
  (void)file_name;
  return true;
}

Status HostCpuEngine::LoadLibs(std::vector<std::string> &lib_paths) {
  (void)lib_paths;
  return SUCCESS;
}

Status HostCpuEngine::LoadLib(const std::string &lib_path) {
  (void)lib_path;
  return SUCCESS;
}

Status HostCpuEngine::GetEngineRealPath(std::string &path) {
  (void)path;
  return SUCCESS;
}

RuntimePluginLoader &RuntimePluginLoader::GetInstance() {
  static RuntimePluginLoader instance;
  return instance;
}

graphStatus RuntimePluginLoader::Initialize(const std::string &path_base) {
  (void)path_base;
  return GRAPH_SUCCESS;
}

void OppSoManager::LoadOppPackage() const {}

OppSoManager &OppSoManager::GetInstance() {
  static OppSoManager instance;
  return instance;
}
} // namespace ge

namespace gert {
ge::graphStatus OpImplSpaceRegistry::GetOrCreateRegistry(const std::vector<ge::OpSoBinPtr> &bins,
                                                         const ge::SoInOmInfo &so_info,
                                                         const std::string &opp_path_identifier) {
  (void)bins;
  (void)so_info;
  (void)opp_path_identifier;
  return ge::GRAPH_SUCCESS;
}

DefaultOpImplSpaceRegistry &DefaultOpImplSpaceRegistry::GetInstance() {
  static DefaultOpImplSpaceRegistry instance;
  return instance;
}

void OpImplRegistryHolderManager::UpdateOpImplRegistries() {
}

OpImplRegistryHolderManager &OpImplRegistryHolderManager::GetInstance() {
  static OpImplRegistryHolderManager instance;
  return instance;
}

OpImplRegistryHolderManager::~OpImplRegistryHolderManager() {
}
}  // namespace gert
