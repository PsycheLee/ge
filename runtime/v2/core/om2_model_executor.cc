/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <dlfcn.h>
#include <string>
#include "registry/op_impl_space_registry_v2.h"
#include "runtime/om2_model_executor.h"
#include "common/checker.h"
#include "common/helper/om2/om2_utils.h"
#include "common/helper/om2/zip_archive.h"
#include "mmpa/mmpa_api.h"

namespace gert {
namespace {
using CreateFunc = void *(*)();
using InitResourcesFunc = int (*)(void *);
using LoadFunc = int (*)(void *);
using ExecFunc = int (*)(void*, void *, int, void **);
//  TODO: 代码中Release需要放到析构里做里
using DestroyFunc = int (*)(void *);
std::string GetFileNameWithoutExt(const std::string &file_name, const std::string &ext) {
  return file_name.size() >= ext.size() ? file_name.substr(file_name.size() - ext.size()) : "";
}
bool isTargetFileExtension(const std::string &file_name, const std::string &ext) {
  return file_name.size() >= ext.size() && file_name.substr(file_name.size() - ext.size()) == ext;
}
}

ge::graphStatus Om2ModelExecutor::PrepareLib() {
  std::string ws_dir;
  GE_ASSERT_SUCCESS(ge::Om2Utils::CreateOm2WorkspaceDir(ws_dir, ""));
  ws_dir_ = ws_dir;
  ge::RAIIZipArchive archive(archive_path_);
  GE_ASSERT_TRUE(archive.IsGood());
  const auto file_names = archive.ListFiles();
  bool is_contain_so = false;
  std::string cpp_file_path;
  // TODO: 当前假定一个om2仅包含一个cpp和/或一个so
  for (const auto &file_name : file_names) {
    if (isTargetFileExtension(file_name, ".cpp")) {
      GE_ASSERT_TRUE(archive.ExtractToFile(file_name, ws_dir_));
      cpp_file_path = ws_dir_ + file_name;
    } else if (isTargetFileExtension(file_name, ".so")) {
      GE_ASSERT_TRUE(archive.ExtractToFile(file_name, ws_dir_));
      is_contain_so = true;
      lib_name_ = ws_dir_ + file_name;
    } else if (isTargetFileExtension(file_name, ".o")) {
      GE_ASSERT_TRUE(archive.ExtractToFile(file_name, ws_dir_));
    }
  }
  // 如果仅包含cpp文件，则重新编译so
  if (!is_contain_so && !cpp_file_path.empty()) {
    lib_name_ = GetFileNameWithoutExt(cpp_file_path, ".cpp") + ".o";
    GE_ASSERT_SUCCESS(ge::Om2Utils::CompileGeneratedCppToSo({cpp_file_path}, lib_name_));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Om2ModelExecutor::LoadLib() {
  if (dll_handle_ != nullptr) {
    GELOGD("Do not need to load lib.");
    return ge::GRAPH_SUCCESS;
  }
  GELOGI("To invoke dlopen on lib: %s", lib_name_.c_str());
  constexpr uint32_t open_flag = static_cast<uint32_t>(MMPA_RTLD_NOW) | static_cast<uint32_t>(MMPA_RTLD_GLOBAL);
  dll_handle_ = mmDlopen(lib_name_.c_str(), static_cast<int32_t>(open_flag));
  if (dll_handle_ == nullptr) {
    const char_t *error = mmDlerror();
    error = (error == nullptr) ? "" : error;
    GELOGE(ge::FAILED, "[Invoke][DlOpen] failed. path = %s, error = %s", lib_name_.c_str(), error);
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

void Om2ModelExecutor::UnloadLib() {
  if (!dll_handle_) {
    GELOGD("Do not need to unload lib.");
    return;
  }
  const int32_t ret = mmDlclose(dll_handle_);
  if (ret != 0) {
    const char_t *error = mmDlerror();
    error = (error == nullptr) ? "" : error;
    GELOGI("[Invoke][Dlclose] failed. path = %s, error = %s", lib_name_.c_str(), error);
  }
}

ge::graphStatus Om2ModelExecutor::Initialize() {
  GE_ASSERT_SUCCESS(PrepareLib());
  GE_ASSERT_SUCCESS(LoadLib());
  // 创建Om2Container对象
  if (!om2_container_handle_) {
    const auto create_func = reinterpret_cast<CreateFunc>(mmDlsym(dll_handle_, "om2_create"));
    GE_ASSERT_NOTNULL(create_func);
    om2_container_handle_ = create_func();
    GE_ASSERT_NOTNULL(om2_container_handle_);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Om2ModelExecutor::Load() {
  GE_ASSERT_TRUE(dll_handle_ && om2_container_handle_);
  // 初始化资源
  const auto init_resource_func = reinterpret_cast<InitResourcesFunc>(mmDlsym(dll_handle_, "om2_init_resources"));
  GE_ASSERT_NOTNULL(init_resource_func);
  GE_ASSERT_SUCCESS(init_resource_func(om2_container_handle_));
  // 模型加载
  const auto model_load_func = reinterpret_cast<LoadFunc>(mmDlsym(dll_handle_, "om2_load"));
  GE_ASSERT_NOTNULL(model_load_func);
  GE_ASSERT_SUCCESS(model_load_func(om2_container_handle_));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Om2ModelExecutor::Execute(void *const stream, Tensor **inputs, size_t input_num, Tensor **outputs, size_t output_num) {
  (void)outputs;
  (void)output_num;
  GE_ASSERT_TRUE(dll_handle_ && om2_container_handle_);
  const auto exec_func = reinterpret_cast<ExecFunc>(mmDlsym(dll_handle_, "om2_exec"));
  GE_ASSERT_NOTNULL(exec_func);
  GE_ASSERT_SUCCESS(exec_func(om2_container_handle_, stream, input_num, reinterpret_cast<void **>(inputs)));
  // 调用exec_func
  return ge::GRAPH_SUCCESS;
}

Om2ModelExecutor::~Om2ModelExecutor() {
  if (dll_handle_ && om2_container_handle_) {
    const auto destroy_func = reinterpret_cast<DestroyFunc>(mmDlsym(dll_handle_, "om2_destroy"));
    if (destroy_func) {
      const auto destroy_ret = destroy_func(om2_container_handle_);
      if (destroy_ret != ge::GRAPH_SUCCESS) {
        GELOGI("Releasing resources failed.");
      }
    } else {
      GELOGI("om2_destroy func not found.");
    }
  }
  UnloadLib();
  if (mmAccess2(ws_dir_.c_str(), M_F_OK) == EN_OK) {
    ge::Om2Utils::RmOm2WorkspaceDir(ws_dir_);
  }
}
}  // namespace gert