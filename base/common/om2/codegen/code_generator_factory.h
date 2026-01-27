/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_CODE_GENERATOR_FACTORY_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_CODE_GENERATOR_FACTORY_H_
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "framework/common/debug/ge_log.h"
#include "common/plugin/ge_make_unique_util.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "om2_code_printer.h"

namespace ge {
class TaskCodeGenerator;
using TaskCodeGeneratorPtr = std::shared_ptr<TaskCodeGenerator>;
class FileGenerator;
using FileGeneratorPtr = std::shared_ptr<FileGenerator>;

template <typename KeyT, typename ObjectT>
class CodeGeneratorFactory {
 public:
  // TaskManagerCreator function def
  using CodeGeneratorCreatorFun = std::function<ObjectT(void)>;

  static CodeGeneratorFactory &Instance() {
    if (g_user_defined_instance_ != nullptr) {
      return *g_user_defined_instance_;
    } else {
      static CodeGeneratorFactory instance;
      return instance;
    }
  }
  static void Replace(std::shared_ptr<CodeGeneratorFactory> ins) {
    g_user_defined_instance_ = std::move(ins);
  }

  ObjectT Create(const KeyT generator_type) {
    const auto iter = creator_map_.find(generator_type);
    if (iter == creator_map_.end()) {
      GELOGW("Cannot find generator type %d in inner map.", static_cast<int32_t>(generator_type));
      return nullptr;
    }

    return iter->second();
  }

  // TaskInfo registerar
  class Registerar {
   public:
    Registerar(const KeyT type, const CodeGeneratorCreatorFun &func) noexcept {
      CodeGeneratorFactory::Instance().RegisterCreator(type, func);
    }

    ~Registerar() = default;
  };

 private:
  CodeGeneratorFactory() = default;

  ~CodeGeneratorFactory() = default;

  // register creator, this function will call in the constructor
  void RegisterCreator(const KeyT type, const CodeGeneratorCreatorFun &func) {
    const auto iter = creator_map_.find(type);
    if (iter != creator_map_.end()) {
      GELOGD("TaskManagerFactory::RegisterCreator: %d creator already exist", static_cast<int32_t>(type));
      return;
    }

    creator_map_[type] = func;
  }

  std::map<KeyT, CodeGeneratorCreatorFun> creator_map_;

  inline static std::shared_ptr<CodeGeneratorFactory> g_user_defined_instance_ = nullptr;
};

#define REGISTER_TASK_CODE_GENERATOR(type, clazz)                                                             \
  namespace {                                                                                                 \
  TaskCodeGeneratorPtr Creator_Task_Code_Generator_##type() {                                                 \
    std::shared_ptr<clazz> ptr = nullptr;                                                                     \
    ptr = MakeShared<clazz>();                                                                                \
    return ptr;                                                                                               \
  }                                                                                                           \
  CodeGeneratorFactory<ModelTaskType, TaskCodeGeneratorPtr>::Registerar g_Task_Code_Generator_Creator_##type( \
      ModelTaskType::type, &Creator_Task_Code_Generator_##type);                                              \
  }  // namespace

#define REGISTER_FILE_CODE_GENERATOR(type, clazz)                                                              \
  namespace {                                                                                                  \
  FileGeneratorPtr Creator_Task_Code_Generator_##type() {                                                      \
    std::shared_ptr<clazz> ptr = nullptr;                                                                      \
    ptr = MakeShared<clazz>();                                                                                 \
    return ptr;                                                                                                \
  }                                                                                                            \
  CodeGeneratorFactory<GeneratedFileIndex, FileGeneratorPtr>::Registerar g_File_Code_Generator_Creator_##type( \
      GeneratedFileIndex::type, &Creator_Task_Code_Generator_##type);                                          \
  }  // namespace
}  // namespace ge
#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_CODE_GENERATOR_FACTORY_H_