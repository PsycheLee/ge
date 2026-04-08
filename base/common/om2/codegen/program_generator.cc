/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "program_generator.h"
#include "common/om2/codegen/ast/ast_nodes.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "common/om2/codegen/file_handler/args_manager_file_handler.h"
#include "common/om2/codegen/file_handler/interface_file_handler.h"
#include "common/om2/codegen/file_handler/kernel_reg_file_handler.h"
#include "common/om2/codegen/file_handler/load_and_run_file_handler.h"
#include "common/om2/codegen/file_handler/resources_file_handler.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
Status ProgramGenerator::GenerateProgram() {
  GE_ASSERT_SUCCESS(GenerateKernelRegSource());
  GE_ASSERT_SUCCESS(GenerateInterfaceHeader());
  GE_ASSERT_SUCCESS(GenerateResourcesSource());
  GE_ASSERT_SUCCESS(GenerateLoadAndRunSource());
  GE_ASSERT_SUCCESS(GenerateArgsManagerSource());
  GE_ASSERT_SUCCESS(GenerateMakeFile());
  return SUCCESS;
}

Status ProgramGenerator::EmitProgram() {
  CppEmitter emitter;
  for (size_t i = 0U; i < static_cast<size_t>(GeneratedFileIndex::kEnd); ++i) {
    auto &file = program_files_[i];
    if (!file.content.empty()) {
      continue;
    }
    if (file.unit == nullptr) {
      continue;
    }
    std::string code_content;
    GE_ASSERT_SUCCESS(file.unit->Accept(emitter, code_content), "[OM2] Program %zu code generation failed.", i);
    file.content = code_content;
  }
  return SUCCESS;
}

Status ProgramGenerator::GenerateInterfaceHeader() {
  ResetProgramFile(GeneratedFileIndex::kInterfaceHeaderFile);
  AstBuildContext ast(ast_ctx_);
  InterfaceFileHandler interface_handler(ast, om2_doc_, task_code_handler_list_);
  auto *translation_unit = ast.File({
      ast.Include("iostream", IncludeDecl::Kind::kAngle),
      ast.Include("cstddef", IncludeDecl::Kind::kAngle),
      ast.Include("ctime", IncludeDecl::Kind::kAngle),
      ast.Include("chrono", IncludeDecl::Kind::kAngle),
      ast.Include("fstream", IncludeDecl::Kind::kAngle),
      ast.Include("iomanip", IncludeDecl::Kind::kAngle),
      ast.Include("sstream", IncludeDecl::Kind::kAngle),
      ast.Include("vector", IncludeDecl::Kind::kAngle),
      ast.Include("unordered_map", IncludeDecl::Kind::kAngle),
      ast.Include("functional", IncludeDecl::Kind::kAngle),
      ast.Include("cstdint", IncludeDecl::Kind::kAngle),
      ast.Include("type_traits", IncludeDecl::Kind::kAngle),
      ast.Include("securec.h"),
      ast.Include("acl/acl.h"),
      ast.Include("acl/acl_base.h"),
      ast.Include("exe_graph/runtime/tensor.h"),
      ast.Space(),
      ast.StablePart(StablePartId::kInterfaceMacros),
      ast.StablePart(StablePartId::kInterfacePointerHelpers),
      ast.Namespace("om2", {
          ast.Field("constexpr int32_t", "INPUT_NUM", static_cast<int>(om2_doc_.model_io.input_count)),
          ast.Field("constexpr int32_t", "OUTPUT_NUM", static_cast<int>(om2_doc_.model_io.output_count)),
          interface_handler.BuildOm2ModelHandleAlias(),
          interface_handler.BuildBinDataInfoStruct(),
          interface_handler.BuildAicpuParamHeadStruct(),
          interface_handler.BuildAicpuSessionInfoStruct(),
          interface_handler.BuildArgsInfoStruct(),
          ast.StablePart(StablePartId::kScopeGuard, StablePartPlacement::kNamespace),
          interface_handler.BuildOm2ArgsTableClass(),
          interface_handler.BuildOm2ModelClass(),
      }),
      ast.ExternBlock("C", interface_handler.BuildExternalApiDecls()),
  });
  auto &file = MutableProgramFile(GeneratedFileIndex::kInterfaceHeaderFile);
  file.unit = translation_unit;
  return SUCCESS;
}

Status ProgramGenerator::GenerateResourcesSource() {
  ResetProgramFile(GeneratedFileIndex::kResourcesFile);
  AstBuildContext ast(ast_ctx_);
  ResourcesFileHandler resources_handler(ast, om2_doc_, task_code_handler_list_);
  auto *translation_unit = ast.File({
      ast.Include(om2_doc_.model_name + "_interface.h"),
      ast.Space(),
      ast.Namespace("om2", {
          resources_handler.BuildOm2ModelConstructor(),
          resources_handler.BuildOm2ModelDestructor(),
          resources_handler.BuildInitResourcesMethod(),
          resources_handler.BuildReleaseResourcesMethod(),
      }),
  });
  auto &file = MutableProgramFile(GeneratedFileIndex::kResourcesFile);
  file.unit = translation_unit;
  GELOGD("[OM2] Interface header file code is generated.");
  return SUCCESS;
}

Status ProgramGenerator::GenerateArgsManagerSource() {
  ResetProgramFile(GeneratedFileIndex::kArgsManagerFile);
  AstBuildContext ast(ast_ctx_);
  ArgsManagerFileHandler args_manager_handler(ast, om2_doc_, task_code_handler_list_);
  auto *translation_unit = ast.File({
      ast.Include(om2_doc_.model_name + "_interface.h"),
      ast.Space(),
      ast.Namespace("om2", {
          args_manager_handler.BuildInitMethod(),
          args_manager_handler.BuildDestructor(),
          args_manager_handler.BuildGetArgsInfoMethod(),
          args_manager_handler.BuildGetDevArgAddrMethod(),
          args_manager_handler.BuildGetHostArgAddrMethod(),
          args_manager_handler.BuildUpdateHostArgsMethod(),
          args_manager_handler.BuildCopyArgsToDeviceMethod(),
      }),
  });
  auto &file = MutableProgramFile(GeneratedFileIndex::kArgsManagerFile);
  file.unit = translation_unit;
  GELOGD("[OM2] Args Manager source file code is generated.");
  return SUCCESS;
}

Status ProgramGenerator::GenerateKernelRegSource() {
  ResetProgramFile(GeneratedFileIndex::kKernelRegistryFile);
  AstBuildContext ast(ast_ctx_);
  KernelRegFileHandler kernel_reg_handler(ast, om2_doc_, task_code_handler_list_);
  std::vector<DeclNode *> anonymous_items = {
      ast.Field("constexpr uint32_t", "kMaxJsonFileLen", ast.UInt(512)),
      kernel_reg_handler.BuildBinaryBufferStruct(),
      kernel_reg_handler.BuildAicoreRegisterInfoStruct(),
      kernel_reg_handler.BuildAicpuRegisterInfoStruct(),
      kernel_reg_handler.BuildCustAicpuRegisterInfoStruct(),
      ast.StablePart(StablePartId::kReadBinaryFileToBuffer, StablePartPlacement::kNamespace),
      ast.StablePart(StablePartId::kGenerateJsonFile, StablePartPlacement::kNamespace),
      kernel_reg_handler.BuildAssembleAicpuLoadOptions(),
      kernel_reg_handler.BuildRegisterAicoreKernel(),
      kernel_reg_handler.BuildRegisterAicpuKernel(),
      kernel_reg_handler.BuildRegisterCustAicpuKernel(),
  };
  auto *translation_unit = ast.File({
      ast.Include(om2_doc_.model_name + "_interface.h"),
      ast.Namespace("om2", {
          ast.Namespace("", anonymous_items),
          kernel_reg_handler.BuildRegisterKernels(),
      }),
  });
  auto &file = MutableProgramFile(GeneratedFileIndex::kKernelRegistryFile);
  file.unit = translation_unit;
  GELOGD("[OM2] Kernel Reg source file code is generated.");
  return SUCCESS;
}

Status ProgramGenerator::GenerateLoadAndRunSource() {
  ResetProgramFile(GeneratedFileIndex::kLoadingAndRunningFile);
  AstBuildContext ast(ast_ctx_);
  LoadAndRunFileHandler load_and_run_handler(ast, om2_doc_, task_code_handler_list_);
  auto *translation_unit = ast.File({
      ast.Include("rt_external_kernel.h"),
      ast.Include(om2_doc_.model_name + "_interface.h"),
      ast.Space(),
      ast.Namespace("om2", {
          ast.Namespace("", load_and_run_handler.BuildAnonymousNamespaceItems()),
          load_and_run_handler.BuildLoadMethod(),
          load_and_run_handler.BuildRunAsyncMethod(),
          load_and_run_handler.BuildRunMethod(),
      }),
      ast.StablePart(StablePartId::kLoadAndRunExternalApis),
  });
  auto &file = MutableProgramFile(GeneratedFileIndex::kLoadingAndRunningFile);
  file.unit = translation_unit;
  GELOGD("[OM2] Load and run source file code is generated.");
  return SUCCESS;
}

Status ProgramGenerator::GenerateMakeFile() {
  ResetProgramFile(GeneratedFileIndex::kCMakeListsFile);
  const std::string model_name = om2_doc_.model_name;
  const std::string lib_name = model_name + "_om2";
  std::string cmakelists_content = R"(CANN_ROOT ?= $(ASCEND_HOME_PATH)
USE_STUB_LIB ?= 0

CXX := g++
TARGET := lib)" + lib_name + R"(.so
SRC_FILES := )" + model_name + R"(_resources.cpp )" + model_name + R"(_kernel_reg.cpp )" + model_name +
                                     R"(_load_and_run.cpp )" + model_name + R"(_args_manager.cpp

CXXFLAGS := -std=c++17 -O2 -fPIC \
  -I$(CANN_ROOT)/include \
  -I$(CANN_ROOT)/pkg_inc \
  -I$(CANN_ROOT)/pkg_inc/runtime \
  -I$(CANN_ROOT)/pkg_inc/runtime/runtime \
  -I$(CANN_ROOT)/pkg_inc/profiling \
  -I$(CURDIR)/include

ifeq ($(USE_STUB_LIB),1)
LIB_PATH := $(CANN_ROOT)/devlib
else
LIB_PATH := $(CANN_ROOT)/lib64
endif

LDFLAGS := -shared -L$(LIB_PATH) -Wl,--no-as-needed -lacl_rt -Wl,--as-needed

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC_FILES)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

  clean:
	rm -f $(TARGET)
)";
  auto &file = MutableProgramFile(GeneratedFileIndex::kCMakeListsFile);
  file.content = cmakelists_content + "\n";
  GELOGD("[OM2] Makefile code is generated.");
  return SUCCESS;
}
}  // namespace ge
