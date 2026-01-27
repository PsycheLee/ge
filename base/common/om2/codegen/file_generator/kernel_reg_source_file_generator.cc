/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "kernel_reg_source_file_generator.h"


namespace ge {
void KernelRegSourceFileGenerator::AddLine(const std::string &content) {
  code_printer_->AddLine(GeneratedFileIndex::kKernelRegistryFile, content);
}

void KernelRegSourceFileGenerator::GenHeader() {
  std::string content = "#include \"" + code_printer_->GetFileName(GeneratedFileIndex::kInterfaceHeaderFile) +
                            "\"\n\n";
  AddLine(content);
}

Status KernelRegSourceFileGenerator::GenBody() {
  AddLine("namespace om2 {");
  AddLine("namespace {");
  GenConsts();
  GenCommonFuncs();
  GenKernelRegFuncsImpl();
  AddLine("} // namespace");
  GenRegisterKernelsImpl();
  AddLine("} // namespace om2");
  return SUCCESS;
}

Status KernelRegSourceFileGenerator::GenTaskCode() {
  const ComputeGraphPtr compute_graph = context_->ge_model->GetGraph();
  std::unordered_map<int64_t, OpDescPtr> op_list;
  for (const auto &node : compute_graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    op_list[op_desc->GetId()] = op_desc;
  }
  const auto &model_task_def = context_->ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  for (size_t i = 0UL; i < task_size; ++i) {
    domi::TaskDef *const task_def = model_task_def->mutable_task(static_cast<int32_t>(i));
    auto task_type = static_cast<ModelTaskType>(task_def->type());
    // TODO: 适配所有task类型后去除
    if (!Om2Utils::IsSupportedTask(task_type)) {
      continue;
    }
    auto &task_code_generator = context_->task_code_generator_list.at(i);
    GE_ASSERT_NOTNULL(task_code_generator, "Task code generator from type %d and task index %zu has not been created.",
                      task_def->type(), i);
    const auto op_index = task_code_generator->ParseOpIndex(*task_def);
    if (op_index != kInvalidOpIndex) {
      const OpDescPtr op_desc = op_list.at(op_index);
      GE_ASSERT_SUCCESS(
          task_code_generator->GenBinRegisterCode(*code_printer_, op_desc, *task_def, context_->func_handle_indices));
    }
  }
  context_->runtime_param.kernel_bin_num = context_->func_handle_indices.size();
  return SUCCESS;
}

void KernelRegSourceFileGenerator::GenConsts() {
  std::string content = R"(constexpr uint32_t kMaxJsonFileLen = 512U;
struct BinaryBuffer {
  std::unique_ptr<uint8_t[]> data;
  size_t size = 0;
};
struct AicoreRegisterInfo {
  uint32_t magic;
  const char *kernel_name;
  std::string file;
};
struct AicpuRegisterInfo {
  const char *op_kernel_lib;
  const char *so_name;
  const char *kernel_name;
  const char *op_type;
};
struct CustAicpuRegisterInfo {
  const char *kernel_name;
  const char *func_name;
  const char *kernel_file;
};)";
  AddLine(content);
}

void KernelRegSourceFileGenerator::GenCommonFuncs() {
  AddLine(R"(BinaryBuffer ReadBinaryFileToBuffer(const std::string &file_path) {
  BinaryBuffer result;
  std::ifstream file(file_path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return result;
  }
  std::streamsize file_size = file.tellg();
  if (file_size <= 0) {
    return result;
  }
  result.size = static_cast<size_t>(file_size);
  result.data = std::make_unique<uint8_t[]>(result.size);
  file.seekg(0, std::ios::beg);
  file.read(reinterpret_cast<char *>(result.data.get()), result.size);
  if (!file.good()) {
    file.close();
    result.data.reset();
    result.size = 0;
  }
  return result;
})");
  AddLine(R"(
aclError GenerateJsonFile(const AicpuRegisterInfo &register_info, std::string &json_path) {
  using namespace std::chrono;
  int64_t cur_timestamp = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
  json_path = "/tmp/temp_ops_info_" + std::to_string(cur_timestamp) + ".json";)");
  AddLine("  std::string json_data_format = R\"(");
  AddLine(R"({
    "%s":{
        "opInfo":{
            "opKernelLib":"%s",
            "kernelSo":"%s",
            "functionName":"%s"
        }
    }
})");
  AddLine(")\";");
  AddLine(R"(char json_data[kMaxJsonFileLen];
  std::string op_kernel_lib = register_info.op_kernel_lib;
  std::string so_name = register_info.so_name;
  std::string kernel_name = register_info.kernel_name;
  std::string op_type = register_info.op_type;
  auto ret = snprintf_s(json_data, kMaxJsonFileLen, kMaxJsonFileLen - 1U, json_data_format.c_str(),
                        register_info.op_type, register_info.op_kernel_lib, register_info.so_name, register_info.kernel_name);
  OM2_CHK_TRUE(ret >= 0);
  std::ofstream ofs(json_path.c_str(), std::ios::trunc);
  OM2_CHK_TRUE(ofs);
  ofs << json_data;
  return ACL_SUCCESS;
})");
}

void KernelRegSourceFileGenerator::GenKernelRegFuncsImpl() {
  std::string content = R"(void AssembleAicpuLoadOptions(aclrtBinaryLoadOptions &load_options, int32_t cpu_kernel_mode) {
  aclrtBinaryLoadOption option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.type = ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
  option.value.cpuKernelMode = cpu_kernel_mode;
}

aclError RegisterAicoreKernel(aclrtBinHandle &bin_handle, aclrtFuncHandle &func_handle, const AicoreRegisterInfo &register_info, std::unordered_map<std::string, BinDataInfo> &bin_info_map) {
  auto &bin_info = bin_info_map[register_info.file];
  aclrtBinaryLoadOptions load_options;
  aclrtBinaryLoadOption option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  option.value.magic = register_info.magic;
  OM2_CHK_STATUS(aclrtBinaryLoadFromData(bin_info.data, bin_info.size, &load_options, &bin_handle));
  OM2_CHK_STATUS(aclrtBinaryGetFunction(bin_handle, register_info.kernel_name, &func_handle));
  return ACL_SUCCESS;
}

aclError RegisterAicpuKernel(aclrtBinHandle &bin_handle, aclrtFuncHandle &func_handle, const AicpuRegisterInfo &register_info) {
  std::string json_path;
  OM2_CHK_TRUE(GenerateJsonFile(register_info, json_path));
  OM2_MAKE_GUARD(json_guard, [&json_path]() {
    (void)std::remove(json_path.c_str());
  });
  OM2_CHK_TRUE(!json_path.empty());
  aclrtBinaryLoadOptions load_options;
  AssembleAicpuLoadOptions(load_options, 0);
  OM2_CHK_STATUS(aclrtBinaryLoadFromFile(json_path.c_str(), &load_options, &bin_handle));
  return ACL_SUCCESS;
}

aclError RegisterCustAicpuKernel(aclrtBinHandle &bin_handle, aclrtFuncHandle &func_handle, const CustAicpuRegisterInfo &register_info) {
  const auto &kernel_buf = ReadBinaryFileToBuffer(register_info.kernel_file);
  OM2_CHK_TRUE((kernel_buf.size > 0) && (kernel_buf.data != nullptr));
  aclrtBinaryLoadOptions load_options;
  AssembleAicpuLoadOptions(load_options, 2);
  OM2_CHK_STATUS(aclrtBinaryLoadFromData(kernel_buf.data.get(), kernel_buf.size, &load_options, &bin_handle));
  OM2_CHK_STATUS(aclrtRegisterCpuFunc(bin_handle, register_info.func_name, register_info.kernel_name, &func_handle));
  return ACL_SUCCESS;
})";
  AddLine(content);
}

void KernelRegSourceFileGenerator::GenRegisterKernelsImpl() {
  AddLine("aclError Om2Model::RegisterKernels() {");
  code_printer_->AppendTaskCodeLine(GeneratedFileIndex::kKernelRegistryFile, TaskCodeSectionIndex::kBinRegister);
  AddLine("  return ACL_SUCCESS;");
  AddLine("}");
}

REGISTER_FILE_CODE_GENERATOR(kKernelRegistryFile, KernelRegSourceFileGenerator);
} // namespace ge