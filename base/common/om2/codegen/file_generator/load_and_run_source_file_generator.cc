/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "load_and_run_source_file_generator.h"

namespace ge {
void LoadAndRunSourceFileGenerator::AddLine(const std::string &content) {
  code_printer_->AddLine(GeneratedFileIndex::kLoadingAndRunningFile, content);
}

void LoadAndRunSourceFileGenerator::GenHeader() {
  std::string content = "#include \"" + code_printer_->GetFileName(GeneratedFileIndex::kInterfaceHeaderFile) + "\"\n\n";
  AddLine(content);
}

Status LoadAndRunSourceFileGenerator::GenBody() {
  AddLine("namespace om2 {");
  AddLine("namespace {");
  GenConsts();
  GenCommonFuncs();
  AddLine("} // namespace");
  GenLoadImpl();
  GE_ASSERT_SUCCESS(GenRunImpl());
  AddLine("} // namespace om2");
  GenCTypeApiImpl();
  return SUCCESS;
}

Status LoadAndRunSourceFileGenerator::GenTaskCode() {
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
  std::unordered_set<ModelTaskType> model_task_types;
  std::unordered_map<int64_t, std::string> data_offset_to_varname;
  std::unordered_map<int64_t, std::string> weight_offset_to_varname;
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
    if (model_task_types.find(task_type) == model_task_types.end()) {
      GE_ASSERT_SUCCESS(task_code_generator->GenDistributionImplCode(*code_printer_));
      model_task_types.insert(task_type);
    }
    if (op_index == kInvalidOpIndex) {
      GE_ASSERT_SUCCESS(task_code_generator->GenTaskDistributionCode(*code_printer_, nullptr, *task_def,
                                                                     data_offset_to_varname, weight_offset_to_varname,
                                                                     context_->func_handle_indices));
    } else {
      const OpDescPtr op_desc = op_list.at(op_index);
      GE_ASSERT_SUCCESS(task_code_generator->GenTaskDistributionCode(*code_printer_, op_desc, *task_def,
                                                                     data_offset_to_varname, weight_offset_to_varname,
                                                                     context_->func_handle_indices));
    }
  }
  return SUCCESS;
}

void LoadAndRunSourceFileGenerator::GenConsts() {
  AddLine("constexpr const size_t max_launch_cfg_num = 8UL;");
}

void LoadAndRunSourceFileGenerator::GenCommonFuncs() {
  code_printer_->AppendTaskCodeLine(GeneratedFileIndex::kLoadingAndRunningFile,
                                    TaskCodeSectionIndex::kDistributionImpl);
}

void LoadAndRunSourceFileGenerator::GenLoadImpl() {
  AddLine("aclError Om2Model::Load() {");
  code_printer_->AppendTaskCodeLine(GeneratedFileIndex::kLoadingAndRunningFile, TaskCodeSectionIndex::kModelConst);
  code_printer_->AppendTaskCodeLine(GeneratedFileIndex::kLoadingAndRunningFile,
                                    TaskCodeSectionIndex::kTaskDistribution);
  AddLine("  OM2_CHK_STATUS(aclmdlRIBuildEnd(model_handle_, nullptr));");
  AddLine("  return ACL_SUCCESS;");
  AddLine("}");
}

Status LoadAndRunSourceFileGenerator::GenRunImpl() {
  std::stringstream input_memcpy_tensor_data_content;
  std::stringstream output_memcpy_tensor_data_content;
  std::stringstream input_memcpy_tensor_data_async_content;
  std::stringstream output_memcpy_tensor_data_async_content;
  auto compute_graph = context_->ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  uint32_t input_data_index = 0U;
  uint32_t output_data_index = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (OpTypeUtils::IsDataNode(op_desc->GetType())) {
      uint32_t tmp_index = input_data_index;
      if (AttrUtils::GetInt(op_desc, ATTR_NAME_INDEX, tmp_index)) {
        GELOGD("Get new index %u, old %u", tmp_index, input_data_index);
      }
      auto output_offsets = op_desc->GetOutputOffset();
      GE_ASSERT_TRUE(!output_offsets.empty());
      const auto &addr_var_name = "dev_input" + std::to_string(input_data_index) + "_ptr";
      input_memcpy_tensor_data_content << "  auto " << addr_var_name << " = GET_TENSOR_ADDR(total_dev_mem_ptr_, "
                                       << output_offsets[0] << ");" << std::endl;
      input_memcpy_tensor_data_content << "  OM2_CHK_STATUS(ge::GeOm2Utils::MemcpyTensorData(input_data[" << tmp_index
                                       << "], " << addr_var_name << "));" << std::endl;
      input_memcpy_tensor_data_async_content << "  auto " << addr_var_name << " = GET_TENSOR_ADDR(total_dev_mem_ptr_, "
                                             << output_offsets[0] << ");" << std::endl;
      input_memcpy_tensor_data_async_content << "  OM2_CHK_STATUS(ge::GeOm2Utils::MemcpyTensorDataAsync(input_data["
                                             << tmp_index << "], " << addr_var_name << ", exe_stream));" << std::endl;
      input_data_index++;
    } else if (OpTypeUtils::IsGraphOutputNode(op_desc->GetType())) {  // 当前考虑静态，模型中只有一个NETOUTPUT
      auto input_offsets = op_desc->GetInputOffset();
      for (size_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
        const GeTensorDescPtr tensor_desc = op_desc->MutableInputDesc(static_cast<uint32_t>(i));
        GE_IF_BOOL_EXEC(tensor_desc == nullptr,
                        GELOGD("Op: %s, Index: %zu, has no input", op_desc->GetName().c_str(), i);
                        continue);
        GELOGE(0, "[XZK_0110]data_offset: %ld", input_offsets[i]);
        const auto &addr_var_name = "dev_output" + std::to_string(output_data_index) + "_ptr";
        output_memcpy_tensor_data_content << "  auto " << addr_var_name << " = GET_TENSOR_ADDR(total_dev_mem_ptr_, "
                                          << input_offsets[i] << ");" << std::endl;
        output_memcpy_tensor_data_content << "  OM2_CHK_STATUS(ge::GeOm2Utils::MemcpyTensorData(output_data["
                                          << output_data_index << "], " << addr_var_name << ", true));" << std::endl;
        output_memcpy_tensor_data_async_content
            << "  auto " << addr_var_name << " = GET_TENSOR_ADDR(total_dev_mem_ptr_, " << input_offsets[i] << ");"
            << std::endl;
        output_memcpy_tensor_data_async_content << "  OM2_CHK_STATUS(ge::GeOm2Utils::MemcpyTensorDataAsync(output_data["
                                                << output_data_index << "], " << addr_var_name
                                                << ", exe_stream, true));" << std::endl;
        output_data_index++;
      }
    }
  }

  AddLine(R"(aclError Om2Model::RunAsync(
  aclrtStream &exe_stream,
  size_t input_count,
  void **input_data,
  size_t output_count,
  void **output_data) {
  if (input_count != om2::INPUT_NUM || output_count != om2::OUTPUT_NUM) {
    return ACL_ERROR_FAILURE;
  }
)" + input_memcpy_tensor_data_async_content.str() + R"(
  OM2_CHK_STATUS(aclmdlRIExecuteAsync(model_handle_, exe_stream));
)" + output_memcpy_tensor_data_async_content.str() + R"(
  return ACL_SUCCESS;
}

aclError Om2Model::Run(
  size_t input_count,
  void **input_data,
  size_t output_count,
  void **output_data) {
  if (input_count != om2::INPUT_NUM || output_count != om2::OUTPUT_NUM) {
    return ACL_ERROR_FAILURE;
  }
)" + input_memcpy_tensor_data_content.str() + R"(
  // 2. model执行
  OM2_CHK_STATUS(aclmdlRIExecute(model_handle_, -1));
)" + output_memcpy_tensor_data_content.str() + R"(
  return ACL_SUCCESS;
}
)");
  return SUCCESS;
}

void LoadAndRunSourceFileGenerator::GenCTypeApiImpl() {
  std::string content =
      R"(aclError Om2ModelCreate(om2::Om2ModelHandle *model_handle, const char **bin_files, const void **bin_data, size_t *bin_size, int bin_num, void *host_weight_mem_ptr) {
  if (*model_handle != nullptr) {
    return ACL_ERROR_FAILURE;
  }
  auto *obj = new om2::Om2Model(bin_files, bin_data, bin_size, bin_num, host_weight_mem_ptr);
  if (obj == nullptr) {
    return ACL_ERROR_FAILURE;
  }
  auto ret = obj->InitResources();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  ret = obj->RegisterKernels();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  ret = obj->Load();
  if (ret != ACL_SUCCESS) {
    delete obj;
    return ret;
  }
  *model_handle = reinterpret_cast<om2::Om2ModelHandle>(obj);
  return ACL_SUCCESS;
}

aclError Om2ModelRunAsync(om2::Om2ModelHandle* model_handle, aclrtStream stream, int input_count, om2::GeTensorHandle *input_data, int output_count, om2::GeTensorHandle *output_data) {
  return static_cast<om2::Om2Model*>(*model_handle)->RunAsync(stream, input_count, input_data, output_count, output_data);
}

aclError Om2ModelRun(om2::Om2ModelHandle* model_handle, int input_count, om2::GeTensorHandle *input_data, int output_count, om2::GeTensorHandle *output_data) {
  return static_cast<om2::Om2Model*>(*model_handle)->Run(input_count, input_data, output_count, output_data);
}

aclError Om2ModelDestroy(om2::Om2ModelHandle* model_handle) {
  delete static_cast<om2::Om2Model*>(*model_handle);
  return ACL_SUCCESS;
})";
  AddLine(content);
}

REGISTER_FILE_CODE_GENERATOR(kLoadingAndRunningFile, LoadAndRunSourceFileGenerator);
}  // namespace ge