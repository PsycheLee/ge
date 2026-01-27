/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "resources_source_file_generator.h"
#include "graph/ge_context.h"
#include "graph/debug/ge_attr_define.h"


namespace ge {
namespace {

Status GetStreamFlags(const GeModelPtr &ge_model, std::vector<std::string> &stream_flags_list) {
  auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  std::vector<int64_t> huge_stream_list;
  (void)AttrUtils::GetListInt(ge_model, ATTR_MODEL_HUGE_STREAM_LIST, huge_stream_list);
  const std::set<int64_t> huge_streams(huge_stream_list.begin(), huge_stream_list.end());
  for (uint32_t i = 0U; i < stream_flags_list.size(); ++i) {
    stream_flags_list[i] = "ACL_STREAM_PERSISTENT";
    if (huge_streams.count(static_cast<int64_t>(i)) > 0) {
      GELOGI("Stream %u is huge stream.", i);
      stream_flags_list[i] += " | ACL_STREAM_HUGE";
    }
  }
  return ge::GRAPH_SUCCESS;
}
}

void ResourcesSourceFileGenerator::AddLine(const std::string &content) {
  code_printer_->AddLine(GeneratedFileIndex::kResourcesFile, content);
}

void ResourcesSourceFileGenerator::GenHeader() {
  std::string content = "#include \"" + code_printer_->GetFileName(GeneratedFileIndex::kInterfaceHeaderFile) +
                        "\"\n\n";
  AddLine(content);
}

Status ResourcesSourceFileGenerator::GenBody() {
  AddLine("namespace om2 {");
  GenOm2ModelConstructor();
  GenOm2ModelDestructor();
  GE_ASSERT_SUCCESS(GenInitResourcesImpl());
  GenReleaseResourcesImpl();
  AddLine("} // namespace om2");
  return SUCCESS;
}

void ResourcesSourceFileGenerator::GenOm2ModelConstructor() {
  AddLine(R"(Om2Model::Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void *host_weight_mem_ptr)
  : host_weight_mem_ptr_(host_weight_mem_ptr) {
  for (size_t i = 0; i < bin_num; ++i) {
    bin_info_map_[std::string(bin_files[i])] = BinDataInfo{bin_data[i], bin_size[i]};
  })");
  if (context_->runtime_param.kernel_bin_num > 0U) {
    AddLine("  bin_handles_.resize(" + std::to_string(context_->runtime_param.kernel_bin_num) + ");");
    AddLine("  func_handles_.resize(" + std::to_string(context_->runtime_param.kernel_bin_num) + ");");
  }
  if (context_->runtime_param.stream_num > 0U) {
    AddLine("  stream_list_.resize(" + std::to_string(context_->runtime_param.stream_num) + ");");
  }
  if (context_->runtime_param.notify_num > 0U) {
    AddLine("  notify_list_.resize(" + std::to_string(context_->runtime_param.notify_num) + ");");
  }
  if (context_->runtime_param.event_num > 0U) {
    AddLine("  event_list_.resize(" + std::to_string(context_->runtime_param.event_num) + ");");
  }
  if (context_->runtime_param.label_num > 0U) {
    AddLine("  label_list_.resize(" + std::to_string(context_->runtime_param.label_num) + ");");
  }
  AddLine("}");
}

void ResourcesSourceFileGenerator::GenOm2ModelDestructor() {
  std::string content = R"(Om2Model::~Om2Model() {
  (void)ReleaseResources();
})";
  AddLine(content);
}

Status ResourcesSourceFileGenerator::GenInitResourcesImpl() {
  auto model_task_def = context_->ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);

  AddLine(R"(aclError Om2Model::InitResources() {
  // 1. 创建 model
  OM2_CHK_STATUS(aclmdlRIBuildBegin(&model_handle_, 0));

  // 2. 申请内存
  OM2_CHK_STATUS(aclrtMallocAlign32(&total_dev_mem_ptr_, )" +
                        std::to_string(model_task_def->memory_size()) + R"(, ACL_MEM_MALLOC_HUGE_FIRST));
  OM2_CHK_STATUS(aclrtMallocAlign32(&total_weight_mem_ptr_, )" +
                        std::to_string(model_task_def->weight_size()) + R"(, ACL_MEM_MALLOC_HUGE_FIRST));

  // 3. 下沉权重
  OM2_CHK_STATUS(aclrtMemcpy(total_weight_mem_ptr_, )" +
                        std::to_string(model_task_def->weight_size()) + R"(, host_weight_mem_ptr_, )" +
                        std::to_string(model_task_def->weight_size()) + R"(, ACL_MEMCPY_HOST_TO_DEVICE));
)");
  AddLine("  // 4. 创建其他资源");
  if (context_->runtime_param.stream_num > 0U) {
    AddLine("  // 创建下沉Stream并绑定模型");
    std::vector<std::string> stream_flags_list(context_->runtime_param.stream_num);
    GE_ASSERT_SUCCESS(GetStreamFlags(context_->ge_model, stream_flags_list));
    std::stringstream create_and_bind_stream_content;
    for (uint32_t i = 0U; i < context_->runtime_param.stream_num; ++i) {
      const std::string &flag_var_name = "stream" + std::to_string(i) + "_flag";
      create_and_bind_stream_content << "  uint32_t " << flag_var_name << " = " << stream_flags_list[i] << ";"
                                     << std::endl;
      create_and_bind_stream_content << "  OM2_CHK_STATUS(aclrtCreateStreamWithConfig(&stream_list_[" << i
                                     << "], 0, " << flag_var_name << "));" << std::endl;
      create_and_bind_stream_content << "  OM2_CHK_STATUS(aclmdlRIBindStream(model_handle_, stream_list_[" << i
                                     << "], ACL_MODEL_STREAM_FLAG_HEAD));" << std::endl;
    }
    AddLine(create_and_bind_stream_content.str());
    AddLine("  is_stream_list_bind_ = true;");
  }
  if (context_->runtime_param.notify_num > 0U) {
    AddLine("  // 创建Notify");
    AddLine("  for (size_t i = 0; i < " + std::to_string(context_->runtime_param.notify_num) + "; ++i) {");
    AddLine("    OM2_CHK_STATUS(aclrtCreateNotify(&notify_list_[i], ACL_NOTIFY_DEVICE_USE_ONLY));");
    AddLine("  }");
  }
  if (context_->runtime_param.event_num > 0U) {
    AddLine("  // 创建Event");
    AddLine("  for (size_t i = 0; i < " + std::to_string(context_->runtime_param.event_num) + "; ++i) {");
    AddLine("    OM2_CHK_STATUS(aclrtCreateEventWithFlag(&event_list_[i], ACL_EVENT_SYNC));");
    AddLine("  }");
  }
  if (context_->runtime_param.label_num > 0U) {
    AddLine("  // 创建Label");
    AddLine("  for (size_t i = 0; i < " + std::to_string(context_->runtime_param.label_num) + "; ++i) {");
    AddLine("    OM2_CHK_STATUS(aclrtCreateLabel(&label_list_[i]));");
    AddLine("  }");
    AddLine("  OM2_CHK_STATUS(aclrtCreateLabelList(label_list_.data(), label_list_.size(), &aclrt_label_list_));");
  }
  AddLine("  return ACL_SUCCESS;");
  AddLine("}");
  return SUCCESS;
}

void ResourcesSourceFileGenerator::GenReleaseResourcesImpl() {
  AddLine("aclError Om2Model::ReleaseResources() {");
  if (context_->runtime_param.label_num > 0U) {
    AddLine(R"(
  for (auto label : label_list_) {
    if (label != nullptr) {
      OM2_CHK_STATUS(aclrtDestroyLabel(label));
    }
  }
  OM2_CHK_STATUS(aclrtDestroyLabelList(aclrt_label_list_));)");
  }
  if (context_->runtime_param.event_num > 0U) {
    AddLine(R"(
  for (auto event : event_list_) {
    OM2_CHK_STATUS(aclrtDestroyEvent(event));
  })");
  }
  if (context_->runtime_param.notify_num > 0U) {
    AddLine(R"(
  for (auto notify : notify_list_) {
    OM2_CHK_STATUS(aclrtDestroyNotify(notify));
  })");
  }
  if (context_->runtime_param.stream_num > 0U) {
    AddLine(R"(
  if (is_stream_list_bind_) {
    for (auto stream : stream_list_) {
      OM2_CHK_STATUS(aclmdlRIUnbindStream(model_handle_, stream));
    }
  }
  for (auto stream : stream_list_) {
    OM2_CHK_STATUS(aclrtDestroyStream(stream));
  })");
  }
  if (context_->runtime_param.kernel_bin_num > 0U) {
    AddLine(R"(
  for (auto bin_handle : bin_handles_) {
    OM2_CHK_STATUS(aclrtBinaryUnLoad(bin_handle));
  })");
  }
  AddLine(R"(
  OM2_CHK_STATUS(aclmdlRIDestroy(model_handle_));
  OM2_CHK_STATUS(aclrtFree(total_dev_mem_ptr_));
  OM2_CHK_STATUS(aclrtFree(total_weight_mem_ptr_));
  OM2_CHK_STATUS(aclrtFreeHost(host_weight_mem_ptr_));
  return ACL_SUCCESS;
})");
}

REGISTER_FILE_CODE_GENERATOR(kResourcesFile, ResourcesSourceFileGenerator);
} // namespace ge