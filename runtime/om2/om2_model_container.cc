/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <regex>
#include "runtime/om2_model_container.h"
#include "common/helper/om2/om2_utils.h"
#include "common/helper/om2/zip_archive.h"
#include "graph/utils/type_utils.h"
#include "mmpa/mmpa_api.h"
#include "common/compile_profiling/ge_call_wrapper.h"
#include "common/checker.h"

namespace gert {
namespace {
std::pair<std::string, std::string> ExtractParentDirAndFileName(const std::string &abs_path) {
  if (abs_path.empty()) {
    return {"", ""};
  }
  size_t last_slash = abs_path.find_last_of('/');
  if (last_slash == std::string::npos) {
    return {"", abs_path};
  }
  if (last_slash == 0) {
    return {"/", abs_path.substr(1)};
  }
  return {abs_path.substr(0, last_slash + 1), abs_path.substr(last_slash + 1)};
}

bool IsFileNameEndsWith(const std::string &file_name, const std::string &ext) {
  return file_name.size() >= ext.size() && file_name.compare(file_name.size() - ext.size(), ext.size(), ext) == 0;
}

int32_t GetModelId(const std::string &path) {
  static const std::regex pattern(R"((?:^|/)data/model_(\d+)(?:/|$))");
  std::smatch match;
  if (std::regex_search(path, match, pattern)) {
    return std::stoi(match[1].str());
  }
  return -1;
}

template <typename T>
ge::Status GetModelJsonValue(const std::string &key, T &out, const ge::JsonFile &json_file) {
  GE_ASSERT_TRUE(json_file.IsValid());
  GE_ASSERT_TRUE(json_file.Get(key, out));
  return ge::SUCCESS;
}

ge::Status SetTensorDesc(ge::JsonFile::json &tensor_array_json, std::vector<ge::TensorDesc> &tensor_desc_array,
                         const bool new_model_desc = false) {
  for (ge::JsonFile::json &tensor : tensor_array_json) {
    ge::JsonFile tensor_obj{tensor};
    ge::TensorDesc tensor_desc;
    std::string name;
    GE_ASSERT_TRUE(tensor_obj.Get("name", name));
    tensor_desc.SetName(name.c_str());
    std::string data_type;
    GE_ASSERT_TRUE(tensor_obj.Get("data_type", data_type));
    tensor_desc.SetDataType(ge::TypeUtils::SerialStringToDataType(data_type));
    std::string format;
    GE_ASSERT_TRUE(tensor_obj.Get("format", format));
    tensor_desc.SetFormat(ge::TypeUtils::SerialStringToFormat(format));
    int64_t size;
    GE_ASSERT_TRUE(tensor_obj.Get("size", size));
    tensor_desc.SetSize(size);
    std::string shape_key = new_model_desc ? "shape_v2" : "shape";
    std::vector<int64_t> shape_dims;
    GE_ASSERT_TRUE(tensor_obj.Get(shape_key, shape_dims));
    const ge::Shape ge_shape(shape_dims);
    tensor_desc.SetShape(ge_shape);
    std::vector<std::pair<int64_t, int64_t>> shape_range;
    GE_ASSERT_TRUE(tensor_obj.Get("shape_range", shape_range));
    tensor_desc.SetShapeRange(shape_range);
    tensor_desc_array.emplace_back(tensor_desc);
  }
  return ge::SUCCESS;
}
}  // namespace
ge::Status Om2ModelContainer::ParseModel(ge::ModelData &model_data) {
  if (!model_info_list_.empty()) {
    model_info_list_.clear();
  }
  std::string ws_dir;
  GE_ASSERT_SUCCESS(ge::Om2Utils::CreateOm2WorkspaceDir(ws_dir, ""));
  ws_dir_ = ws_dir;
  ge::RAIIZipArchive archive(static_cast<uint8_t *>(model_data.model_data), model_data.model_len);
  GE_ASSERT_TRUE(archive.IsGood());
  const auto file_names = archive.ListFiles();

  int32_t model_count = 0;
  // 先解压manifest.json获取model数量，后续再解压其他文件
  for (const auto &file_name : file_names) {
    if (IsFileNameEndsWith(file_name, "manifest.json")) {
      size_t buff_size = 0UL;
      auto buff_data = archive.ExtractToMem(file_name, buff_size);
      GE_ASSERT_TRUE(buff_data != nullptr && buff_size != 0U);
      manifest_json_ = ge::JsonFile(buff_data.get(), buff_size);
      GE_ASSERT_TRUE(manifest_json_.IsValid());
      GE_ASSERT_SUCCESS(GetModelJsonValue("model_num", model_count, manifest_json_));
      GE_ASSERT_TRUE(model_count > 0);
      continue;
    }
  }
  model_info_list_.resize(model_count);

  GELOGI("Extracting files from om2, containing %d models", model_count);
  for (const auto &file_name : file_names) {
    if (IsFileNameEndsWith(file_name, "manifest.json")) {
      continue;
    }
    if (file_name.find("constant_") != std::string::npos) {
      size_t buff_size = 0UL;
      auto buff_data = archive.ExtractToMem(file_name, buff_size);
      GE_ASSERT_TRUE(buff_data != nullptr && buff_size != 0U);
      weight_buf_ = std::move(buff_data);
      continue;
    }
    if (IsFileNameEndsWith(file_name, ".o")) {
      size_t buff_size = 0UL;
      auto buff_data = archive.ExtractToMem(file_name, buff_size);
      GE_ASSERT_TRUE(buff_data != nullptr && buff_size != 0U);
      auto file_info = ExtractParentDirAndFileName(ws_dir_ + file_name);
      kernel_bin_info_.push_back({file_info.second, std::move(buff_data), buff_size});
      continue;
    }
    if (IsFileNameEndsWith(file_name, "constants_config.json")) {
      size_t buff_size = 0UL;
      auto buff_data = archive.ExtractToMem(file_name, buff_size);
      GE_ASSERT_TRUE(buff_data != nullptr && buff_size != 0U);
      constants_config_json_ = ge::JsonFile(buff_data.get(), buff_size);
      GE_ASSERT_TRUE(constants_config_json_.IsValid());
      continue;
    }
    if (IsFileNameEndsWith(file_name, "model_meta.json")) {
      auto model_id = GetModelId(file_name);
      if (model_id == -1) {
        continue;
      }
      GE_ASSERT_TRUE(static_cast<size_t>(model_id) < model_info_list_.size());
      size_t buff_size = 0UL;
      auto buff_data = archive.ExtractToMem(file_name, buff_size);
      GE_ASSERT_TRUE(buff_data != nullptr && buff_size != 0U);
      model_info_list_[model_id].model_meta_json = ge::JsonFile(buff_data.get(), buff_size);
      GE_ASSERT_TRUE(model_info_list_[model_id].model_meta_json.IsValid());
      continue;
    }
    GE_ASSERT_TRUE(archive.ExtractToFile(file_name, ws_dir_));
    auto model_id = GetModelId(file_name);
    if (model_id == -1) {
      continue;
    }
    GE_ASSERT_TRUE(static_cast<size_t>(model_id) < model_info_list_.size());
    auto &run_model_info = model_info_list_[model_id];
    if (IsFileNameEndsWith(file_name, ".cpp")) {
      run_model_info.source_code_files.push_back(ws_dir_ + file_name);
    } else if (IsFileNameEndsWith(file_name, ".so")) {  // TODO: 要考虑aicpu二进制是so的情况
      run_model_info.so_file = ws_dir_ + file_name;
    }
  }
  // 如果仅包含cpp文件，则重新编译so
  for (auto &run_model_info : model_info_list_) {
    if (run_model_info.so_file.empty() && !run_model_info.source_code_files.empty()) {
      GELOGI("Om2 compiled so not found, starting to recompile.");
      auto file_info = ExtractParentDirAndFileName(ws_dir_ + run_model_info.source_code_files[0]);
      std::string model_name;
      GetModelJsonValue("name", model_name, run_model_info.model_meta_json);
      run_model_info.so_file = ws_dir_ + file_info.first + "/lib" + model_name + "_om2.so";
      GE_ASSERT_SUCCESS(
          ge::Om2Utils::CompileGeneratedCppToSo(run_model_info.source_code_files, run_model_info.so_file));
    }
  }
  return ge::SUCCESS;
}

ge::Status Om2ModelContainer::LoadSharedObject() {
  for (size_t i = 0U; i < model_info_list_.size(); ++i) {
    auto &run_model_info = model_info_list_[i];
    GELOGI("Begin loading so file %s for model %zu", run_model_info.so_file.c_str(), i);
    GE_ASSERT_TRUE(!run_model_info.so_file.empty());
    constexpr uint32_t open_flag = static_cast<uint32_t>(MMPA_RTLD_NOW) | static_cast<uint32_t>(MMPA_RTLD_GLOBAL);
    run_model_info.so_handle = mmDlopen(run_model_info.so_file.c_str(), static_cast<int32_t>(open_flag));
    if (run_model_info.so_handle == nullptr) {
      const char_t *error = mmDlerror();
      error = (error == nullptr) ? "" : error;
      GELOGE(ge::FAILED, "[Invoke][DlOpen] ge::FAILED. path = %s, error = %s", run_model_info.so_file.c_str(), error);
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

ge::Status Om2ModelContainer::ResolveSymbols() {
  for (auto &run_model_info : model_info_list_) {
    GE_ASSERT_TRUE(run_model_info.so_handle != nullptr);
    run_model_info.create_func = reinterpret_cast<CreateFunc>(mmDlsym(run_model_info.so_handle, "Om2ModelCreate"));
    GE_ASSERT_NOTNULL(run_model_info.create_func);
    run_model_info.destroy_func = reinterpret_cast<DestroyFunc>(mmDlsym(run_model_info.so_handle, "Om2ModelDestroy"));
    GE_ASSERT_NOTNULL(run_model_info.destroy_func);
    run_model_info.run_func = reinterpret_cast<RunFunc>(mmDlsym(run_model_info.so_handle, "Om2ModelRun"));
    GE_ASSERT_NOTNULL(run_model_info.run_func);
    run_model_info.run_async_func =
        reinterpret_cast<RunAsyncFunc>(mmDlsym(run_model_info.so_handle, "Om2ModelRunAsync"));
    GE_ASSERT_NOTNULL(run_model_info.run_async_func);
  }
  return ge::SUCCESS;
}

ge::graphStatus Om2ModelContainer::CreateModel() {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  std::vector<const char *> bin_files(kernel_bin_info_.size());
  std::vector<const void *> bin_data(kernel_bin_info_.size());
  std::vector<size_t> bin_sizes(kernel_bin_info_.size());
  for (auto i = 0U; i < kernel_bin_info_.size(); ++i) {
    bin_files[i] = kernel_bin_info_[i].file.c_str();
    bin_data[i] = kernel_bin_info_[i].data.get();
    bin_sizes[i] = kernel_bin_info_[i].data_size;
  }
  GE_ASSERT_SUCCESS(run_model_info.create_func(&run_model_info.model_handle, bin_files.data(), bin_data.data(),
                                               bin_sizes.data(), bin_data.size(), weight_buf_.get()));
  weight_buf_.release();
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Om2ModelContainer::Run(std::vector<gert::Tensor *> &inputs, std::vector<gert::Tensor *> &outputs) {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  GE_ASSERT_NOTNULL(run_model_info.run_func);
  GE_ASSERT_NOTNULL(run_model_info.model_handle);
  GE_ASSERT_SUCCESS(run_model_info.run_func(&run_model_info.model_handle, inputs.size(),
                                            inputs.data(), outputs.size(), outputs.data()));
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Om2ModelContainer::RunAsync(void *const stream, std::vector<gert::Tensor *> &inputs,
                                            std::vector<gert::Tensor *> &outputs) {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  GE_ASSERT_NOTNULL(run_model_info.run_async_func);
  GE_ASSERT_NOTNULL(run_model_info.model_handle);
  GE_ASSERT_SUCCESS(run_model_info.run_async_func(&run_model_info.model_handle, stream, inputs.size(),
                                                  inputs.data(), outputs.size(), outputs.data()));
  return ge::GRAPH_SUCCESS;
}

Om2ModelContainer::~Om2ModelContainer() {
  for (auto &run_model_info : model_info_list_) {
    if (run_model_info.destroy_func != nullptr && run_model_info.model_handle != nullptr) {
      const auto destroy_ret = run_model_info.destroy_func(&run_model_info.model_handle);
      if (destroy_ret != ge::GRAPH_SUCCESS) {
        GELOGI("Releasing resources failed, so file: %s", run_model_info.so_file.c_str());
      }
    } else {
      GELOGI("Destroy func not found or model not created, so file: %s", run_model_info.so_file.c_str());
    }
    if (run_model_info.so_handle == nullptr) {
      GELOGD("So handle not found, skipping unloading so file %s", run_model_info.so_file.c_str());
      continue;
    }
    const int32_t ret = mmDlclose(run_model_info.so_handle);
    if (ret != 0) {
      const char_t *error = mmDlerror();
      error = (error == nullptr) ? "" : error;
      GELOGI("[Invoke][Dlclose] failed. path = %s, error = %s", run_model_info.so_file.c_str(), error);
    }
  }
  if (mmAccess2(ws_dir_.c_str(), M_F_OK) == EN_OK) {
    ge::Om2Utils::RmOm2WorkspaceDir(ws_dir_);
  }
}

ge::Status Om2ModelContainer::GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info,
                                                  int32_t &dynamic_type) const {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  GE_ASSERT_SUCCESS(GetModelJsonValue("dynamic_batch_info", dynamic_batch_info, run_model_info.model_meta_json));
  return GetModelJsonValue("dynamic_type", dynamic_type, run_model_info.model_meta_json);
}

ge::Status Om2ModelContainer::GetModelAttrs(std::vector<std::string> &dynamic_output_shape) const {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  return GetModelJsonValue("dynamic_output_shape", dynamic_output_shape, run_model_info.model_meta_json);
}

ge::Status Om2ModelContainer::GetModelDescInfo(std::vector<ge::TensorDesc> &input_desc,
                                               std::vector<ge::TensorDesc> &output_desc,
                                               const bool new_model_desc) const {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  const ge::JsonFile &json_file = run_model_info.model_meta_json;
  GE_ASSERT_TRUE(json_file.IsValid());
  ge::JsonFile::json inputs;
  GE_ASSERT_TRUE(json_file.Get("inputs", inputs));
  GE_ASSERT_SUCCESS(SetTensorDesc(inputs, input_desc, new_model_desc));
  ge::JsonFile::json outputs;
  GE_ASSERT_TRUE(json_file.Get("outputs", outputs));
  GE_ASSERT_SUCCESS(SetTensorDesc(outputs, output_desc));
  return ge::SUCCESS;
}

ge::Status Om2ModelContainer::GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order) const {
  // only support static model for now, containing only one model
  GE_ASSERT_TRUE(!model_info_list_.empty());
  auto &run_model_info = model_info_list_[0];
  return GetModelJsonValue("user_designate_shape_order", user_designate_shape_order,
                           run_model_info.model_meta_json);
}
}  // namespace gert