/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "framework/common/helper/om2_package_helper.h"
#include "framework/common/helper/model_save_helper_factory.h"
#include "common/ge_common/ge_types.h"
#include "common/ge_common/string_util.h"
#include "common/helper/om2/zip_archive.h"
#include "common/helper/om2/om2_package_contants.h"
#include "common/helper/om2/json_file.h"
#include "common/om2/codegen/om2_codegen.h"
#include "debug/ge_attr_define.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/type_utils.h"
#include "common/helper/om2/om2_utils.h"

namespace ge {
namespace {
constexpr auto kAttrKernelName = "_kernelname";
}  // namespace
Status Om2PackageHelper::SaveToOmRootModel(const GeRootModelPtr &ge_root_model, const std::string &output_file,
                                           ModelBufferData &model, const bool is_unknown_shape) {
  GE_ASSERT_NOTNULL(ge_root_model, "[OM2] ge_root_model is nullptr");
  GE_ASSERT_TRUE(!output_file.empty(), "[OM2] Empty path of output file is invalid");
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty(), "[OM2] No subgraphs found in ge_root_model");
  if (!is_unknown_shape) {
    auto &model_root = name_to_ge_model.begin()->second;
    return SaveToOmModel(model_root, output_file, model, ge_root_model);
  }

  // todo 动态 shape 场景暂时不支持
  GELOGE(FAILED, "[OM2] Unknown shape models are not supported for .om2 format conversion");
  REPORT_INNER_ERR_MSG("E19999", "[OM2] Unknown shape models are not supported for .om2 format conversion");
  return FAILED;
}

Status Om2PackageHelper::SaveToOmModel(const GeModelPtr &ge_model, const std::string &output_file,
                                       ModelBufferData &model, const GeRootModelPtr &ge_root_model) {
  (void)model;
  GE_ASSERT_NOTNULL(ge_model, "ge_model is nullptr");
  GE_ASSERT_TRUE(!output_file.empty(), "[OM2] Empty path of the output file is invalid");

  auto zip_writer = std::make_shared<ZipArchiveWriter>(output_file);
  GE_ASSERT_NOTNULL(zip_writer);
  GE_ASSERT_TRUE(zip_writer->IsGood());

  // 1. Codegen and shared library
  GE_ASSERT_SUCCESS(SaveCodegenArtifacts(zip_writer, ge_model, 0UL));
  // 2. Save constants/weights
  GE_ASSERT_SUCCESS(SaveConstants(zip_writer, ge_model, 0UL));
  // 3. Save TBE kernels
  GE_ASSERT_SUCCESS(SaveTbeKernels(zip_writer, ge_model));
  // 4. Save meta infos of the compiled model
  GE_ASSERT_SUCCESS(SaveModelInfo(zip_writer, ge_model, 0UL));
  // 5. Save archive manifest
  GE_ASSERT_SUCCESS(SaveManifest(zip_writer, ge_model, ge_root_model));

  // Complete packaging
  GE_ASSERT_TRUE(zip_writer->WriteEndOfFile());
  GELOGI("[OM2] Successfully created OM2 model");

  return SUCCESS;
}

void Om2PackageHelper::SetSaveMode(const bool val) {
  is_offline_ = val;
}

Status Om2PackageHelper::SaveConstants(std::shared_ptr<ZipArchiveWriter> &zip_writer, const GeModelPtr &ge_model,
                                       const size_t model_index) {
  GELOGI("[OM2] Begin to save model constants");
  if (ge_model->GetWeightSize() > 0) {
    const auto constant_file_name = FormatOm2Path("%s%s%zu", OM2_CONSTANTS_DIR, OM2_CONSTANTS_FILE_PREFIX, model_index);
    GE_ASSERT_TRUE(
        zip_writer->WriteBytes(constant_file_name, ge_model->GetWeightData(), ge_model->GetWeightSize(), false));
  }

  JsonFile json_file;
  json_file.Set("weight_size", ge_model->GetWeightSize());
  const std::string constants_json_str = json_file.Dump();
  const auto constants_config_path =
      FormatOm2Path(OM2_CONSTANTS_CONFIG_PATH_FORMAT, std::to_string(model_index).c_str());
  GE_ASSERT_TRUE(zip_writer->WriteBytes(constants_config_path, constants_json_str.data(), constants_json_str.size()));

  GELOGI("[OM2] Successfully saved model constants, total size = %zu bytes", ge_model->GetWeightSize());
  return SUCCESS;
}

Status Om2PackageHelper::SaveTbeKernels(std::shared_ptr<ZipArchiveWriter> &zip_writer, const GeModelPtr &ge_model) {
  GELOGI("[OM2] Begin to save TBE kernels");
  const auto &graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(graph);
  const auto &tbe_kernel_store = ge_model->GetTBEKernelStore();
  const auto kernel_bin_dir = FormatOm2Path(OM2_KERNELS_DIR_FORMAT, "npu_arch");
  // todo 这里可以直接解析tbe_kernel_store.Data(), 无需遍历节点
  std::unordered_set<std::string> added_kernels;
  for (const auto &node : graph->GetNodes(graph->GetGraphUnknownFlag())) {
    std::string kernel_name;
    (void)AttrUtils::GetStr(node->GetOpDesc(), kAttrKernelName, kernel_name);
    const auto node_name = node->GetName();
    auto kernel_bin = tbe_kernel_store.FindKernel(kernel_name);

    if ((kernel_bin != nullptr) && (added_kernels.count(kernel_name) == 0)) {
      GELOGD("[OM2] Save kernel for node [%s], kernel name is [%s]", node_name.c_str(), kernel_name.c_str());
      const auto entry_path = kernel_bin_dir + Om2Utils::GetKernelNameWithExtension(kernel_name);
      GE_ASSERT_TRUE(zip_writer->WriteBytes(entry_path, kernel_bin->GetBinData(), kernel_bin->GetBinDataSize(), false));
    }
  }
  GELOGI("[OM2] Successfully saved all TBE kernels");
  return SUCCESS;
}

Status Om2PackageHelper::SaveModelInfo(std::shared_ptr<ZipArchiveWriter> &zip_writer, const GeModelPtr &ge_model,
                                       const size_t model_index) {
  GELOGI("Begin to saved model manifest");
  const auto &graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(graph);
  uint32_t data_index = 0U;
  std::map<uint32_t, OpDescPtr> input_op_list;
  std::vector<OpDescPtr> output_op_list;
  const std::set<std::string> kDataOpTypes{DATA, AIPPDATA, ANN_DATA};

  for (const auto &node : graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (kDataOpTypes.count(op_desc->GetType())) {
      uint32_t tmp_index = data_index++;
      if (AttrUtils::GetInt(op_desc, ATTR_NAME_INDEX, tmp_index)) {
        GELOGD("Get new data index %u, old index is %u", tmp_index, data_index - 1U);
      }
      input_op_list[tmp_index] = op_desc;
      GELOGD("Find input node [%s], index [%u]", node->GetNamePtr(), tmp_index);
    } else if (op_desc->GetType() == NETOUTPUT) {
      output_op_list.push_back(op_desc);
      GELOGD("Find output node [%s]", node->GetNamePtr());
    }
  }

  auto fill_tensor_info = [](JsonFile &tensor_info, const ConstGeTensorDescPtr &tensor_desc) -> Status {
    tensor_info.Set("shape", tensor_desc->GetShape().GetDims())
        .Set("data_type", TypeUtils::DataTypeToSerialString(tensor_desc->GetDataType()))
        .Set("format", TypeUtils::FormatToSerialString(tensor_desc->GetFormat()));
    std::vector<std::pair<int64_t, int64_t>> range;
    if (tensor_desc->GetShapeRange(range) == SUCCESS) {
      tensor_info.Set("shape_range", range);
    }
    return SUCCESS;
  };

  JsonFile model_meta_info;
  auto input_json_array = JsonFile::json::array();

  for (const auto &[index, op_desc] : input_op_list) {
    const auto &tensor_desc = op_desc->GetInputDescPtr(0);
    GE_ASSERT_NOTNULL(tensor_desc);
    JsonFile input_info;
    input_info.Set("name", op_desc->GetName()).Set("index", index);
    GE_ASSERT_SUCCESS(fill_tensor_info(input_info, tensor_desc));
    input_json_array.push_back(input_info.Raw());
  }
  model_meta_info.Set("inputs", input_json_array);

  auto output_json_array = JsonFile::json::array();
  std::vector<std::string> out_node_name;
  (void)AttrUtils::GetListStr(ge_model, ATTR_MODEL_OUT_NODES_NAME, out_node_name);

  for (const auto &op_desc : output_op_list) {
    const auto out_size = op_desc->GetInputsSize();
    for (size_t i = 0UL; i < out_size; ++i) {
      JsonFile output_info;
      std::string output_name;
      const auto src_name = op_desc->GetSrcName();
      const auto src_index = op_desc->GetSrcIndex();
      if (out_size == out_node_name.size()) {
        const bool contains_colon = out_node_name[i].find(':') != std::string::npos;
        output_name = contains_colon ? out_node_name[i] : (out_node_name[i] + ":" + std::to_string(src_index[i]));
      } else {
        output_name =
            std::string("output_") + std::to_string(i) + "_" + src_name[i] + "_" + std::to_string(src_index[i]);
      }
      const auto &tensor_desc = op_desc->GetInputDescPtr(i);
      GE_ASSERT_NOTNULL(tensor_desc);
      // todo FORMAT_FRACTAL_Z 在 ModelIntroduction::CreateOutput 有个特殊处理？
      output_info.Set("name", output_name).Set("index", i);
      GE_ASSERT_SUCCESS(fill_tensor_info(output_info, tensor_desc));
      output_json_array.push_back(output_info.Raw());
    }
  }
  model_meta_info.Set("outputs", output_json_array);
  model_meta_info.Set("dynamic_output_shape", dynamic_output_shape_info_json);
  model_meta_info.Set("dynamic_batch_info", batch_info);
  model_meta_info.Set("user_designate_shape_order", user_designate_shape_order);
  model_meta_info.Set("dynamic_type", dynami_type);
  model_meta_info.Set("name", ge_model->GetName());

  const auto model_meta_info_str = model_meta_info.Dump();
  const auto model_meta_entry_path = FormatOm2Path(OM2_MODEL_META_PATH_FORMAT, std::to_string(model_index).c_str());
  GE_ASSERT_TRUE(zip_writer->WriteBytes(model_meta_entry_path, model_meta_info_str.data(), model_meta_info_str.size()));
  GELOGI("Successfully saved model manifest");
  return SUCCESS;
}

Status Om2PackageHelper::SaveManifest(std::shared_ptr<ZipArchiveWriter> &zip_writer, const GeModelPtr &ge_model,
                                      const GeRootModelPtr &ge_root_model) {
  JsonFile json_file;
  json_file.Set<std::string>(OM2_ARCHIVE_VERSION, OM2_ARCHIVE_VERSION_VALUE);
  json_file.Set(OM2_MODEL_NUM, ge_root_model->GetSubgraphInstanceNameToModel().size());
  std::string atc_cmdline;
  (void)AttrUtils::GetStr(ge_model, ATTR_MODEL_ATC_CMDLINE, atc_cmdline);
  json_file.Set(OM2_ATC_COMMAND, atc_cmdline);
  const auto manifest_str = json_file.Dump();
  GE_ASSERT_TRUE(zip_writer->WriteBytes(OM2_MANIFEST_PATH, manifest_str.data(), manifest_str.size()));
  return SUCCESS;
}

Status Om2PackageHelper::SaveCodegenArtifacts(std::shared_ptr<ZipArchiveWriter> &zip_writer, const GeModelPtr &ge_model,
                                              const size_t model_index) {
  GELOGI("[OM2] Begin to save codegen artifacts");
  Om2Codegen codegen;
  std::vector<std::string> output_files;
  GE_ASSERT_SUCCESS(codegen.Om2CodegenAndCompile(ge_model, output_files));
  GE_ASSERT_TRUE(!output_files.empty());
  const std::string artifacts_base_dir = FormatOm2Path(OM2_RUNTIME_DIR_FORMAT, std::to_string(model_index).c_str());
  for (const auto &src_file_path : output_files) {
    const std::string entry_name = artifacts_base_dir + StringUtils::GetFileName(src_file_path);
    GE_ASSERT_TRUE(zip_writer->WriteFile(entry_name, src_file_path), "Failed to write file [%s]",
                   src_file_path.c_str());
  }
  GELOGI("[OM2] Successfully saved all codegen artifacts");
  return SUCCESS;
}

REGISTER_MODEL_SAVE_HELPER(OM_FORMAT_OM2, Om2PackageHelper);
}  // namespace ge