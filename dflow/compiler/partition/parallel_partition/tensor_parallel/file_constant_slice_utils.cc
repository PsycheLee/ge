/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/file_constant_slice_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "framework/common/types.h"
#include "common/checker.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "graph/ge_context.h"
#include "graph/utils/type_utils.h"
#include "graph/operator_factory_impl.h"

namespace ge {
namespace tp {
Status FileConstantSliceUtils::GetFileConstantSliceInfo(const OpDescPtr &tp_op_desc,
                                                        const std::vector<DimSlice> &sharding,
                                                        FileConstantSliceInfo &file_constant_info) {
  const auto &fileconstant_info = FileConstantUtils::GetFileConstantInfo(tp_op_desc);
  const auto &attr_location_path = fileconstant_info.weight_path;
  const size_t offset = fileconstant_info.weight_offset;
  const size_t length = fileconstant_info.weight_length;
  std::string attr_file_path;
  (void)AttrUtils::GetStr(tp_op_desc, ATTR_NAME_FILE_PATH, attr_file_path);
  std::string file_path = (!attr_location_path.empty()) ? attr_location_path : attr_file_path;
  GE_ASSERT_TRUE(!file_path.empty(), "Get file path failed from ATTR_NAME_FILE_PATH and ATTR_NAME_LOCATION of op:%s",
                 tp_op_desc->GetNamePtr());
  int64_t weight_size = 0;
  GE_ASSERT_SUCCESS(TensorUtils::GetTensorSizeInBytes(tp_op_desc->GetOutputDesc(0U), weight_size),
                    "Failed to get file constant weight size, op:%s.", tp_op_desc->GetNamePtr());
  const size_t file_length = (length == 0U) ? static_cast<size_t>(weight_size) : length;
  file_constant_info.file_length = file_length;
  file_constant_info.slice_offset = offset;
  file_constant_info.slice_length = file_length;
  file_constant_info.slice_dim = 0UL;
  file_constant_info.need_extra_slice = true;
  file_constant_info.file_path = file_path;
  GE_ASSERT_SUCCESS(GetSliceInfo(tp_op_desc, sharding, file_constant_info), "Get offset by slice info failed, op:%s.",
                    tp_op_desc->GetNamePtr());
  return SUCCESS;
}

Status FileConstantSliceUtils::CreateConstValue(const FileConstantSliceInfo &file_constant_info,
                                                const std::vector<DimSlice> &sharding, const GeTensorDesc &tensor_desc,
                                                GeTensorPtr &const_value) {
  const_value = MakeShared<GeTensor>(tensor_desc, file_constant_info.slice_length);
  GE_ASSERT_NOTNULL(const_value);
  auto &value_tensor_desc = const_value->MutableTensorDesc();
  if (!file_constant_info.need_extra_slice) {
    const int64_t cur_dim_size =
        sharding[file_constant_info.slice_dim].end - sharding[file_constant_info.slice_dim].begin;
    (void)value_tensor_desc.MutableShape().SetDim(file_constant_info.slice_dim, cur_dim_size);
    (void)value_tensor_desc.SetOriginShape(const_value->GetTensorDesc().GetShape());
  }
  GELOGD("Create const value:%s:%s, original desc:%s:%s, slice_length:%zu success.",
         value_tensor_desc.GetShape().ToString().c_str(),
         TypeUtils::DataTypeToSerialString(value_tensor_desc.GetDataType()).c_str(),
         tensor_desc.GetShape().ToString().c_str(),
         TypeUtils::DataTypeToSerialString(tensor_desc.GetDataType()).c_str(), file_constant_info.slice_length);
  return SUCCESS;
}

Status FileConstantSliceUtils::ReadFileConstTensorData(const FileConstantSliceInfo &file_constant_info,
                                                       GeTensorPtr &const_value) {
  GE_ASSERT_SUCCESS(FileConstantUtils::ReadExternalWeightFromFile(
                        file_constant_info.file_path, file_constant_info.slice_offset, file_constant_info.slice_length,
                        PtrToPtr<uint8_t, char_t>(const_value->MutableData().GetData())),
                    "[Read][ExternalWeightFromFile] failed, file_path:%s, slice_offset:%zu, slice_length:%zu",
                    file_constant_info.file_path.c_str(), file_constant_info.slice_offset,
                    file_constant_info.slice_length);
  GELOGD("Set const_value slice_offset:%zu, slice_length:%zu, file_path:%s, const_value shape:%s",
         file_constant_info.slice_offset, file_constant_info.slice_length, file_constant_info.file_path.c_str(),
         const_value->GetTensorDesc().GetShape().ToString().c_str());
  return SUCCESS;
}

bool FileConstantSliceUtils::CanReuseSlicedFileConstant(const NodePtr &node, const std::string &shard_info) {
  const auto &external_weight_manager = ExternalWeightManagerPool::Instance().GetManager(GetContext().SessionId());
  GE_CHECK_NOTNULL(external_weight_manager);
  FileConstantInfo weight_info;
  if (external_weight_manager->TryGetSlicedFileConstantInfo(shard_info, weight_info)) {
    FileConstantUtils::SetFileConstantPath(node->GetOpDesc(), weight_info.weight_path, weight_info.weight_offset,
                                           weight_info.weight_length);
    return true;
  }
  return false;
}

Status FileConstantSliceUtils::GetSliceInfo(const OpDescPtr &tp_op_desc, const std::vector<DimSlice> &sharding,
                                            FileConstantSliceInfo &file_constant_info) {
  std::vector<int64_t> dims = tp_op_desc->GetOutputDesc(0U).GetShape().GetDims();
  GE_CHK_BOOL_RET_STATUS(dims.size() == sharding.size(), FAILED, "dims size is not equal to sharding size.");
  size_t valid_slice_dim_num = 0UL;
  for (size_t i = 0UL; i < sharding.size(); i++) {
    const auto &dim_slice = sharding[i];
    int64_t cur_slice_size = (dim_slice.end - dim_slice.begin);
    if ((cur_slice_size > 0) && (cur_slice_size < dims[i])) {
      file_constant_info.slice_dim = i;
      valid_slice_dim_num++;
    }
    // meet axis which size is bigger than 1, and is not slice axis, we do not read by offset.
    if (dims[i] > 1 && valid_slice_dim_num == 0UL) {
      break;
    }
  }
  // slice_axis_num is 1 indicate we can read from file by offset directly.
  if (valid_slice_dim_num == 1UL) {
    file_constant_info.need_extra_slice = false;
    const DimSlice &dim_slice = sharding[file_constant_info.slice_dim];
    // valid_shard_dim make sure dim_slice.end - dim_slice.begin not equal 0.
    int64_t slice_num = dims[file_constant_info.slice_dim] / (dim_slice.end - dim_slice.begin);
    file_constant_info.slice_length = file_constant_info.file_length / static_cast<size_t>(slice_num);
    int64_t cur_slice_idx = dim_slice.begin / (dim_slice.end - dim_slice.begin);
    file_constant_info.slice_offset += (static_cast<size_t>(cur_slice_idx) * file_constant_info.slice_length);
  }
  GELOGI(
      "GetSliceInfo [%s][%s]:offset[%zu], length[%zu], slice_dim[%zu], need_slice[%d], file_path[%s], file_length[%zu]",
      tp_op_desc->GetName().c_str(), tp_op_desc->GetType().c_str(), file_constant_info.slice_offset,
      file_constant_info.slice_length, file_constant_info.slice_dim, file_constant_info.need_extra_slice,
      file_constant_info.file_path.c_str(), file_constant_info.file_length);
  return SUCCESS;
}

Status FileConstantSliceUtils::ConvertSlicedConstToFileConst(const NodePtr &node, const std::string &shard_info) {
  GE_TRACE_START(ConvertSlicedConstToFileConst);
  GE_ASSERT_SUCCESS(FileConstantUtils::ConvertConstToFileConst(node),
                    "Failed to convert sliced const to fileconstant, node:%s", node->GetName().c_str());
  if (!shard_info.empty()) {
    const auto &fileconstant_info = FileConstantUtils::GetFileConstantInfo(node->GetOpDesc());
    const auto &external_weight_manager = ExternalWeightManagerPool::Instance().GetManager(GetContext().SessionId());
    GE_CHECK_NOTNULL(external_weight_manager);
    external_weight_manager->SaveSlicedFileConstantInfo(shard_info, fileconstant_info);
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(ConvertSlicedConstToFileConst, "FileConstantSliceUtils::ConvertSlicedConstToFileConst");
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge
