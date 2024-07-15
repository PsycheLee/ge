/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_FILE_CONSTANT_READER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_FILE_CONSTANT_READER_H_

#include "graph/node.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "common/file_constant_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "common/plugin/ge_util.h"

namespace ge {
namespace tp {
struct FileConstantSliceInfo {
  size_t file_length;
  size_t slice_offset;
  size_t slice_length;
  size_t slice_dim;
  bool need_extra_slice;
  std::string file_path;
};

class FileConstantSliceUtils {
 public:
  static Status GetFileConstantSliceInfo(const OpDescPtr &tp_op_desc, const std::vector<DimSlice> &sharding,
                                         FileConstantSliceInfo &file_constant_info);
  static Status CreateConstValue(const FileConstantSliceInfo &file_constant_info, const std::vector<DimSlice> &sharding,
                                 const GeTensorDesc &tensor_desc, GeTensorPtr &const_value);
  static Status ReadFileConstTensorData(const FileConstantSliceInfo &file_constant_info, GeTensorPtr &const_value);
  static bool CanReuseSlicedFileConstant(const NodePtr &node, const std::string &shard_info);
  static Status ConvertSlicedConstToFileConst(const NodePtr &node, const std::string &shard_info = "");

 private:
  static Status GetSliceInfo(const OpDescPtr &tp_op_desc, const std::vector<DimSlice> &sharding,
                             FileConstantSliceInfo &file_constant_info);
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_FILE_CONSTANT_READER_H_
