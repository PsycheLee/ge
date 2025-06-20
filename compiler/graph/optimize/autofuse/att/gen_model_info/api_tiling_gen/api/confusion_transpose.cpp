/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include <set>
#include <vector>
#include "graph/node.h"
#include "common/checker.h"
#include "common_utils.h"
#include "base/base_types.h"
#include "api_tiling_gen/api_tiling_gen_register.h"
#include "transpose_base_type.h"

namespace att {
const std::string kConfusionTransposeType = "Transpose";
std::string GetConfusionTransposeOnlyTilingFunc() {
  return R"(
// scene7：srcShape[H, W]
void GetConfusionTransposeOnlyTilingInfo(const ge::Shape &srcShape, const uint32_t stackBufferSize,
                                         const uint32_t typeSize, ConfusionTransposeTiling &tiling)
{
  (void)stackBufferSize;
  std::vector<int64_t> shapeDims = srcShape.GetDims();
  uint32_t blockSize = ONE_BLK_SIZE / typeSize;
  uint32_t height = shapeDims[0];
  uint32_t width = shapeDims[1];
  uint32_t highBlock = height / BLOCK_CUBE;
  uint32_t stride = height * blockSize * typeSize / ONE_BLK_SIZE;
  uint32_t repeat = width / blockSize;

  tiling.set_param0(blockSize);
  tiling.set_param1(height);
  tiling.set_param2(width);
  tiling.set_param3(highBlock);
  tiling.set_param4(stride);
  tiling.set_param5(repeat);
}
)";
}

std::string AlignUpFunc() {
    return R"(
inline uint32_t ALIGN_UP(uint32_t origin_size, uint32_t align_num) {
  return (0 == (origin_size & (align_num - 1))) ? origin_size  :  (origin_size + align_num - (origin_size & (align_num - 1)));
}
)";
}


std::string GetConfusionTranspose102TilingFunc() {
  return R"(
// scene8：srcShape[s0,s1,s2] -> dstShape[s1,s0,s2]
void GetConfusionTranspose102TilingInfo(const ge::Shape &srcShape, const uint32_t stackBufferSize,
                                         const uint32_t typeSize, ConfusionTransposeTiling &tiling)
{
    (void)stackBufferSize;
    std::vector<int64_t> shapeDims = srcShape.GetDims();

    /* 尾轴要求block对齐 */
    uint32_t blockSize = ONE_BLK_SIZE / typeSize;

    uint32_t lastDim = shapeDims[2];
    uint32_t lastDimAlign = ALIGN_UP(lastDim, blockSize);

    /* s2为单位搬移数据快大小，s1为blockCount，单位为block */
    uint32_t blockLen = lastDimAlign / blockSize;
    uint32_t blockCount = shapeDims[1];

    /* 输入连续，输出不连续，单位为block */
    uint32_t srcStride = 0;
    uint32_t dstStride = (shapeDims[0] * lastDimAlign - lastDimAlign) / blockSize;

    /* 输入连续，输出不连续，单位为数据个数 */
    uint32_t thirdDimSrcStride = shapeDims[1] * lastDimAlign;
    uint32_t thirdDimDstStride = lastDimAlign;
    uint32_t thirdDimCnt = shapeDims[0];

    tiling.set_param0(blockLen);
    tiling.set_param1(blockCount);
    tiling.set_param2(srcStride);
    tiling.set_param3(dstStride);
    tiling.set_param4(thirdDimSrcStride);
    tiling.set_param5(thirdDimDstStride);
    tiling.set_param6(thirdDimCnt);
}
)";
}

std::string GetTransposeNLast4DCommonPrefix(const std::string &funcName) {
  return R"( void )" + funcName + R"((const ge::Shape &srcShape, const uint32_t stackBufferSize,
  const uint32_t typeSize, ConfusionTransposeTiling &tiling) {
    (void)stackBufferSize;

    std::vector<int64_t> shapeDims = srcShape.GetDims();

    /* 尾轴要求block对齐 */
    uint32_t blockSize = ONE_BLK_SIZE / typeSize;
    uint32_t lastDim = shapeDims[3];
    uint32_t lastDimAlign = ALIGN_UP(lastDim, blockSize);

    /* s3为单位搬移数据快大小，s1为blockCount，单位为block */
    uint32_t blockLen = lastDimAlign / blockSize;
    uint32_t blockCount = shapeDims[2];

    /* 输入连续，输出不连续，单位为block */
    uint32_t srcStride = 0;
)";
}

std::string GetTransposeNLast4DCommonSuffix() {
  return R"(
    tiling.set_param0(blockLen);
    tiling.set_param1(blockCount);
    tiling.set_param2(srcStride);
    tiling.set_param3(dstStride);
    tiling.set_param4(thirdDimSrcStride);
    tiling.set_param5(thirdDimDstStride);
    tiling.set_param6(thirdDimCnt);
    tiling.set_param7(fourthDimSrcStride);
    tiling.set_param8(fourthDimDstStride);
    tiling.set_param9(fourthDimCnt);
}
)";
}

std::string GetConfusionTranspose0213TilingFunc() {
  return GetTransposeNLast4DCommonPrefix("GetConfusionTranspose0213TilingInfo") +
         R"(

    uint32_t dstStride = (shapeDims[1] * lastDimAlign - lastDimAlign) / blockSize;

    /* 输入连续，输出不连续，单位为数据个数,内层循环 */
    uint32_t thirdDimSrcStride = shapeDims[2] * lastDimAlign;
    uint32_t thirdDimDstStride = lastDimAlign;
    uint32_t thirdDimCnt = shapeDims[1];

    /* 输入连续，输出不连续，单位为数据个数,外层循环 */
    uint32_t fourthDimSrcStride = shapeDims[1] * shapeDims[2] * lastDimAlign;
    uint32_t fourthDimDstStride = shapeDims[1] * shapeDims[2] * lastDimAlign;
    uint32_t fourthDimCnt = shapeDims[0];
)" + GetTransposeNLast4DCommonSuffix();
}

std::string GetConfusionTranspose2103TilingFunc() {
  return GetTransposeNLast4DCommonPrefix("GetConfusionTranspose2103TilingInfo") +
         R"(
    uint32_t dstStride = (shapeDims[0] * shapeDims[1] * lastDimAlign - lastDimAlign) / blockSize;

    /* 输入连续，输出不连续，单位为数据个数,内层循环 */
    uint32_t thirdDimSrcStride = shapeDims[2] * lastDimAlign;
    uint32_t thirdDimDstStride = shapeDims[0] * lastDimAlign;
    uint32_t thirdDimCnt = shapeDims[1];

    /* 输入连续，输出不连续，单位为数据个数,外层循环 */
    uint32_t fourthDimSrcStride = shapeDims[1] * shapeDims[2] * lastDimAlign;
    uint32_t fourthDimDstStride = lastDimAlign;
    uint32_t fourthDimCnt = shapeDims[0];
)" + GetTransposeNLast4DCommonSuffix();
}

std::string GetTranspose3DCommonPrefix(const std::string &funcName) {
  return R"( void )" + funcName + R"((const ge::Shape &srcShape, const uint32_t stackBufferSize,
  const uint32_t typeSize, ConfusionTransposeTiling &tiling) {
    std::vector<int64_t> shapeDims = srcShape.GetDims();
    uint32_t channel = shapeDims[0];
    uint32_t height = shapeDims[1];
    uint32_t width = shapeDims[2];

    uint32_t blockSize = ONE_BLK_SIZE / typeSize;
)";
}

std::string GetTranspose3DCommonSuffix() {
  return R"(
  uint32_t repeat = width / blockSize;

  tiling.set_param0(height);
  tiling.set_param1(width);
  tiling.set_param2(channel);
  tiling.set_param3(highBlock);
  tiling.set_param4(stride);
  tiling.set_param5(blockSize);
  tiling.set_param6(repeat);
}
)";
}

// 021转置函数
std::string GetConfusionTranspose021TilingFunc() {
  return GetTranspose3DCommonPrefix("GetConfusionTranspose021TilingInfo") +
         R"(  uint32_t highBlock = height / BLOCK_CUBE;
  uint32_t stride = height;  // height
)" +
         GetTranspose3DCommonSuffix();
}

// 210转置函数
std::string GetConfusionTranspose210TilingFunc() {
  return GetTranspose3DCommonPrefix("GetConfusionTranspose210TilingInfo") +
         R"(  uint32_t highBlock = channel / BLOCK_CUBE;
  uint32_t stride = channel * height;  // channel * height
)" +
         GetTranspose3DCommonSuffix();
}

std::string GetConfusionTranspose0321TilingFunc() {
  return R"(
// scene13 shape[s0, s1, s2, s3]->shape[s0, s3, s2, s1]
void GetConfusionTranspose0321TilingInfo(const ge::Shape &srcShape, const uint32_t stackBufferSize,
                                         const uint32_t typeSize, ConfusionTransposeTiling &tiling) {
  std::vector<int64_t> shapeDims = srcShape.GetDims();
  uint32_t batch = shapeDims[0];
  uint32_t channel = shapeDims[1];
  uint32_t height = shapeDims[2];
  uint32_t width = shapeDims[3];

  uint32_t blockSize = ONE_BLK_SIZE / typeSize;
  uint32_t highBlock = channel / BLOCK_CUBE;
  uint32_t stride = channel * height;  // channel * height
  uint32_t repeat = width / blockSize;

  tiling.set_param0(height);
  tiling.set_param1(width);
  tiling.set_param2(channel);
  tiling.set_param3(batch);
  tiling.set_param4(highBlock);
  tiling.set_param5(stride);
  tiling.set_param6(blockSize);
  tiling.set_param7(repeat);
}
)";
}

std::string GetConfusionTransposeTilingMainFunc() {
  return R"(
void GetConfusionTransposeTilingInfo(const ge::Shape &srcShape, const uint32_t stackBufferSize,
    const uint32_t typeSize, const uint32_t transposeTypeIn, ConfusionTransposeTiling &tiling)
{
    if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_ONLY) {
        GetConfusionTransposeOnlyTilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    } else if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_102) {
        GetConfusionTranspose102TilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    } else if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_0213) {
        GetConfusionTranspose0213TilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    } else if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_2103) {
        GetConfusionTranspose2103TilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    } else if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_021) {
        GetConfusionTranspose021TilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    } else if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_210) {
        GetConfusionTranspose210TilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    } else if (static_cast<AutoFuseTransposeType>(transposeTypeIn) == AutoFuseTransposeType::TRANSPOSE_ND2ND_0321) {
        GetConfusionTranspose0321TilingInfo(srcShape, stackBufferSize, typeSize, tiling);
    }
}
)";
}

ge::Status GetConfusionTransposeTilingDefine([[maybe_unused]] const std::string &tiling_data_type,
                                              [[maybe_unused]] const ge::AscGraph &graph,
                                              [[maybe_unused]] const ge::AscNodePtr &node,
                                              std::string &code_string,
                                              [[maybe_unused]] uint32_t tiling_case_id) {
  static constexpr auto kTilingFuncs = {
    AlignUpFunc,
    GetConfusionTransposeOnlyTilingFunc,
    GetConfusionTranspose102TilingFunc,
    GetConfusionTranspose0213TilingFunc,
    GetConfusionTranspose2103TilingFunc,
    GetConfusionTranspose021TilingFunc,
    GetConfusionTranspose210TilingFunc,
    GetConfusionTranspose0321TilingFunc,
    GetConfusionTransposeTilingMainFunc
  };

  std::ostringstream oss;
  for (const auto& func : kTilingFuncs) {
    oss << func();
  }
  code_string = oss.str();

  return ge::SUCCESS;
}

AutoFuseTransposeType ConvertPermuteToTransposeType(ge::AscTensorAttr &input_tensor_attr,
                                                    ge::AscTensorAttr &output_tensor_attr) {
  std::vector<uint32_t> output_vectorized_axis;
  const auto &input_axes = input_tensor_attr.vectorized_axis;
  const auto &output_axes = output_tensor_attr.vectorized_axis;

  /* 建立输入到输出的轴映射关系 */
  for (auto output_axis : output_axes) {
    auto pos = std::find(input_axes.begin(), input_axes.end(), output_axis);
    if (pos != input_axes.end()) {
      output_vectorized_axis.emplace_back(static_cast<uint32_t>(pos - input_axes.begin()));
    }
  }

  /* 定义轴排列模式匹配常量 */
  const std::vector<uint32_t> kTranspose2D = {1, 0};
  const std::vector<uint32_t> kTranspose102 = {1, 0, 2};
  const std::vector<uint32_t> kTranspose021 = {0, 2, 1};
  const std::vector<uint32_t> kTranspose210 = {2, 1, 0};
  const std::vector<uint32_t> kTranspose0213 = {0, 2, 1, 3};
  const std::vector<uint32_t> kTranspose2103 = {2, 1, 0, 3};
  const std::vector<uint32_t> kTranspose0321 = {0, 3, 2, 1};

  /* 模式匹配 */
    if (output_vectorized_axis == kTranspose2D) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_ONLY;
    } else if (output_vectorized_axis == kTranspose102) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_102;
    } else if (output_vectorized_axis == kTranspose021) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_021;
    } else if (output_vectorized_axis == kTranspose210) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_210;
    } else if (output_vectorized_axis == kTranspose0213) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_0213;
    } else if (output_vectorized_axis == kTranspose2103) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_2103;
    } else if (output_vectorized_axis == kTranspose0321) {
      return AutoFuseTransposeType::TRANSPOSE_ND2ND_0321;
    } else {
      std::ostringstream oss;
      for (size_t i = 0; i < output_vectorized_axis.size(); ++i) {
        if (i != 0) oss << ", ";
        oss << output_vectorized_axis[i];
      }
      GELOGI("Unsupported transpose pattern. Axes count: %zu, pattern: [%s]",
             output_vectorized_axis.size(), oss.str().c_str());
      return AutoFuseTransposeType::TRANSPOSE_INVALID;
    }
}

ge::Status GenSrcShapeCode(ge::AscTensorAttr &input_tensor_attr, const ge::AscGraph &graph, std::string &shape_code) {
  std::vector<size_t> indices;
  indices.reserve(input_tensor_attr.vectorized_axis.size());

  for (int64_t val : input_tensor_attr.vectorized_axis) {
    auto it = std::find(input_tensor_attr.axis.begin(), input_tensor_attr.axis.end(), val);
    if (it == input_tensor_attr.axis.end()) {
      return ge::FAILED;
    }
    indices.push_back(std::distance(input_tensor_attr.axis.begin(), it));
  }

  std::map<ge::AxisId, ge::AxisPtr> axis_id_to_axis;
  std::vector<ge::AxisPtr> asis_ptrs;
  asis_ptrs = graph.GetAllAxis();
  for (const auto &axis_ptr: asis_ptrs) {
    axis_id_to_axis[axis_ptr->id] = axis_ptr;
  }

  std::string dims_str = "const std::vector<int64_t> dims{";
  bool first = true;
  for (size_t index : indices) {
    auto &aixs_id = input_tensor_attr.axis[index];
    auto axis_ptr = axis_id_to_axis[aixs_id];

    if (!first) {
      dims_str += ", ";
    }
    if (axis_ptr->type == ge::Axis::Type::kAxisTypeOriginal) {
      dims_str += std::string(axis_ptr->size.Str().get());
    } else {
      dims_str += "tiling_data.get_" + std::string(input_tensor_attr.repeats[index].Serialize().get()) + "()";
    }
    first = false;
  }
  dims_str += "};\nge::Shape srcShape{dims};\n";

  shape_code = std::move(dims_str);
  return ge::SUCCESS;
}

ge::Status GetConfusionTransposeTilingCall([[maybe_unused]] const std::string &tiling_data_type,
                                            [[maybe_unused]] const ge::AscGraph &graph,
                                            const ge::AscNodePtr &node,
                                            std::string &code_string,
                                            uint32_t tiling_case_id) {
  /* 计算TransposeType */
  ge::AscTensorAttr input_tensor_attr = node->inputs[0].attr;
  ge::AscTensorAttr output_tensor_attr = node->outputs[0].attr;
  AutoFuseTransposeType transpose_type = ConvertPermuteToTransposeType(input_tensor_attr, output_tensor_attr);
  if (transpose_type == AutoFuseTransposeType::TRANSPOSE_INVALID) {
    return ge::FAILED;
  }

  const std::vector<std::string> kTransTypeValue = {
      "AutoFuseTransposeType::TRANSPOSE_ND2ND_ONLY", "AutoFuseTransposeType::TRANSPOSE_ND2ND_102",
      "AutoFuseTransposeType::TRANSPOSE_ND2ND_0213", "AutoFuseTransposeType::TRANSPOSE_ND2ND_2103",
      "AutoFuseTransposeType::TRANSPOSE_ND2ND_021",  "AutoFuseTransposeType::TRANSPOSE_ND2ND_210",
      "AutoFuseTransposeType::TRANSPOSE_ND2ND_0321", "AutoFuseTransposeType::TRANSPOSE_INVALID"
  };
  std::ostringstream oss;
  oss << "AutoFuseTransposeType transpose_type = " << kTransTypeValue[static_cast<uint8_t>(transpose_type)] << ";\n";

  std::string shape_code;
  GE_ASSERT_SUCCESS(GenSrcShapeCode(input_tensor_attr, graph, shape_code),
                    "GenSrcShapeCode failed, graph[%s], node[%s] tiling data type[%s]",
                    graph.GetName().c_str(), node->GetName().c_str(), tiling_data_type.c_str());
  oss << shape_code;

  // 生成字段名
  const std::string field_name = ascgen_utils::GenValidName(node->GetName()) +
                                 "_tilingData_" + std::to_string(tiling_case_id);

  /* 增加optiling:: ConfusionTransposeTiling函数调用 */
  oss << "optiling::ConfusionTransposeTiling apiConfusionTransposeTiling;" << std::endl;

  // 添加函数调用
  oss << "uint32_t stackBufferSize = 0;" << std::endl;
  oss << "GetConfusionTransposeTilingInfo(srcShape, stackBufferSize, "
      << GetSizeByDataType(input_tensor_attr.dtype) << ", static_cast<uint32_t>(transpose_type), apiConfusionTransposeTiling);\n";

  oss << "apiConfusionTransposeTiling.SaveToBuffer((void *)&tiling_data." << field_name << ", sizeof(ConfusionTransposeTiling));" << std::endl;

  code_string = oss.str();
  return ge::SUCCESS;
}

  ge::Status GetConfusionTransposeTilingHeadFiles([[maybe_unused]] const std::string &tiling_data_type,
                                                   [[maybe_unused]] const ge::AscGraph &graph,
                                                   [[maybe_unused]] const ge::AscNodePtr &node,
                                                   std::string &code_string,
                                                   [[maybe_unused]] uint32_t tiling_case_id) {
  static constexpr char kHeaderContent[] = R"(
#include <vector>
#include <array>
#include "graph/tensor.h"
#include "lib/transpose/confusion_transpose_tilingdata.h"

using graphStatus = uint32_t;
const graphStatus GRAPH_FAILED = 0xFFFFFFFF;
const graphStatus GRAPH_SUCCESS = 0;
const uint32_t ONE_BLK_SIZE = 32;
const uint32_t BLOCK_CUBE = 16;

enum class AutoFuseTransposeType: uint8_t {
  TRANSPOSE_ND2ND_ONLY = 0,
  TRANSPOSE_ND2ND_102 = 1,
  TRANSPOSE_ND2ND_0213 = 2,
  TRANSPOSE_ND2ND_2103 = 3,
  TRANSPOSE_ND2ND_021 = 4,
  TRANSPOSE_ND2ND_210 = 5,
  TRANSPOSE_ND2ND_0321 = 6,
  TRANSPOSE_INVALID = 7
};
)";

  code_string = kHeaderContent;
  return ge::SUCCESS;
}

REGISTER_API_TILING_FUNC(kConfusionTransposeType, GetConfusionTransposeTilingCall, GetConfusionTransposeTilingDefine,
                         GetConfusionTransposeTilingHeadFiles);
}  // namespace att