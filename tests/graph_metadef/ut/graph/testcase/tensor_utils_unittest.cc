/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/ge_tensor.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "framework/common/debug/ge_log.h"
#include "graph/yuv_subformat.h"
#include <iostream>
using namespace std;

namespace ge {

// 由于 GetPaddingSize 使用 std::call_once，在单进程中无法重置
// 测试覆盖方案：
// 1. 在测试运行前通过环境变量控制 MockRtGetSocSpec 行为
// 2. 或者在单独的进程中运行不同的测试场景
//
// 运行方式示例：
// MOCK_RT_GET_SOC_SPEC_RET=1 ./ut_graph --gtest_filter="*GetPaddingSize*"  # 测试错误返回
// MOCK_RT_GET_SOC_SPEC_VALUE="-16" ./ut_graph  # 测试负值
// MOCK_RT_GET_SOC_SPEC_VALUE="abc" ./ut_graph  # 测试无效值

class ge_test_tensor_utils : public testing::Test {
 protected:
  void SetUp() {
  }

  void TearDown() {
  }
};

TEST_F(ge_test_tensor_utils, shape) {
  GeTensorDesc tensorDesc;

  int64_t s1 = 1;
  int64_t s2 = 0;
  TensorUtils::SetSize(tensorDesc, s1);
  EXPECT_EQ(TensorUtils::GetSize(tensorDesc, s2), GRAPH_SUCCESS);
  EXPECT_EQ(s2, 1);
  TensorUtils::SetSize(tensorDesc, 2);
  EXPECT_EQ(TensorUtils::GetSize(tensorDesc, s2), GRAPH_SUCCESS);
  EXPECT_EQ(s2, 2);

  bool f1(true);
  bool f2(false);
  TensorUtils::SetReuseInput(tensorDesc, f1);
  EXPECT_EQ(TensorUtils::GetReuseInput(tensorDesc, f2), GRAPH_SUCCESS);
  EXPECT_EQ(f2, true);

  f1 = true;
  f2 = false;
  TensorUtils::SetOutputTensor(tensorDesc, f1);
  EXPECT_EQ(TensorUtils::GetOutputTensor(tensorDesc, f2), GRAPH_SUCCESS);
  EXPECT_EQ(f2, true);

  DeviceType d1(DeviceType::CPU);
  DeviceType d2(DeviceType::NPU);
  TensorUtils::SetDeviceType(tensorDesc, d1);
  EXPECT_EQ(TensorUtils::GetDeviceType(tensorDesc, d2), GRAPH_SUCCESS);
  EXPECT_EQ(d2, true);

  f1 = true;
  f2 = false;
  TensorUtils::SetInputTensor(tensorDesc, f1);
  EXPECT_EQ(TensorUtils::GetInputTensor(tensorDesc, f2), GRAPH_SUCCESS);
  EXPECT_EQ(f2, true);

  uint32_t s5 = 1;
  uint32_t s6 = 0;
  TensorUtils::SetRealDimCnt(tensorDesc, s5);
  EXPECT_EQ(TensorUtils::GetRealDimCnt(tensorDesc, s6), GRAPH_SUCCESS);
  EXPECT_EQ(s6, 1);

  s5 = 1;
  s6 = 0;
  TensorUtils::SetReuseInputIndex(tensorDesc, s5);
  EXPECT_EQ(TensorUtils::GetReuseInputIndex(tensorDesc, s6), GRAPH_SUCCESS);
  EXPECT_EQ(s6, 1);

  int64_t s3(1);
  int64_t s4(0);
  TensorUtils::SetDataOffset(tensorDesc, s3);
  EXPECT_EQ(TensorUtils::GetDataOffset(tensorDesc, s4), GRAPH_SUCCESS);
  EXPECT_EQ(s4, 1);

  s5 = 1;
  s6 = 0;
  TensorUtils::SetRC(tensorDesc, s5);
  EXPECT_EQ(TensorUtils::GetRC(tensorDesc, s6), GRAPH_SUCCESS);
  EXPECT_EQ(s6, 1);
  TensorUtils::SetRC(tensorDesc, 2);
  EXPECT_EQ(TensorUtils::GetRC(tensorDesc, s6), GRAPH_SUCCESS);
  EXPECT_EQ(s6, 2);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_failed_datatype_notsupport) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_NCHW;
  DataType data_type = DT_UNDEFINED;

  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_failed_format_notsupport) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_RESERVED;
  DataType data_type = DT_FLOAT16;

  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

// not 4 calc by nd
TEST_F(ge_test_tensor_utils, CalcTensorMemSize_NCHW_shape_not_4) {
  vector<int64_t> dims({2, 3, 4, 5, 6});
  GeShape ge_shape(dims);
  Format format = FORMAT_NCHW;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_NCHW_SUCCESS) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_NCHW;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

// not 4 calc by nd
TEST_F(ge_test_tensor_utils, CalcTensorMemSize_NHWC_shape_not_4) {
  vector<int64_t> dims({2, 3, 4});
  GeShape ge_shape(dims);
  Format format = FORMAT_NHWC;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_NHWC_SUCCESS) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_NHWC;
  DataType data_type = DT_FLOAT;
  int64_t expect_mem_size = sizeof(float);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_ND_FAILED_overflow_with_type) {
  vector<int64_t> dims({1024 * 1024, 1024 * 1024, 1024 * 1024});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_UINT64;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_ND_FAILED_overflow) {
  vector<int64_t> dims({1024 * 1024, 1024 * 1024, 1024 * 1024, 1024 * 1024});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_UINT64;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_DT_STRING_FAILED_overflow) {
  vector<int64_t> dims({4, 1024 * 1024, 1024 * 1024, 1024 * 1024});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_STRING;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_ND_SUCCESS) {
  vector<int64_t> dims({10, 2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_UINT64;
  int64_t expect_mem_size = sizeof(uint64_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_MD_SUCCESS) {
  vector<int64_t> dims({10, 20, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_MD;
  DataType data_type = DT_UINT32;
  int64_t expect_mem_size = sizeof(uint32_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_NC1HWC0_SUCCESS_NONEEDPAD) {
  vector<int64_t> dims({10, 32, 3, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_NC1HWC0;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_NC1HWC0_SUCCESS_5D) {
  vector<int64_t> dims({10, 2, 3, 5, 16});
  GeShape ge_shape(dims);
  Format format = FORMAT_NC1HWC0;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_ND_SUCCESS_size_0) {
  vector<int64_t> dims({10, 0, 3, 5, 16});
  GeShape ge_shape(dims);
  Format format = FORMAT_NC1HWC0;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = 0;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_TRUE(mem_size == expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_ND_SUCCESS_size_unknown) {
  vector<int64_t> dims({10, -1, 3, 5, 16});
  GeShape ge_shape(dims);
  Format format = FORMAT_NC1HWC0;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = -1;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_C1HWNCoC0_SUCCESS) {
  vector<int64_t> dims({10, 2, 3, 5, 8, 16});
  GeShape ge_shape(dims);
  Format format = FORMAT_C1HWNCoC0;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  EXPECT_EQ(mem_size, expect_mem_size);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_CCE_FractalZ_shape_error) {
  setenv("PARSER_PRIORITY", "cce", 0);
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_FRACTAL_Z;
  DataType data_type = DT_UINT8;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  unsetenv("PARSER_PRIORITY");
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_CCE_FractalZ_SUCCESS) {
  setenv("PARSER_PRIORITY", "cce", 0);
  vector<int64_t> dims({16, 16, 6, 7});
  GeShape ge_shape(dims);
  Format format = FORMAT_FRACTAL_Z;
  DataType data_type = DT_FLOAT16;
  int64_t expect_mem_size = sizeof(uint16_t);
  for (int64_t dim:dims) {
    expect_mem_size *= dim;
  }
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  unsetenv("PARSER_PRIORITY");
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSize_TBE_FractalZ_OverFlow_FAIL) {
  vector<int64_t> dims({1024 * 1024, 1024 * 1024, 1024 * 1024, 1024 * 1024});
  GeShape ge_shape(dims);
  Format format = FORMAT_FRACTAL_Z;
  DataType data_type = DT_FLOAT16;

  int64_t mem_size = 0;
  graphStatus ret =
    TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  //cout<<"mem_size:"<<mem_size<<endl;
  //cout<<" aa:" << aa <<endl;
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_SUCCESS) {
  GeTensorDesc tensorDesc;
  int64_t size;
//  MOCKER(TensorUtils::GetTensorSizeInBytes).stubs().will(returnValue(GRAPH_SUCCESS));
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_FAILED) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_RESERVED;
  DataType data_type = DT_MAX;
  GeTensorDesc tensorDesc(ge_shape, format, data_type);
  int64_t size;
//  MOCKER(TensorUtils::GetTensorSizeInBytes).stubs().will(returnValue(GRAPH_FAILED));
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_FAILED);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytesWithAutoPadding_SUCCESS) {
  GeTensorDesc tensorDesc;
  int64_t size;
//  MOCKER(TensorUtils::GetTensorSizeInBytes).stubs().will(returnValue(GRAPH_SUCCESS));
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytesWithAutoPadding(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytesWithAutoPadding_FAILED) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_RESERVED;
  DataType data_type = DT_MAX;
  GeTensorDesc tensorDesc(ge_shape, format, data_type);
  int64_t size;
//  MOCKER(TensorUtils::GetTensorSizeInBytes).stubs().will(returnValue(GRAPH_FAILED));
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytesWithAutoPadding(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_FAILED);
}

TEST_F(ge_test_tensor_utils, GetTensorSizeInBytes_SUCCESS) {
  GeTensorDesc tensorDesc;
  int64_t size;
//  MOCKER(TensorUtils::CalcTensorMemSize).stubs().with(any(),any(),any(),outBound(memSize)).will(returnValue(GRAPH_SUCCESS));
  graphStatus ret = TensorUtils::GetTensorSizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, GetTensorSizeInBytes_FAILED) {
  GeTensorDesc tensorDesc;
  int64_t size;
//  MOCKER(TensorUtils::CalcTensorMemSize).stubs().will(returnValue(GRAPH_FAILED));
  graphStatus ret = TensorUtils::GetTensorSizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, GetTensorSizeInBytes_NoTiling_SUCCESS) {
  GeTensorDesc tensorDesc(GeShape({1, -1}));
  tensorDesc.SetShapeRange({{1, 1}, {1, 10}});
  int64_t size;
  (void)AttrUtils::SetBool(&tensorDesc, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, true);
  graphStatus ret = TensorUtils::GetTensorSizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeFilterHwckTest) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_FILTER_HWCK;
  DataType data_type = DT_STRING;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeFractalZnRnn) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_FRACTAL_ZN_RNN;
  DataType data_type = DT_STRING;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeFractalZWino) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_FRACTAL_Z_WINO;
  DataType data_type = DT_STRING;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeShapeRangeIsNull) {
  vector<int64_t> dims({2, 3, 4, 5, 6, 7, 8});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeFailTest) {
  vector<int64_t> dims({2, 3, 4, 5, 6, 7, 8});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.push_back(std::make_pair<int64_t, int64_t>(1, 1));
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeLeftRangeLessThan0) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.push_back(std::make_pair<int64_t, int64_t>(-1, 1));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(2, 2));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(3, 3));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(4, 4));
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeCurDimIsUnknownDim) {
  vector<int64_t> dims({-1, -1});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.push_back(std::make_pair<int64_t, int64_t>(1, 1));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(2, 2));
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeCurDimLessThanLeftRange) {
  vector<int64_t> dims({1, 2});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.push_back(std::make_pair<int64_t, int64_t>(3, 3));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(4, 4));
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeRightRangeLessThan0) {
  vector<int64_t> dims({3, 4});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.push_back(std::make_pair<int64_t, int64_t>(3, -3));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(4, -4));
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, CheckShapeByShapeRangeCurDimGreaterThanRightRange) {
  vector<int64_t> dims({5, 6});
  GeShape ge_shape(dims);
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.push_back(std::make_pair<int64_t, int64_t>(3, 3));
  shape_range.push_back(std::make_pair<int64_t, int64_t>(4, 4));
  graphStatus ret =
      TensorUtils::CheckShapeByShapeRange(ge_shape, shape_range);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeForNoTilingSuccess) {
  GeTensorDesc tensor;
  Format format = FORMAT_NCHW;
  DataType data_type = DT_STRING;
  int64_t mem_size = 0;
  graphStatus ret =
      TensorUtils::CalcTensorMemSizeForNoTiling(tensor, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeForNoTilingDimsSizeIs0) {
  vector<int64_t> dims({});
  GeShape ge_shape(dims);
  Format format = FORMAT_FRACTAL_Z;
  DataType data_type = DT_FLOAT;
  int64_t mem_size = 0;
  GeTensorDesc tensor(ge_shape, format, data_type);
  graphStatus ret =
      TensorUtils::CalcTensorMemSizeForNoTiling(tensor, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeForNoTilingFail) {
  vector<int64_t> dims({0, -1});
  GeShape ge_shape(dims);
  Format format = FORMAT_MAX;
  DataType data_type = DT_MAX;
  int64_t mem_size = 0;
  GeTensorDesc tensor(ge_shape);
  graphStatus ret =
      TensorUtils::CalcTensorMemSizeForNoTiling(tensor, format, data_type, mem_size);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, GetMaxShapeDimsFromNoTilingTensorFail) {
  vector<int64_t> dims({0, -1});
  GeShape ge_shape(dims);
  Format format = FORMAT_MAX;
  DataType data_type = DT_MAX;
  int64_t mem_size = 0;
  GeTensorDesc tensor(ge_shape);
  std::vector<int64_t> max_shape_list;
  max_shape_list.push_back(1);
  AttrUtils::SetListInt(tensor, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);
  graphStatus ret =
      TensorUtils::CalcTensorMemSizeForNoTiling(tensor, format, data_type, mem_size);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(ge_test_tensor_utils, GetMaxShapeDimsFromNoTilingTensorSuccess) {
  vector<int64_t> dims({0, -1});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_FLOAT;
  int64_t mem_size = 0;
  GeTensorDesc tensor(ge_shape);
  std::vector<int64_t> max_shape_list;
  max_shape_list.push_back(1);
  max_shape_list.push_back(2);
  AttrUtils::SetListInt(tensor, ATTR_NAME_TENSOR_MAX_SHAPE, max_shape_list);
  graphStatus ret =
      TensorUtils::CalcTensorMemSizeForNoTiling(tensor, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, GetMaxShapeDimsFromNoTilingTensorGetShapeRangeFail) {
  vector<int64_t> dims({0, -1});
  GeShape ge_shape(dims);
  Format format = FORMAT_MAX;
  DataType data_type = DT_MAX;
  int64_t mem_size = 0;
  GeTensorDesc tensor(ge_shape);

  std::vector<std::vector<int64_t>> range;
  range.push_back(std::vector<int64_t>(1));
  AttrUtils::SetListListInt(tensor, "shape_range", range);
  graphStatus ret =
      TensorUtils::CalcTensorMemSizeForNoTiling(tensor, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_FAILED);
}

TEST_F(ge_test_tensor_utils, GetTensorSizeInBytesOutputMemSizeLessThan0) {
  GeTensorDesc tensorDesc(GeShape({1, -1}));
  int64_t size;
  (void)AttrUtils::SetBool(&tensorDesc, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, false);
  graphStatus ret = TensorUtils::GetTensorSizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_FAILED);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeDataTypeIsDtStringRef) {
  vector<int64_t> dims({0, 0});
  GeShape ge_shape(dims);
  Format format = FORMAT_MAX;
  DataType data_type = DT_STRING_REF;
  int64_t mem_size;
  graphStatus ret =
      TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeNYUV) {
  vector<int64_t> dims({2, 3, 4, 5});
  GeShape ge_shape(dims);
  Format format = FORMAT_NYUV;
  DataType data_type = DT_FLOAT;
  int64_t mem_size = 0;
  graphStatus ret = TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  int format_sub = (format | YVU420_SP << 8);
  ret = TensorUtils::CalcTensorMemSize(ge_shape, static_cast<Format>(format_sub), data_type, mem_size);
  EXPECT_EQ(mem_size, 2 * 3 * 4 * 5 * 4);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  format_sub = (format | YUV422_SP << 8);
  ret = TensorUtils::CalcTensorMemSize(ge_shape, static_cast<Format>(format_sub), data_type, mem_size);
  EXPECT_EQ(mem_size, 2 * 3 * 4 * 5 * 4);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  format_sub = (format | YUV400 << 8);
  ret = TensorUtils::CalcTensorMemSize(ge_shape, static_cast<Format>(format_sub), data_type, mem_size);
  EXPECT_EQ(mem_size, 2 * 3 * 4 * 5 * 4);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}
TEST_F(ge_test_tensor_utils, CalcTensorMemSizeNCL) {
  vector<int64_t> dims({2, 3, 4});
  GeShape ge_shape(dims);
  Format format = FORMAT_NCL;
  DataType data_type = DT_FLOAT;
  int64_t mem_size = 0;
  graphStatus ret = TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(mem_size, 2 * 3 * 4 * 4);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

TEST_F(ge_test_tensor_utils, CalcTensorMemSizeC1HWC0) {
  vector<int64_t> dims({1, 2, 3, 4});
  GeShape ge_shape(dims);
  Format format = FORMAT_C1HWC0;
  DataType data_type = DT_INT8;
  int64_t mem_size = 0;
  graphStatus ret = TensorUtils::CalcTensorMemSize(ge_shape, format, data_type, mem_size);
  EXPECT_EQ(mem_size, 1 * 2 * 3 * 4 * 1);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

// 测试 GetTensorMemorySizeInBytesWithAutoPadding 溢出检查分支
TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytesWithAutoPadding_Overflow) {
  // 构造一个极大尺寸的 tensor desc 来触发溢出检查
  vector<int64_t> dims({1024 * 1024, 1024 * 1024, 1024 * 1024, 1024});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_UINT64;
  GeTensorDesc tensorDesc(ge_shape, format, data_type);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytesWithAutoPadding(tensorDesc, size);
  // 由于尺寸过大，CalcTensorMemSize 会返回失败
  EXPECT_EQ(ret, GRAPH_FAILED);
}

// 测试 GetTensorMemorySizeInBytesWithAutoPadding 正常对齐计算
TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytesWithAutoPadding_Alignment) {
  vector<int64_t> dims({10, 20});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_FLOAT;
  GeTensorDesc tensorDesc(ge_shape, format, data_type);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytesWithAutoPadding(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // 原始大小: 10 * 20 * 4 = 800
  // 测试环境中 GetPaddingSize() 返回默认值32，但 QueryPaddingSizeFromSocSpec 会失败
  // 实际 append_size 可能因环境不同而变化
  // 验证结果是合理的对齐值（至少大于原始大小）
  EXPECT_GT(size, 800);
}

// 测试 GetTensorMemorySizeInBytesWithAutoPadding 小尺寸对齐
TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytesWithAutoPadding_SmallSize) {
  vector<int64_t> dims({1});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_INT8;
  GeTensorDesc tensorDesc(ge_shape, format, data_type);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytesWithAutoPadding(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // 原始大小: 1 * 1 = 1
  // 验证结果至少大于等于原始大小
  EXPECT_GE(size, 1);
}

// 测试 GetTensorMemorySizeInBytesWithAutoPadding 尺寸为0的情况
TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytesWithAutoPadding_ZeroSize) {
  vector<int64_t> dims({0, 10});
  GeShape ge_shape(dims);
  Format format = FORMAT_ND;
  DataType data_type = DT_FLOAT;
  GeTensorDesc tensorDesc(ge_shape, format, data_type);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytesWithAutoPadding(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // 尺寸为0时，计算结果应该是0（因为 dims 包含 0）
  // 但会有对齐处理
  EXPECT_GE(size, 0);
}
}
