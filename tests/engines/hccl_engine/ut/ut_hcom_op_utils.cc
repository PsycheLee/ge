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
#include <vector>
#include "hcom_op_utils.h"
#include "mocker/mocker.h"
#include "ge/op_desc.h"
#include "ge/tensor_desc.h"
#include "ge/tensor_utils.h"
#include "sal/sal_interface.h"

using namespace hccl;

class HcomOpUtilsTest : public testing::Test {
protected:
  // 重置所有mock对象，确保测试用例之间的独立性
  void SetUp() override {
    MOCKER_RESET_ALL();
  }

  // 本测试类无需特殊清理，保持空实现
  void TearDown() override {
  }

  // 辅助函数：设置SalGetDataTypeSize的mock行为
  void SetUpMockSalGetDataTypeSize(HcclDataType dataType, u32 size) {
    MOCKER(SalGetDataTypeSize).ExpectCall(
        With(dataType),
        WithOut(size))
        .WillOnce(Return(HCCL_SUCCESS));
  }

  // 辅助函数：设置TensorUtils::GetSize的mock行为
  void SetUpMockTensorUtilsGetSize(int64_t tensorSize) {
    MOCKER(ge::TensorUtils::GetSize).ExpectCall(
        WithAny(),
        WithOut(tensorSize))
        .WillOnce(Return(ge::GRAPH_SUCCESS));
  }

  // 辅助函数：为多个输入设置TensorUtils::GetSize的mock行为
  void SetUpMockTensorUtilsGetSizeMulti(const std::vector<int64_t> &tensorSizes) {
    for (const auto &size : tensorSizes) {
      MOCKER(ge::TensorUtils::GetSize).ExpectCall(
          WithAny(),
          WithOut(size))
          .WillOnce(Return(ge::GRAPH_SUCCESS));
    }
  }

  // 辅助函数：设置TensorUtils::GetSize的mock返回失败
  void SetUpMockTensorUtilsGetSizeFail() {
    int64_t tensorSize = 0;
    MOCKER(ge::TensorUtils::GetSize).ExpectCall(
        WithAny(),
        WithOut(tensorSize))
        .WillOnce(Return(ge::GRAPH_FAILED));
  }

  class MockOpDesc : public ge::OpDesc {
  public:
    MOCK_METHOD(u64, GetInputsSize, (), (const, override));
    MOCK_METHOD(const ge::TensorDesc*, GetInputDescPtr, (u64), (const, override));
  };

  class MockTensorDesc : public ge::TensorDesc {
  public:
    MOCK_METHOD(const ge::Shape&, GetShape, (), (const, override));
  };

  // 模拟Shape类，用于控制张量形状信息
  class MockShape : public ge::Shape {
  public:
    MOCK_METHOD(int64_t, GetShapeSize, (), (const, override));
  };
};

// 测试用例：ALLREDUCE算子正常路径测试
// 测试场景：使用有效的输入参数调用GetAccuracyCountFromOpDesc函数，算子类型为ALLREDUCE
// 预期行为：函数返回HCCL_SUCCESS，并且计算得到正确的count值
// 测试目的：验证ALLREDUCE算子的count计算逻辑是否正确
TEST_F(HcomOpUtilsTest, Ut_GetAccuracyCountFromOpDesc_When_AllReduceWithValidInput_Expect_Success) {
  // 准备测试环境：创建mock对象并设置期望行为
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  
  // 创建mock张量描述和形状对象
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  auto shape = std::make_shared<MockShape>();
  // 设置形状大小为256（元素数量）
  EXPECT_CALL(*shape, GetShapeSize()).WillOnce(Return(256));
  EXPECT_CALL(*tensorDesc, GetShape()).WillOnce(Return(*shape));
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockSalGetDataTypeSize(HCCL_DATA_TYPE_FP32, 4);
  SetUpMockTensorUtilsGetSize(1024);
  
  // 测试参数设置
  std::string sCollectiveType = HCCL_KERNEL_OP_TYPE_ALLREDUCE;  // 算子类型为ALLREDUCE
  HcclDataType dataType = HCCL_DATA_TYPE_FP32;                 // 数据类型为float32
  u64 count = 0;                                               // 输出参数：count值
  u32 rankSize = 1;                                            // rank大小为1

  // 执行被测函数
  HcclResult ret = HcomOpUtils::GetAccuracyCountFromOpDesc(op, sCollectiveType, dataType, count, rankSize);

  // 验证结果：函数应返回成功，且count值应为256（1024字节 / 4字节/元素）
  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  EXPECT_EQ(count, 256) << "Expected count 256, got " << count;
}

// 测试用例：BROADCAST算子正常路径测试
// 测试场景：使用有效的输入参数调用GetAccuracyCountFromOpDesc函数，算子类型为BROADCAST
// 预期行为：函数返回HCCL_SUCCESS，并且计算得到正确的count值（包含对齐处理）
// 测试目的：验证BROADCAST算子的count计算逻辑（包括512字节对齐）是否正确
TEST_F(HcomOpUtilsTest, Ut_GetAccuracyCountFromOpDesc_When_BroadcastWithValidInput_Expect_Success) {
  // 准备测试环境：创建mock对象并设置期望行为
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  
  // 创建mock张量描述和形状对象
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  auto shape = std::make_shared<MockShape>();
  // 设置形状大小为100（元素数量）
  EXPECT_CALL(*shape, GetShapeSize()).WillOnce(Return(100));
  EXPECT_CALL(*tensorDesc, GetShape()).WillOnce(Return(*shape));
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockSalGetDataTypeSize(HCCL_DATA_TYPE_FP32, 4);
  
  // 测试参数设置
  std::string sCollectiveType = HCCL_KERNEL_OP_TYPE_BROADCAST;  // 算子类型为BROADCAST
  HcclDataType dataType = HCCL_DATA_TYPE_FP32;                  // 数据类型为float32
  u64 count = 0;                                                // 输出参数：count值
  u32 rankSize = 4;                                             // rank大小为4

  // 执行被测函数
  HcclResult ret = HcomOpUtils::GetAccuracyCountFromOpDesc(op, sCollectiveType, dataType, count, rankSize);

  // 验证结果：函数应返回成功，且count值应为128
  // 计算过程：inputSize = 100 * 4 = 400字节，对齐到512字节，512 / 4 = 128元素
  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  EXPECT_EQ(count, 128) << "Expected count 128, got " << count;
}

// 测试用例：RECEIVE算子错误路径测试
// 测试场景：使用RECEIVE算子类型调用GetAccuracyCountFromOpDesc函数
// 预期行为：函数返回HCCL_E_PARA错误，因为RECEIVE算子不支持获取count
// 测试目的：验证函数对不支持算子类型的错误处理逻辑是否正确
TEST_F(HcomOpUtilsTest, Ut_GetAccuracyCountFromOpDesc_When_ReceiveOp_Expect_E_PARA) {
  // 准备测试环境：创建mock对象并设置期望行为
  auto op = std::make_shared<MockOpDesc>();
  // 设置算子输入数量为1
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  
  // 创建mock张量描述和形状对象
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  auto shape = std::make_shared<MockShape>();
  // 设置形状大小为100（元素数量）
  EXPECT_CALL(*shape, GetShapeSize()).WillOnce(Return(100));
  EXPECT_CALL(*tensorDesc, GetShape()).WillOnce(Return(*shape));
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  
  // 设置SalGetDataTypeSize的mock行为，返回float32的大小为4字节
  SetUpMockSalGetDataTypeSize(HCCL_DATA_TYPE_FP32, 4);
  
  // 测试参数设置：使用RECEIVE算子类型（不支持）
  std::string sCollectiveType = HCCL_KERNEL_OP_TYPE_RECEIVE;  // 算子类型为RECEIVE
  HcclDataType dataType = HCCL_DATA_TYPE_FP32;                // 数据类型为float32
  u64 count = 0;                                              // 输出参数：count值
  u32 rankSize = 4;                                           // rank大小为4

  // 执行被测函数
  HcclResult ret = HcomOpUtils::GetAccuracyCountFromOpDesc(op, sCollectiveType, dataType, count, rankSize);

  // 验证结果：函数应返回HCCL_E_PARA错误，因为RECEIVE算子不支持获取count
  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA for RECEIVE op, got " << ret;
}

// 测试用例：数据类型大小为零的参数验证测试
// 测试场景：调用GetAccuracyCountFromOpDesc函数时，数据类型大小为零
// 预期行为：函数返回HCCL_E_PARA错误，因为数据类型大小不能为零
// 测试目的：验证函数对无效数据类型大小的参数验证逻辑是否正确
TEST_F(HcomOpUtilsTest, Ut_GetAccuracyCountFromOpDesc_When_DataTypeSizeZero_Expect_E_PARA) {
  // 准备测试环境：创建mock对象并设置期望行为
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  
  // 创建mock张量描述和形状对象
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  auto shape = std::make_shared<MockShape>();
  // 设置形状大小为100（元素数量）
  EXPECT_CALL(*shape, GetShapeSize()).WillOnce(Return(100));
  EXPECT_CALL(*tensorDesc, GetShape()).WillOnce(Return(*shape));
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  
  // 设置SalGetDataTypeSize的mock行为，返回数据类型大小为零（无效值）
  SetUpMockSalGetDataTypeSize(HCCL_DATA_TYPE_FP32, 0);
  
  // 测试参数设置
  std::string sCollectiveType = HCCL_KERNEL_OP_TYPE_ALLGATHER;  // 算子类型为ALLGATHER
  HcclDataType dataType = HCCL_DATA_TYPE_FP32;                  // 数据类型为float32
  u64 count = 0;                                                // 输出参数：count值
  u32 rankSize = 4;                                             // rank大小为4

  // 执行被测函数
  HcclResult ret = HcomOpUtils::GetAccuracyCountFromOpDesc(op, sCollectiveType, dataType, count, rankSize);

  // 验证结果：函数应返回HCCL_E_PARA错误，因为数据类型大小不能为零
  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA for zero dataTypeSize, got " << ret;
}

// 测试用例：rankSize为零的边界条件测试
// 测试场景：调用GetAccuracyCountFromOpDesc函数时，rankSize参数为零
// 预期行为：函数返回HCCL_E_PARA错误，因为rankSize不能为零（会导致除零错误）
// 测试目的：验证函数对无效rankSize参数的边界条件处理逻辑是否正确
TEST_F(HcomOpUtilsTest, Ut_GetAccuracyCountFromOpDesc_When_RankSizeZero_Expect_E_PARA) {
  // 准备测试环境：创建mock对象并设置期望行为
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  
  // 创建mock张量描述和形状对象
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  auto shape = std::make_shared<MockShape>();
  // 设置形状大小为100（元素数量）
  EXPECT_CALL(*shape, GetShapeSize()).WillOnce(Return(100));
  EXPECT_CALL(*tensorDesc, GetShape()).WillOnce(Return(*shape));
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  
  // 设置SalGetDataTypeSize的mock行为，返回float32的大小为4字节
  SetUpMockSalGetDataTypeSize(HCCL_DATA_TYPE_FP32, 4);
  
  // 测试参数设置：使用REDUCESCATTER算子类型，rankSize设置为零（无效值）
  std::string sCollectiveType = HCCL_KERNEL_OP_TYPE_REDUCESCATTER;  // 算子类型为REDUCESCATTER
  HcclDataType dataType = HCCL_DATA_TYPE_FP32;                      // 数据类型为float32
  u64 count = 0;                                                    // 输出参数：count值
  u32 rankSize = 0;                                                 // rank大小为零（无效值）

  // 执行被测函数
  HcclResult ret = HcomOpUtils::GetAccuracyCountFromOpDesc(op, sCollectiveType, dataType, count, rankSize);

  // 验证结果：函数应返回HCCL_E_PARA错误，因为rankSize不能为零
  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA for zero rankSize, got " << ret;
}

// ==================== CalcBroadcastCount 单元测试 ====================

// 测试用例：单输入且大小已512对齐的正常路径测试
// 测试场景：单个输入tensor大小为512字节（恰好512对齐），dataTypeSize为4
// 预期行为：blockSize=512, totalSize=512, count=128
// 测试目的：验证大小恰好对齐时count计算正确
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_SingleInputAligned512_Expect_CorrectCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=512, 对齐后blockSize=512
  SetUpMockTensorUtilsGetSize(512);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // count = 512 / 4 = 128
  EXPECT_EQ(count, 128ULL) << "Expected count 128, got " << count;
}

// 测试用例：单输入大小未对齐的正常路径测试
// 测试场景：单个输入tensor大小为100字节（小于512，需要向上对齐），dataTypeSize为4
// 预期行为：blockSize=512, totalSize=512, count=128
// 测试目的：验证大小不足512时向上对齐到512字节
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_SingleInputNotAligned_Expect_AlignedCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=100, 对齐后blockSize = (100+511)/512*512 = 512
  SetUpMockTensorUtilsGetSize(100);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // count = 512 / 4 = 128
  EXPECT_EQ(count, 128ULL) << "Expected count 128, got " << count;
}

// 测试用例：单输入大小为零的边界条件测试
// 测试场景：单个输入tensor大小为0字节，dataTypeSize为4
// 预期行为：blockSize=0, totalSize=0, count=0
// 测试目的：验证零大小tensor的边界处理
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_SingleInputZeroSize_Expect_ZeroCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockTensorUtilsGetSize(0);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  EXPECT_EQ(count, 0ULL) << "Expected count 0, got " << count;
}

// 测试用例：单输入大小恰好在512边界以下的边界条件测试
// 测试场景：单个输入tensor大小为511字节（比512少1），dataTypeSize为4
// 预期行为：blockSize=512, totalSize=512, count=128
// 测试目的：验证511字节向上对齐到512
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_SingleInput511Bytes_Expect_AlignedTo512) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=511, 对齐后blockSize = (511+511)/512*512 = 512
  SetUpMockTensorUtilsGetSize(511);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  EXPECT_EQ(count, 128ULL) << "Expected count 128, got " << count;
}

// 测试用例：单输入大小大于512且跨对齐边界的正常路径测试
// 测试场景：单个输入tensor大小为1024字节（两个512对齐块），dataTypeSize为4
// 预期行为：blockSize=1024, totalSize=1024, count=256
// 测试目的：验证大于512的字节正确对齐
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_SingleInput1024Bytes_Expect_CorrectCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=1024, 已对齐, blockSize=1024
  SetUpMockTensorUtilsGetSize(1024);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // count = 1024 / 4 = 256
  EXPECT_EQ(count, 256ULL) << "Expected count 256, got " << count;
}

// 测试用例：单输入大小513字节的对齐测试
// 测试场景：单个输入tensor大小为513字节（比512多1），dataTypeSize为4
// 预期行为：blockSize=1024, totalSize=1024, count=256
// 测试目的：验证刚好超过512边界时向上对齐到1024
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_SingleInput513Bytes_Expect_AlignedTo1024) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=513, 对齐后blockSize = (513+511)/512*512 = 1024
  SetUpMockTensorUtilsGetSize(513);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // count = 1024 / 4 = 256
  EXPECT_EQ(count, 256ULL) << "Expected count 256, got " << count;
}

// 测试用例：多个输入的正常路径测试
// 测试场景：三个输入tensor大小分别为100、200、600字节，dataTypeSize为4
// 预期行为：blockSizes=[512, 512, 1024], totalSize=2048, count=512
// 测试目的：验证多个输入的累加对齐逻辑
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_MultipleInputsWithDifferentSizes_Expect_CorrectTotalCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(3));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  EXPECT_CALL(*op, GetInputDescPtr(1)).WillOnce(Return(tensorDesc.get()));
  EXPECT_CALL(*op, GetInputDescPtr(2)).WillOnce(Return(tensorDesc.get()));

  // 100->512, 200->512, 600->1024
  SetUpMockTensorUtilsGetSizeMulti({100, 200, 600});

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // totalSize = 512 + 512 + 1024 = 2048, count = 2048 / 4 = 512
  EXPECT_EQ(count, 512ULL) << "Expected count 512, got " << count;
}

// 测试用例：多个输入均小于512且累加仍小于512
// 测试场景：三个输入tensor大小分别为100、200、150字节，dataTypeSize为2
// 预期行为：每个输入分别对齐到512，totalSize=512+512+512=1536, count=768
// 测试目的：验证每个输入独立对齐后再累加（而非先累加再对齐）
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_MultipleInputsEachAligned_Expect_SumOfAligned) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(3));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  EXPECT_CALL(*op, GetInputDescPtr(1)).WillOnce(Return(tensorDesc.get()));
  EXPECT_CALL(*op, GetInputDescPtr(2)).WillOnce(Return(tensorDesc.get()));

  SetUpMockTensorUtilsGetSizeMulti({100, 200, 150});

  u32 dataTypeSize = 2;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // totalSize = 512 + 512 + 512 = 1536, count = 1536 / 2 = 768
  EXPECT_EQ(count, 768ULL) << "Expected count 768, got " << count;
}

// 测试用例：无输入的边界条件测试
// 测试场景：算子输入数量为0，dataTypeSize为4
// 预期行为：循环不执行，totalSize=0, count=0
// 测试目的：验证零输入时函数正常返回且count为0
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_ZeroInputs_Expect_ZeroCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(0));

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  EXPECT_EQ(count, 0ULL) << "Expected count 0, got " << count;
}

// 测试用例：TensorUtils::GetSize返回失败的错误路径测试
// 测试场景：ge::TensorUtils::GetSize调用返回非GRAPH_SUCCESS
// 预期行为：函数返回HCCL_E_PARA
// 测试目的：验证GetSize失败时的错误处理分支
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_GetSizeFails_Expect_E_PARA) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockTensorUtilsGetSizeFail();

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA when GetSize fails, got " << ret;
}

// 测试用例：TensorUtils::GetSize返回失败的错误路径测试（多个输入时第一个失败）
// 测试场景：两个输入，第一个GetSize调用即返回失败
// 预期行为：函数立即返回HCCL_E_PARA，不处理第二个输入
// 测试目的：验证多输入场景下第一个失败的快速退出
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_MultiInputsFirstGetSizeFails_Expect_E_PARA) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(2));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  // GetInputDescPtr(1)不会被调用，因为第一次GetSize就失败退出

  SetUpMockTensorUtilsGetSizeFail();

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA when first GetSize fails, got " << ret;
}

// 测试用例：tensorSize溢出检查（负值int64_t转u64后超过INVALID_U64-512）
// 测试场景：tensorSize为-512（int64_t），转u64后为INVALID_U64-511，大于INVALID_U64-512
// 预期行为：函数返回HCCL_E_PARA
// 测试目的：验证tensorSize溢出检查分支
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_TensorSizeOverflow_Expect_E_PARA) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=-512 → u64(-512) = 0xFFFFFFFFFFFFFE00 > INVALID_U64-512 = 0xFFFFFFFFFFFFFDFF
  SetUpMockTensorUtilsGetSize(-512);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA for tensorSize overflow, got " << ret;
}

// 测试用例：tensorSize溢出检查（负值-1，即INVALID_U64）
// 测试场景：tensorSize为-1（int64_t），转u64后为INVALID_U64，远大于INVALID_U64-512
// 预期行为：函数返回HCCL_E_PARA
// 测试目的：验证tensorSize为最大负值时的溢出检查
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_TensorSizeNegativeMax_Expect_E_PARA) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=-1 → u64 = INVALID_U64 > INVALID_U64-512
  SetUpMockTensorUtilsGetSize(-1);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA for tensorSize=-1 overflow, got " << ret;
}

// 测试用例：totalSize累加溢出检查
// 测试场景：两个输入，第一个tensorSize为-513（int64_t），转u64后为INVALID_U64-512，
//           恰好通过第一个溢出检查（不严格大于），blockSize接近INVALID_U64；
//           第二个输入的blockSize导致totalSize+blockSize溢出
// 预期行为：函数在处理第二个输入时返回HCCL_E_PARA
// 测试目的：验证totalSize累加溢出检查分支
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_TotalSizeOverflow_Expect_E_PARA) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(2));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  EXPECT_CALL(*op, GetInputDescPtr(1)).WillOnce(Return(tensorDesc.get()));

  // 输入1: tensorSize=-513 → u64=INVALID_U64-512 (0xFFFFFFFFFFFFFDFF)
  // 检查: 0xFFFFFFFFFFFFFDFF > 0xFFFFFFFFFFFFFDFF → false（通过）
  // blockSize = (0xFFFFFFFFFFFFFDFF+511)/512*512 = 0xFFFFFFFFFFFFF800
  // totalSize = 0xFFFFFFFFFFFFF800
  // 输入2: tensorSize=-513 → blockSize = 0xFFFFFFFFFFFFF800
  // 检查: totalSize(0xFFFFFFFFFFFFF800) > INVALID_U64 - blockSize(0xFFFFFFFFFFFFF800) = 0x1FF
  // 0xFFFFFFFFFFFFF800 > 511 → true → 返回HCCL_E_PARA
  SetUpMockTensorUtilsGetSizeMulti({-513, -513});

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA for totalSize overflow, got " << ret;
}

// 测试用例：tensorSize恰好在溢出边界的分支测试
// 测试场景：tensorSize为-513（int64_t），转u64后恰好等于INVALID_U64-512
// 预期行为：通过溢出检查（不严格大于），正常计算blockSize和count
// 测试目的：验证边界值 tensorSize == INVALID_U64 - alignSize 时不触发溢出错误
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_TensorSizeAtOverflowBoundary_Expect_PassCheck) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  // tensorSize=-513 → u64=INVALID_U64-512, 检查: == INVALID_U64-512 → 不严格大于 → 通过
  // blockSize = (INVALID_U64-512+511)/512*512 = (INVALID_U64-1)/512*512 = 0xFFFFFFFFFFFFF800
  // totalSize = 0xFFFFFFFFFFFFF800
  // count = 0xFFFFFFFFFFFFF800 / 4
  SetUpMockTensorUtilsGetSize(-513);

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS at boundary, got " << ret;
  EXPECT_EQ(count, 0x3FFFFFFFFFFFFE00ULL) << "Expected boundary count, got " << count;
}

// 测试用例：不同dataTypeSize的参数验证测试
// 测试场景：tensorSize=512字节，dataTypeSize=8（FP64）
// 预期行为：blockSize=512, totalSize=512, count=64
// 测试目的：验证不同数据类型大小下count计算正确
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_DifferentDataTypeSize_Expect_CorrectCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockTensorUtilsGetSize(512);

  u32 dataTypeSize = 8;  // FP64
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // count = 512 / 8 = 64
  EXPECT_EQ(count, 64ULL) << "Expected count 64, got " << count;
}

// 测试用例：dataTypeSize为1的正常路径测试
// 测试场景：tensorSize=100字节，dataTypeSize=1（INT8）
// 预期行为：blockSize=512, totalSize=512, count=512
// 测试目的：验证dataTypeSize=1时count等于totalSize
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_DataTypeSizeOne_Expect_CountEqualsTotalSize) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockTensorUtilsGetSize(100);

  u32 dataTypeSize = 1;  // INT8
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // blockSize=512, count = 512 / 1 = 512
  EXPECT_EQ(count, 512ULL) << "Expected count 512, got " << count;
}

// 测试用例：大tensorSize的正常路径测试
// 测试场景：单个输入tensor大小为1048576字节（1MB，已512对齐），dataTypeSize为4
// 预期行为：blockSize=1048576, totalSize=1048576, count=262144
// 测试目的：验证大尺寸tensor的正确处理
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_LargeTensorSize_Expect_CorrectCount) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(1));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));

  SetUpMockTensorUtilsGetSize(1048576);  // 1MB

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_SUCCESS) << "Expected HCCL_SUCCESS, got " << ret;
  // count = 1048576 / 4 = 262144
  EXPECT_EQ(count, 262144ULL) << "Expected count 262144, got " << count;
}

// 测试用例：多个输入中第一个成功但第二个失败的错误路径测试
// 测试场景：两个输入，第一个GetSize成功（tensorSize=100），第二个GetSize失败
// 预期行为：函数在处理第二个输入时返回HCCL_E_PARA
// 测试目的：验证中间迭代失败的错误处理
TEST_F(HcomOpUtilsTest, Ut_CalcBroadcastCount_When_MultiInputsSecondGetSizeFails_Expect_E_PARA) {
  auto op = std::make_shared<MockOpDesc>();
  EXPECT_CALL(*op, GetInputsSize()).WillOnce(Return(2));
  auto tensorDesc = std::make_shared<MockTensorDesc>();
  EXPECT_CALL(*op, GetInputDescPtr(0)).WillOnce(Return(tensorDesc.get()));
  EXPECT_CALL(*op, GetInputDescPtr(1)).WillOnce(Return(tensorDesc.get()));

  // 第一次GetSize成功，第二次失败
  MOCKER(ge::TensorUtils::GetSize).ExpectCall(
      WithAny(),
      WithOut(static_cast<int64_t>(100)))
      .WillOnce(Return(ge::GRAPH_SUCCESS));
  MOCKER(ge::TensorUtils::GetSize).ExpectCall(
      WithAny(),
      WithOut(static_cast<int64_t>(0)))
      .WillOnce(Return(ge::GRAPH_FAILED));

  u32 dataTypeSize = 4;
  u64 count = 0;

  HcclResult ret = HcomOpUtils::CalcBroadcastCount(op, dataTypeSize, count);

  EXPECT_EQ(ret, HCCL_E_PARA) << "Expected HCCL_E_PARA when second GetSize fails, got " << ret;
}
