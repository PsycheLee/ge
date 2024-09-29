/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <vector>
#include <gtest/gtest.h>
#include "decoder/batch_manager.h"

namespace ge {
class BatchManagerTest : public ::testing::Test {
 protected:
  static std::vector<ge::Tensor> BuildTensors(const llm::ModelDesc &model_desc) {
    std::vector<ge::Tensor> tensors;
    tensors.resize(model_desc.input_shapes.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      auto single_batch_shape = model_desc.input_shapes[i];
      if (model_desc.inputs_batch_dim_index[i] != -1) {
        single_batch_shape[model_desc.inputs_batch_dim_index[i]] = 1;
      }
      BuildInput(tensors[i], single_batch_shape, model_desc.input_dtypes[i]);
    }
    return tensors;
  }

  static void BuildInput(ge::Tensor &input_tensor, const std::vector<int64_t> &shape, DataType data_type) {
    auto size = GeShape(shape).GetShapeSize() * GetSizeByDataType(data_type);
    std::vector<uint8_t> data(size);
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, data_type);
    input_tensor.SetTensorDesc(desc);
    input_tensor.SetData(std::move(data));
  }

  static llm::ModelDesc DefaultModelDesc() {
    llm::ModelDesc model_desc;
    model_desc.batch_size = 4;
    model_desc.input_shapes = {{4, 1}, {8, 4, 1}, {4, 1, 4096}, {4, 1}, {4}, {1}, {4}};
    model_desc.input_dtypes = {DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_INT32, DT_BOOL, DT_INT32};
    model_desc.inputs_batch_dim_index = {0, 1, 0, 0, 0, -1, 0};
    return model_desc;
  }
};

TEST_F(BatchManagerTest, BatchInputAssembler_TensorSizeOverflow) {
  llm::BatchInputAssembler batch_input_assembler;
  auto model_desc = DefaultModelDesc();
  model_desc.input_shapes[0] = {INT64_MAX, 2};
  EXPECT_EQ(batch_input_assembler.Initialize(model_desc), PARAM_INVALID);
}

TEST_F(BatchManagerTest, BatchInputAssembler) {
  llm::BatchInputAssembler batch_input_assembler;
  const auto &model_desc = DefaultModelDesc();
  batch_input_assembler.Initialize(model_desc);
  auto input_tensors = BuildTensors(model_desc);
  for (int32_t i = 0; i < model_desc.batch_size; ++i) {
    // batch dim = 0
    auto &tensor0 = input_tensors[0];  // {1, 1}
    auto *data_0 = reinterpret_cast<int32_t *>(tensor0.GetData());
    data_0[0] = i + 1;

    // batch dim = 1
    auto &tensor1 = input_tensors[1];  // {8, 1, 1}
    auto *data_1 = reinterpret_cast<int32_t *>(tensor1.GetData());
    for (int32_t k = 0; k < 8; ++k) {
      data_1[k] = 10 * i + k;
    }

    // batch dim = -1
    auto &tensor_5 = input_tensors[5];
    auto *data_5 = reinterpret_cast<int32_t *>(tensor_5.GetData());
    data_5[0] = 666;

    batch_input_assembler.AssembleInput(input_tensors, i);
  }

  const auto &batch_inputs = batch_input_assembler.GetInputTensors();
  // batch dim = 0
  const auto &batch_input_0 = batch_inputs[0];
  const auto *data_0 = reinterpret_cast<const int32_t *>(batch_input_0.GetData());
  EXPECT_EQ(std::vector<int32_t>(data_0, data_0 + 4), (std::vector<int32_t>{1, 2, 3, 4}));

  // batch dim = 1
  const auto &batch_input_1 = batch_inputs[1];  // {8, 4, 1}
  const auto *data_1 = reinterpret_cast<const int32_t *>(batch_input_1.GetData());
  std::vector<int32_t> expected_value {
      0, 10, 20, 30,
      1, 11, 21, 31,
      2, 12, 22, 32,
      3, 13, 23, 33,
      4, 14, 24, 34,
      5, 15, 25, 35,
      6, 16, 26, 36,
      7, 17, 27, 37
  };
  EXPECT_EQ(std::vector<int32_t>(data_1, data_1 + 32), expected_value);

  // batch dim = -1
  const auto &batch_input_5 = batch_inputs[5];
  const auto *data_5 = reinterpret_cast<const int32_t *>(batch_input_5.GetData());
  EXPECT_EQ(*data_5, 666);
}

TEST_F(BatchManagerTest, GetRequestIdsInWaiting) {
  const auto &model_desc = DefaultModelDesc();
  llm::BatchManager batch_manager;
  batch_manager.Initialize(model_desc);
  auto input_tensors = BuildTensors(model_desc);
  llm::DecoderRequest request_1;
  request_1.req.SetReqId(1);
  request_1.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(0, request_1), ge::SUCCESS);

  llm::DecoderRequest request_2;
  request_2.req.SetReqId(2);
  request_2.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(1, request_2), ge::SUCCESS);

  std::vector<llm::DecoderRequest> batched_request;
  EXPECT_EQ(batch_manager.GetRequestIdsInWaiting(), "[]");
  EXPECT_TRUE(batch_manager.CollectCurrentBatch(batched_request));
  EXPECT_EQ(batch_manager.GetRequestIdsInWaiting(), "[1, 2]");

  llm::DecoderRequest request_1_step_2;
  request_1.req.SetReqId(1);
  request_1.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(0, request_1), ge::SUCCESS);
  EXPECT_EQ(batch_manager.GetRequestIdsInWaiting(), "[2]");

  std::vector<llm::DecoderRequest> unprocessed_requests;
  batch_manager.Finalize(unprocessed_requests);
  EXPECT_EQ(unprocessed_requests.size(), 1);
  EXPECT_EQ(unprocessed_requests[0].req.GetReqId(), 1);
}

TEST_F(BatchManagerTest, GetIdleBatchIndex) {
  const auto &model_desc = DefaultModelDesc();
  const auto &input_tensors = BuildTensors(model_desc);
  llm::BatchManager batch_manager;
  batch_manager.Initialize(model_desc);

  int32_t batch_index = -1;
  EXPECT_TRUE(batch_manager.WaitIdleBatchIndex(batch_index, 1));
  EXPECT_EQ(batch_index, 0);
  llm::DecoderRequest request;
  request.req.SetReqId(1);
  request.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(batch_index, request), SUCCESS);

  EXPECT_TRUE(batch_manager.WaitIdleBatchIndex(batch_index, 1));
  EXPECT_EQ(batch_index, 1);
  request.req.SetReqId(2);
  request.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(batch_index, request), SUCCESS);

  EXPECT_TRUE(batch_manager.WaitIdleBatchIndex(batch_index, 1));
  EXPECT_EQ(batch_index, 2);
  request.req.SetReqId(3);
  request.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(batch_index, request), SUCCESS);

  EXPECT_TRUE(batch_manager.WaitIdleBatchIndex(batch_index, 1));
  EXPECT_EQ(batch_index, 3);
  request.req.SetReqId(4);
  request.input_tensor = input_tensors;
  EXPECT_EQ(batch_manager.OccupyBatch(batch_index, request), SUCCESS);

  EXPECT_FALSE(batch_manager.WaitIdleBatchIndex(batch_index, 1));
  batch_manager.CompleteRequest(3);
  EXPECT_TRUE(batch_manager.WaitIdleBatchIndex(batch_index, 1));
  EXPECT_EQ(batch_index, 2);
}
}  // namespace ge
