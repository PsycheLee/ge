/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <vector>
#include <fstream>
#include <gtest/gtest.h>
#include "llm_engine_test_helper.h"
#include "prompt/prompt_manager.h"

using namespace std;
using namespace ::testing;

namespace ge {
class PromptManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    llm::GeApi::instance_.reset(new DefaultGeApiStub());
  }

  void TearDown() override {
    llm::GeApi::instance_->Finalize();
  }
};

TEST_F(PromptManagerTest, InvalidShape) {
  llm::PromptBatchState batch_state;
  llm::ModelIoDesc model_io_desc;
  model_io_desc.input_shapes = {{-1, 2, -1}};
  model_io_desc.input_dtypes = {DT_INT32};
  model_io_desc.inputs_batch_dim_index = {1};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), LLM_PARAM_INVALID);

  model_io_desc.input_shapes = {{3, 2, 2, -1, -1}};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), LLM_PARAM_INVALID);

  model_io_desc.input_shapes = {{3, 2, -2}};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), LLM_PARAM_INVALID);
}

TEST_F(PromptManagerTest, MergeInputs) {
  llm::PromptBatchState batch_state;
  llm::ModelIoDesc model_io_desc;
  auto bs = 4;
  auto seq_len = -1;
  model_io_desc.batch_size = bs;
  model_io_desc.input_shapes = {{bs, seq_len}};
  model_io_desc.input_dtypes = {DT_INT32};
  model_io_desc.inputs_batch_dim_index = {0};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), SUCCESS);

  auto make_req = [] (int64_t seq_len) -> llm::RunArgs {
    llm::RunArgs run_args;
    run_args.req.SetPromptLength(seq_len);
    Tensor tensor;
    llm::LLMUtils::BuildInput(tensor, {1, seq_len}, 1 * seq_len * 4);
    auto *data = reinterpret_cast<int32_t *>(tensor.GetData());
    for (int i = 0; i < seq_len; ++i) {
      data[i] = i;
    }
    run_args.input_tensor = {tensor};
    return run_args;
  };
  batch_state.Add(make_req(8));
  batch_state.Add(make_req(16));
  batch_state.Add(make_req(12));

  ASSERT_EQ(batch_state.PrepareInputs(), SUCCESS);
  const auto &merged_tensor = batch_state.MutableInputTensors()[0];
  auto *data = reinterpret_cast<const int32_t *>(merged_tensor.GetData());
  std::vector<int32_t> req_data_0(data, data + 16);
  std::vector<int32_t> req_data_1(data + 16, data + 32);
  std::vector<int32_t> req_data_2(data + 32, data + 48);
  std::vector<int32_t> req_data_3(data + 48, data + 64);

  EXPECT_EQ(req_data_0, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(req_data_1, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}));
  EXPECT_EQ(req_data_2, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 0, 0}));
  EXPECT_EQ(req_data_3, (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
}

TEST_F(PromptManagerTest, MergeInputs_1) {
  llm::PromptBatchState batch_state;
  llm::ModelIoDesc model_io_desc;
  auto bs = 4;
  auto seq_len = -1;
  model_io_desc.batch_size = bs;
  model_io_desc.input_shapes = {{2, bs, seq_len}};
  model_io_desc.input_dtypes = {DT_INT32};
  model_io_desc.inputs_batch_dim_index = {1};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), SUCCESS);

  auto make_req = [] (int64_t seq_len, int32_t offset) -> llm::RunArgs {
    llm::RunArgs run_args;
    run_args.req.SetPromptLength(seq_len);
    Tensor tensor;
    llm::LLMUtils::BuildInput(tensor, {2, 1, seq_len}, 2 * seq_len * 4);
    auto *data = reinterpret_cast<int32_t *>(tensor.GetData());
    for (int i = 0; i < 2 * seq_len; ++i) {
      data[i] = offset + i;
    }
    run_args.input_tensor = {tensor};
    return run_args;
  };
  batch_state.Add(make_req(4, 0));
  batch_state.Add(make_req(8, 100));
  batch_state.Add(make_req(6, 200));

  ASSERT_EQ(batch_state.PrepareInputs(), SUCCESS);
  const auto &merged_tensor = batch_state.MutableInputTensors()[0];
  auto *data = reinterpret_cast<const int32_t *>(merged_tensor.GetData());
  std::vector<int32_t> req_data_0(data, data + 2 * 4 * 8);
  std::vector<int32_t> expected
      {0, 1, 2, 3, 0, 0, 0, 0,
       100, 101, 102, 103, 104, 105, 106, 107,
       200, 201, 202, 203, 204, 205, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0,
       4, 5, 6, 7, 0, 0, 0, 0,
       108, 109, 110, 111, 112, 113, 114, 115,
       206, 207, 208, 209, 210, 211, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0};
  EXPECT_EQ(req_data_0, expected);
}

TEST_F(PromptManagerTest, MergeInputs_2) {
  llm::PromptBatchState batch_state;
  llm::ModelIoDesc model_io_desc;
  auto bs = 4;
  auto seq_len = -1;
  model_io_desc.batch_size = bs;
  model_io_desc.input_shapes = {{bs, seq_len, seq_len}};
  model_io_desc.input_dtypes = {DT_INT32};
  model_io_desc.inputs_batch_dim_index = {0};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), SUCCESS);

  auto make_req = [](int64_t seq_len, int32_t offset) -> llm::RunArgs {
    llm::RunArgs run_args;
    run_args.req.SetPromptLength(seq_len);
    Tensor tensor;
    llm::LLMUtils::BuildInput(tensor, {1, seq_len, seq_len}, seq_len * seq_len * 4);
    auto *data = reinterpret_cast<int32_t *>(tensor.GetData());
    for (int i = 0; i < seq_len * seq_len; ++i) {
      data[i] = offset + i;
    }
    run_args.input_tensor = {tensor};
    return run_args;
  };

  batch_state.Add(make_req(4, 0));
  batch_state.Add(make_req(8, 100));
  batch_state.Add(make_req(6, 200));

  ASSERT_EQ(batch_state.PrepareInputs(), SUCCESS);
  const auto &merged_tensor = batch_state.MutableInputTensors()[0];
  auto *data = reinterpret_cast<const int32_t *>(merged_tensor.GetData());
  std::vector<int32_t> req_data_0(data, data + 64);
  std::vector<int32_t> req_data_1(data + 64, data + 128);
  std::vector<int32_t> req_data_2(data + 128, data + 192);
  std::vector<int32_t> req_data_3(data + 192, data + 256);

  std::vector<int32_t> expected_0{0, 1, 2, 3, 0, 0, 0, 0,
                                  4, 5, 6, 7, 0, 0, 0, 0,
                                  8, 9, 10, 11, 0, 0, 0, 0,
                                  12, 13, 14, 15, 0, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<int32_t> expected_1{100, 101, 102, 103, 104, 105, 106, 107,
                                  108, 109, 110, 111, 112, 113, 114, 115,
                                  116, 117, 118, 119, 120, 121, 122, 123,
                                  124, 125, 126, 127, 128, 129, 130, 131,
                                  132, 133, 134, 135, 136, 137, 138, 139,
                                  140, 141, 142, 143, 144, 145, 146, 147,
                                  148, 149, 150, 151, 152, 153, 154, 155,
                                  156, 157, 158, 159, 160, 161, 162, 163};
  std::vector<int32_t> expected_2{200, 201, 202, 203, 204, 205, 0, 0,
                                  206, 207, 208, 209, 210, 211, 0, 0,
                                  212, 213, 214, 215, 216, 217, 0, 0,
                                  218, 219, 220, 221, 222, 223, 0, 0,
                                  224, 225, 226, 227, 228, 229, 0, 0,
                                  230, 231, 232, 233, 234, 235, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<int32_t> expected_3(64, 0);
  EXPECT_EQ(req_data_0, expected_0);
  EXPECT_EQ(req_data_1, expected_1);
  EXPECT_EQ(req_data_2, expected_2);
  EXPECT_EQ(req_data_3, expected_3);
}

TEST_F(PromptManagerTest, MergeInputs_3) {
  llm::PromptBatchState batch_state;
  llm::ModelIoDesc model_io_desc;
  auto bs = 4;
  model_io_desc.batch_size = bs;
  model_io_desc.input_shapes = {{1}};
  model_io_desc.input_dtypes = {DT_INT32};
  model_io_desc.inputs_batch_dim_index = {-1};
  ASSERT_EQ(batch_state.Initialize(model_io_desc), SUCCESS);

  auto make_req = [](int64_t seq_len) -> llm::RunArgs {
    llm::RunArgs run_args;
    run_args.req.SetPromptLength(seq_len);
    Tensor tensor;
    llm::LLMUtils::BuildInput(tensor, {1}, 4);
    auto *data = reinterpret_cast<int32_t *>(tensor.GetData());
    data[0] = 666;
    run_args.input_tensor = {tensor};
    return run_args;
  };
  batch_state.Add(make_req(4));
  batch_state.Add(make_req(8));
  batch_state.Add(make_req(6));

  ASSERT_EQ(batch_state.PrepareInputs(), SUCCESS);
  const auto &merged_tensor = batch_state.MutableInputTensors()[0];
  EXPECT_EQ(merged_tensor.GetTensorDesc().GetShape().GetDims(), (std::vector<int64_t>{1}));
  auto *data = reinterpret_cast<const int32_t *>(merged_tensor.GetData());
  EXPECT_EQ(data[0], 666);
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_AutoBatching) {
  auto bs = 2;
  auto seq_len = -1;
  // input_ids: bs, -1
  // expert_ids: 8, bs, -1
  // mask: bs, -1, -1
  // position_ids: bs, -1
  // init_reset: 1
  // batch_valid_len: -1
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};
  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .Role(llm::RoleType::kPrompt).Build();
  options[llm::LLM_OPTION_MODEL_INPUTS_PADDING] = "0:128;1:0;2:0;3:128";
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  std::vector<int64_t> seq_len_list{100, 128, 136, 140, 100, 128, 136, 140};
  std::vector<std::thread> threads(8);
  for (size_t k = 0; k < threads.size(); ++k) {
    threads[k] = std::thread([k, &seq_len_list, &input_dtypes, &llm_engine]() {
      auto bs = 1;
      auto seq_len = seq_len_list[k];
      std::vector<std::vector<int64_t>>
          input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
      std::vector<ge::Tensor> inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes,
                                                                                  input_dtypes);
      auto req = LlmEngineRequestBuilder::BuildLlmReq(k, seq_len_list[k]);
      std::vector<Tensor> outputs;
      EXPECT_EQ(llm_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
    });
  }
  for (auto &th : threads) {
    th.join();
  }
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_AutoBatching_Prefix) {
  auto bs = 2;
  auto seq_len = -1;
  // input_ids: bs, -1
  // expert_ids: 8, bs, -1
  // mask: bs, -1, -1
  // position_ids: bs, -1
  // init_reset: 1
  // batch_valid_len: -1
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};
  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .Role(llm::RoleType::kPrompt).Build();
  options[llm::LLM_OPTION_MODEL_INPUTS_PADDING] = "0:128;1:0;2:0;3:128";
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  std::vector<int64_t> seq_len_list{100, 128, 136, 140, 100, 128, 136, 140};
  std::vector<std::thread> threads(8);
  for (size_t k = 0; k < threads.size(); ++k) {
    threads[k] = std::thread([k, &seq_len_list, &input_dtypes, &llm_engine]() {
      auto bs = 1;
      auto seq_len = seq_len_list[k];
      std::vector<std::vector<int64_t>>
          input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
      std::vector<ge::Tensor> inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes,
                                                                                  input_dtypes);
      auto req = LlmEngineRequestBuilder::BuildLlmReq(k, seq_len_list[k]);
      req.SetPrefixId(k);
      req.SetReqId(UINT64_MAX);
      std::vector<Tensor> outputs;
      EXPECT_EQ(llm_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
    });
  }
  for (auto &th : threads) {
    th.join();
  }
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_AutoBatching_2Stage) {
  auto bs = 2;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};
  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .Role(llm::RoleType::kPrompt).NumStages(2).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  std::vector<int64_t> seq_len_list{100, 128, 136, 140, 100, 128, 136, 140};
  std::vector<std::thread> threads(8);
  for (size_t k = 0; k < threads.size(); ++k) {
    threads[k] = std::thread([k, &seq_len_list, &input_dtypes, &llm_engine]() {
      auto bs = 1;
      auto seq_len = seq_len_list[k];
      std::vector<std::vector<int64_t>>
          input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
      std::vector<ge::Tensor> inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes,
                                                                                  input_dtypes);
      auto req = LlmEngineRequestBuilder::BuildLlmReq(k, seq_len_list[k]);
      std::vector<Tensor> outputs;
      EXPECT_EQ(llm_engine.RunPrompt(req, inputs, outputs), ge::SUCCESS);
    });
  }
  for (auto &th : threads) {
    th.join();
  }
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_ManualBatching) {
  auto bs = -1;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .BatchMode("manual").Role(llm::RoleType::kPrompt).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2}, {100, 200});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::SUCCESS);

  auto llm_reqs2 = LlmEngineRequestBuilder::BuildLlmReqs({3, 4}, {300, 400});
  outputs.clear();
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs2, inputs, outputs), ge::SUCCESS);
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_ManualBatching_Prefix) {
  auto bs = 2;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .BatchMode("manual").Role(llm::RoleType::kPrompt).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto prefix_reqs = LlmEngineRequestBuilder::BuildLlmReqs({UINT64_MAX, UINT64_MAX}, {100, 200});
  prefix_reqs[0].SetPrefixId(1);
  prefix_reqs[1].SetPrefixId(2);
  EXPECT_EQ(llm_engine.PreloadPromptPrefix(prefix_reqs[0], inputs), ge::SUCCESS);
  EXPECT_EQ(llm_engine.PreloadPromptPrefix(prefix_reqs[1], inputs), ge::SUCCESS);

  std::vector<ge::Tensor> outputs;
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({3, 4}, {300, 400});
  llm_reqs[0].SetPrefixId(1);
  llm_reqs[1].SetPrefixId(2);
  outputs.clear();
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::SUCCESS);
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_ManualBatching_InvalidParam) {
  auto bs = -1;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .BatchMode("manual").Role(llm::RoleType::kPrompt).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2, 3}, {100, 200, 300});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::FAILED);
}

TEST_F(PromptManagerTest, RunPrompt_MultiBatch_ManualBatching_InvalidParam2) {
  auto bs = 2;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>>
      input_shapes{{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
      .InputDataTypes(input_dtypes)
      .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
      .BatchMode("manual").Role(llm::RoleType::kPrompt).Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 1;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1}, {100});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::FAILED);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1, 2, 3}, {100, 200, 300});
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::LLM_PARAM_INVALID);
}

TEST_F(PromptManagerTest, RunPrompt_Check_Dtype) {
  auto bs = 2;
  auto seq_len = -1;
  std::vector<std::vector<int64_t>> input_shapes{
      {bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  std::vector<DataType> input_dtypes{DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};

  LlmEngineOptionBuilder builder;
  auto options = builder.InputShapes(input_shapes)
                     .InputDataTypes(input_dtypes)
                     .InputBatchDimIndices({0, 1, 0, 0, -1, 0})
                     .BatchMode("manual")
                     .Role(llm::RoleType::kPrompt)
                     .Build();
  llm::LLMEngine llm_engine(1);
  ASSERT_EQ(llm_engine.LLMEngineInitializeV2(builder.GetModelTypeToModelBufferDatas(), options), SUCCESS);

  bs = 2;
  seq_len = 200;
  input_shapes = {{bs, seq_len}, {8, bs, seq_len}, {bs, seq_len, seq_len}, {bs, seq_len}, {1}, {bs}};
  input_dtypes = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_INT32, DT_BOOL, DT_INT32};
  auto inputs = LlmEngineRequestBuilder::BuildInputTensors(input_shapes, input_dtypes);
  auto llm_reqs = LlmEngineRequestBuilder::BuildLlmReqs({1}, {100});
  std::vector<ge::Tensor> outputs;
  EXPECT_EQ(llm_engine.RunPrompt(llm_reqs, inputs, outputs), ge::FAILED);
}
}  // namespace ge
