/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "macro_utils/dt_public_scope.h"
#include "llm_datadist/llm_engine.h"
#include "common/llm_ge_api.h"
#include "decoder/decoder_scheduler.h"
#include "macro_utils/dt_public_unscope.h"
#include "common/block_space_manager.h"
#include "common/llm_utils.h"
#undef private
#undef protected

#include "common/llm_notification.h"

using namespace std;
using namespace ::testing;
using ::testing::Invoke;
using ::testing::Mock;
namespace ge {
namespace {
void BuildInput(ge::Tensor &input_tensor, const std::vector<int64_t> &shape, DataType data_type) {
  auto size = GeShape(shape).GetShapeSize() * GetSizeByDataType(data_type);
  std::vector<uint8_t> data(size);
  ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, data_type);
  input_tensor.SetTensorDesc(desc);
  input_tensor.SetData(std::move(data));
}

class GeApiStub : public llm::GeApi {
 public:
  ge::Status Initialize(const std::map<ge::AscendString, ge::AscendString> &options) override {
    GELOGI("Stub Initialize");
    return ge::SUCCESS;
  }
  ge::Status Finalize() override {
    GELOGI("Stub Finalize");
    return ge::SUCCESS;
  }
  ge::Status AddGraph(uint32_t graph_id, const ge::Graph &graph,
                      const std::map<ge::AscendString, ge::AscendString> &options) override {
    return ge::SUCCESS;
  }
  ge::Status BuildGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs) override {
    GELOGI("Stub BuildGraph");
    return ge::SUCCESS;
  }
  ge::Status FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                               const std::vector<ge::Tensor> &inputs, const ge::DataFlowInfo &info,
                               const int32_t timeout) override {
    GEEVENT("Stub FeedDataFlowGraph, indices = %s", ge::ToString(indexes).c_str());
    if (inputs.size() != indexes.size()) {
      GELOGE(FAILED, "num_inputs (%zu) mismatches that of indices (%zu)", inputs.size(), indexes.size());
      return ge::FAILED;
    }
    if (indexes[0] == UINT32_MAX) {
      return ge::FAILED;
    }
    return ge::SUCCESS;
  }

  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override {
    GEEVENT("Stub FetchDataFlowGraph, indices = %s", ge::ToString(indexes).c_str());
    if (indexes == std::vector<uint32_t>{1, 3, 5, 7}) {
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 0;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t*>(&input_tensor_data), 1);
        outputs.push_back(output_tensor);
      }
      return ge::SUCCESS;
    }
    if (indexes == std::vector<uint32_t>{11, 13, 15, 17}) {
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 2;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t*>(&input_tensor_data), 1);
        outputs.push_back(output_tensor);
      }
      return ge::SUCCESS;
    }
    if (indexes == std::vector<uint32_t>{2, 4, 6, 8}) {
      for (size_t i = 0; i < indexes.size(); i++) {
        ge::Tensor output_tensor;
        int32_t input_tensor_data = 0;
        ge::TensorDesc desc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_INT32);
        output_tensor.SetTensorDesc(desc);
        output_tensor.SetData(reinterpret_cast<uint8_t*>(&input_tensor_data), 1);
        outputs.push_back(output_tensor);
      }
      return ge::SUCCESS;
    }
    for (size_t i = 0UL; i < indexes.size(); i++) {
      ge::Tensor output_tensor;
      BuildInput(output_tensor, {batch_size_, 70336}, DT_FLOAT16);
      outputs.emplace_back(output_tensor);
    }
    return ge::SUCCESS;
  }

  static int64_t batch_size_;
};

int64_t GeApiStub::batch_size_ = 4;

class TestRunner {
 public:
  void Initialize(std::shared_ptr<llm::PagedAttentionOptions> &paged_attention_options,
                  std::shared_ptr<llm::BlockSpaceManager> &block_space_manager,
                  const llm::ModelDesc &model_desc = DefaultModelDesc(4)) {
    model_desc_ = model_desc;
    EXPECT_EQ(decoder_scheduler_.Initialize(model_desc, paged_attention_options, block_space_manager), SUCCESS);
    input_tensors_.resize(model_desc_.input_shapes.size());
    for (size_t i = 0; i < input_tensors_.size(); ++i) {
      auto single_batch_shape = model_desc_.input_shapes[i];
      if (model_desc.inputs_batch_dim_index[i] != -1) {
        single_batch_shape[model_desc.inputs_batch_dim_index[i]] = 1;
      }
      BuildInput(input_tensors_[i], single_batch_shape, model_desc.input_dtypes[i]);
    }
  }

  ge::Status RunDecoderAsync(int64_t req_id, int64_t seq_len = 8) {
    llm::LLMReq req{};
    req.SetReqId(req_id);
    req.SetPromptLength(seq_len);
    req.SetPromptClusterId(0);
    req.SetDecoderClusterId(0);
    req.SetSequenceLen(seq_len);

    std::lock_guard<std::mutex> lk(mu_);
    req_id_to_notification_[req_id]= std::make_shared<llm::Notification>();
    std::vector<ge::Tensor> results;

    llm::DecoderRequest request;
    request.callback = [this, req_id](ge::Status ge_status, std::vector<ge::Tensor> &outputs) -> void {
      (void) outputs;
      req_id_to_status_[req_id] = ge_status;
      std::lock_guard<std::mutex> lk(mu_);
      auto &notification = req_id_to_notification_[req_id];
      notification->Notify();
    };
    request.input_tensor = input_tensors_;
    request.req = req;
    return decoder_scheduler_.DispatchRequest(request);
  }

  ge::Status GetResult(int64_t req_id) {
    std::shared_ptr<llm::Notification> notification;
    {
      std::lock_guard<std::mutex> lk(mu_);
      notification = req_id_to_notification_[req_id];
    }
    notification->WaitForNotification();
    notification.reset();
    std::lock_guard<std::mutex> lk(mu_);
    return req_id_to_status_[req_id];
  }

  ge::Status RunDecoder(int64_t req_id, int64_t seq_len = 8) {
    auto ret = RunDecoderAsync(req_id, seq_len);
    if (ret != ge::SUCCESS) {
      return ret;
    }

    return GetResult(req_id);
  }

  ge::Status CompleteRequest(int64_t req_id) {
    return decoder_scheduler_.CompleteRequest(req_id);
  }

  void Finalize() {
    decoder_scheduler_.Finalize();
  }

  static llm::ModelDesc DefaultModelDesc(int32_t bs = 4) {
    llm::ModelDesc model_desc;
    model_desc.batch_size = bs;
    model_desc.batch_num = 1;
    model_desc.wait_time_info.process_req_wait_time = 3000;
    model_desc.wait_time_info.nn_execute_wait_time = 1000;
    model_desc.input_shapes = {{bs, 1}, {8, bs, 1}, {bs, 1, 4096}, {bs, 1}, {bs}, {1}, {bs}};
    model_desc.input_dtypes = {DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_INT32, DT_BOOL, DT_INT32};
    model_desc.inputs_batch_dim_index = {0, 1, 0, 0, 0, -1, 0};
    model_desc.decoder_inputs_token_indices = {0, 1, 2, 3, 4, 5, 6};
    model_desc.batch_indices = {7};
    model_desc.decoder_out_token_indices = {0};
    model_desc.pull_kv_indices = {8};
    model_desc.pull_kv_out_indices = {1, 3, 5, 7};
    model_desc.merge_kv_out_indices = {2, 4, 6, 8};
    model_desc.inference_input_num = 7;
    model_desc.enable_inputs_fusion = false;
    return model_desc;
  }

  static llm::ModelDesc MultiStageModelDesc(int32_t batch_num, int32_t bs = 4) {
    llm::ModelDesc model_desc;
    model_desc.batch_size = bs;
    model_desc.batch_num = batch_num;
    model_desc.wait_time_info.process_req_wait_time = 3000;
    model_desc.wait_time_info.nn_execute_wait_time = 1000;
    model_desc.input_shapes = {{bs, 1}, {8, bs, 1}, {bs, 1, 4096}, {bs, 1}, {bs}, {1}, {bs}};
    model_desc.input_dtypes = {DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_INT32, DT_BOOL, DT_INT32};
    model_desc.inputs_batch_dim_index = {0, 1, 0, 0, 0, -1, 0};
    model_desc.decoder_inputs_token_indices = {0, 1, 2, 3, 4, 5, 6, 7};
    model_desc.batch_indices = {8};
    model_desc.decoder_out_token_indices = {0};
    model_desc.pull_kv_indices = {9};
    model_desc.pull_kv_out_indices = {1, 3, 5, 7};
    model_desc.merge_kv_out_indices = {2, 4, 6, 8};
    model_desc.enable_inputs_fusion = false;
    // 多pipeline stage, 但是不使用交错执行, 会增加control输入
    if (batch_num == 1) {
      model_desc.input_shapes.emplace_back();
      model_desc.input_dtypes.emplace_back(DT_INT8);
      model_desc.inputs_batch_dim_index.emplace_back(-1);
    }
    return model_desc;
  }

  std::mutex mu_;
  llm::DecoderScheduler decoder_scheduler_;
  llm::ModelDesc model_desc_;
  std::vector<ge::Tensor> input_tensors_;
  std::map<uint64_t, std::shared_ptr<llm::Notification>> req_id_to_notification_;
  std::map<uint64_t, Status> req_id_to_status_;
};
}  // namespace

class DecoderSchedulerTest : public ::testing::Test {
 protected:
  // 在测试类中设置一些准备工作，如果需要的话
  void SetUp() override {
    GeApiStub::batch_size_ = 4;
    llm::GeApi::instance_.reset(new GeApiStub());
  }

  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
  }
};

TEST_F(DecoderSchedulerTest, TestLlmReqQueue) {
  llm::LlmReqQueue request_queue;

  request_queue.SetCapacity(2);
  request_queue.Start();

  llm::DecoderRequest timeout_req;
  timeout_req.tp_timeout = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  timeout_req.req.req_id_ = 1;
  EXPECT_TRUE(request_queue.Push(std::move(timeout_req), 1));

  llm::DecoderRequest normal_req;
  normal_req.req.req_id_ = 2;
  normal_req.tp_timeout = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  EXPECT_TRUE(request_queue.Push(std::move(normal_req), 1));

  // queue is full
  EXPECT_FALSE(request_queue.Push(llm::DecoderRequest{}, 10));
  auto timeout_requests = request_queue.ExtractTimeoutRequests();
  EXPECT_EQ(timeout_requests.size(), 1);
  EXPECT_EQ(timeout_requests[0].req.req_id_, 1);

  llm::DecoderRequest popped_req;
  EXPECT_TRUE(request_queue.Pop(popped_req, 1000));
  EXPECT_EQ(popped_req.req.req_id_, 2);

  // queue empty
  EXPECT_FALSE(request_queue.Pop(popped_req, 10));

  llm::DecoderRequest normal_req_1;
  normal_req_1.req.req_id_ = 3;
  EXPECT_TRUE(request_queue.Push(std::move(normal_req_1), 1));

  std::vector<llm::DecoderRequest> remaining_requests;
  request_queue.Stop(remaining_requests);
  EXPECT_EQ(remaining_requests.size(), 1);
  EXPECT_EQ(remaining_requests[0].req.req_id_, 3);
}

// 测试 LLMEngine 类的 Decoder 计算
TEST_F(DecoderSchedulerTest, DispatchRequestSuccess) {
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager);
  EXPECT_EQ(test_runner.RunDecoder(1), SUCCESS);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  test_runner.Finalize();
}

// 测试 LLMEngine 类的 Decoder 计算
TEST_F(DecoderSchedulerTest, DispatchRequestSuccess_SinlgeBatch) {
  auto model_desc = TestRunner::DefaultModelDesc(1);
  GeApiStub::batch_size_ = 1;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  EXPECT_EQ(test_runner.RunDecoder(1), SUCCESS);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  test_runner.Finalize();
}

// 测试 LLMEngine 类的 Decoder 计算，包含PA
TEST_F(DecoderSchedulerTest, DispatchRequestSuccess_SinlgeBatchWithPA) {
  auto model_desc = TestRunner::DefaultModelDesc(1);
  model_desc.input_shapes = {{1, 1}, {8, 1, 1}, {1, 1, 4096}, {1, 1}, {1}, {1}, {1}, {1, 1, 2}, {1}, {1, 2}};
  model_desc.input_dtypes =
      {DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_INT32, DT_BOOL, DT_INT32, DT_INT64, DT_INT64, DT_INT32};
  model_desc.inputs_batch_dim_index = {0, 1, 0, 0, 0, -1, 0, 0, 0, 0};
  model_desc.decoder_inputs_token_indices = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  GeApiStub::batch_size_ = 1;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  paged_attention_options->enable = true;
  paged_attention_options->block_size = 16;
  paged_attention_options->blocks_num = 10;
  paged_attention_options->max_seq_len = 32;
  paged_attention_options->max_prompt_len = 100;
  block_space_manager->Init(paged_attention_options->max_prompt_len, paged_attention_options->max_seq_len,
                            paged_attention_options->blocks_num, paged_attention_options->block_size);
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  test_runner.RunDecoder(1);
  EXPECT_EQ(test_runner.RunDecoder(1, 9), SUCCESS);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  test_runner.Finalize();
}

// 测试 PA block不足
TEST_F(DecoderSchedulerTest, DispatchRequestSuccess_SinlgeBatchWithNoFreeBlock) {
  auto model_desc = TestRunner::DefaultModelDesc(1);
  model_desc.input_shapes = {{1, 1}, {8, 1, 1}, {1, 1, 4096}, {1, 1}, {1}, {1}, {1}, {1, 1, 2}, {1}, {1, 2}};
  model_desc.input_dtypes =
      {DT_INT32, DT_INT32, DT_FLOAT, DT_INT32, DT_INT32, DT_BOOL, DT_INT32, DT_INT64, DT_INT64, DT_INT32};
  model_desc.inputs_batch_dim_index = {0, 1, 0, 0, 0, -1, 0, 0, 0, 0};
  model_desc.decoder_inputs_token_indices = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  GeApiStub::batch_size_ = 1;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  paged_attention_options->enable = true;
  paged_attention_options->block_size = 8;
  paged_attention_options->blocks_num = 1;
  paged_attention_options->max_seq_len = 8;
  paged_attention_options->max_prompt_len = 100;
  block_space_manager->Init(paged_attention_options->max_prompt_len, paged_attention_options->max_seq_len,
                            paged_attention_options->blocks_num, paged_attention_options->block_size);
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  test_runner.RunDecoder(1);
  EXPECT_EQ(test_runner.RunDecoder(1, 9), ge::LLM_NO_FREE_BLOCK);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, RunMultiThread) {
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager);

  int32_t num_threads = 32;
  int32_t num_steps = 16;
  std::vector<std::thread> threads(num_threads);
  for (int32_t k = 0; k < num_threads; ++k) {
    const auto req_id = k;
    threads[k] = std::thread([&test_runner, num_steps, req_id]() {
      for (int32_t i = 0U; i < num_steps; i++) {
        EXPECT_EQ(test_runner.RunDecoder(req_id), ge::SUCCESS);
      }
      EXPECT_EQ(test_runner.CompleteRequest(req_id), ge::SUCCESS);
    });
  }

  for (auto &th : threads) {
    if (th.joinable()) {
      th.join();
    }
  }
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, RunMultiThread_PipelineExecution) {
  TestRunner test_runner;
  auto model_desc = TestRunner::MultiStageModelDesc(2);
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);

  int32_t num_threads = 32;
  int32_t num_steps = 16;
  std::vector<std::thread> threads(num_threads);
  for (int32_t k = 0; k < num_threads; ++k) {
    const auto req_id = k;
    threads[k] = std::thread([&test_runner, num_steps, req_id]() {
      for (int32_t i = 0U; i < num_steps; i++) {
        EXPECT_EQ(test_runner.RunDecoder(req_id), ge::SUCCESS);
      }
      EXPECT_EQ(test_runner.CompleteRequest(req_id), ge::SUCCESS);
    });
  }

  for (auto &th : threads) {
    if (th.joinable()) {
      th.join();
    }
  }
  test_runner.Finalize();
}

// 测试有control input的场景
TEST_F(DecoderSchedulerTest, RunMultiThread_Pipeline_DisablePipelineExecution) {
  TestRunner test_runner;
  auto model_desc = TestRunner::MultiStageModelDesc(1);
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);

  int32_t num_threads = 1;
  int32_t num_steps = 2;
  std::vector<std::thread> threads(num_threads);
  for (int32_t k = 0; k < num_threads; ++k) {
    const auto req_id = k;
    threads[k] = std::thread([&test_runner, num_steps, req_id]() {
      for (int32_t i = 0U; i < num_steps; i++) {
        EXPECT_EQ(test_runner.RunDecoder(req_id), ge::SUCCESS);
      }
      EXPECT_EQ(test_runner.CompleteRequest(req_id), ge::SUCCESS);
    });
  }

  for (auto &th : threads) {
    if (th.joinable()) {
      th.join();
    }
  }
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, WaitBatchReadyTimeout) {
  auto model_desc = TestRunner::DefaultModelDesc();
  model_desc.wait_time_info.process_req_wait_time = 100;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  EXPECT_EQ(test_runner.RunDecoder(1), SUCCESS);
  // wait request 1 timeout
  EXPECT_EQ(test_runner.RunDecoder(2), LLM_WAIT_PROC_TIMEOUT);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  EXPECT_EQ(test_runner.RunDecoder(2), SUCCESS);
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, WaitIdleBatchTimeout) {
  auto model_desc = TestRunner::DefaultModelDesc();
  model_desc.wait_time_info.process_req_wait_time = 100;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);

  // 清除idle batch
  test_runner.decoder_scheduler_.batch_states_.front().idle_batch_indices_.requests_.clear();
  EXPECT_EQ(test_runner.RunDecoder(1), LLM_WAIT_PROC_TIMEOUT);
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, TimeoutInRequestQueue) {
  auto model_desc = TestRunner::DefaultModelDesc();
  model_desc.wait_time_info.process_req_wait_time = 1000;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);

  // 清除idle batch, 使request阻塞在同步KV线程, 令Pop不被调度
  test_runner.decoder_scheduler_.batch_states_.front().idle_batch_indices_.requests_.clear();
  test_runner.RunDecoderAsync(1);

  // 减少req2的超时时间, 使其在队列中超时
  test_runner.decoder_scheduler_.wait_time_info_.process_req_wait_time = 100;
  EXPECT_EQ(test_runner.RunDecoder(2), LLM_WAIT_PROC_TIMEOUT);

  llm::DecoderRequest idle_batch_index;
  idle_batch_index.batch_index = 0;
  // 解锁request 1
  test_runner.decoder_scheduler_.batch_states_.front().idle_batch_indices_.requests_.emplace_back(std::move(idle_batch_index));
  EXPECT_EQ(test_runner.GetResult(1), ge::SUCCESS);
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, DoNotPullKv) {
  auto model_desc = TestRunner::DefaultModelDesc();
  model_desc.pull_kv_out_indices.clear();
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  EXPECT_EQ(test_runner.RunDecoder(1), SUCCESS);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, PullKvFailed_NotExist) {
  auto model_desc = TestRunner::DefaultModelDesc();
  model_desc.pull_kv_out_indices = {11, 13, 15, 17};
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  EXPECT_EQ(test_runner.RunDecoder(1), LLM_KV_CACHE_NOT_EXIST);
  EXPECT_EQ(test_runner.CompleteRequest(1), SUCCESS);
  test_runner.Finalize();
}

TEST_F(DecoderSchedulerTest, FinalizeWhileBatchNonEmpty) {
  auto model_desc = TestRunner::DefaultModelDesc();
  model_desc.wait_time_info.process_req_wait_time = 100;
  TestRunner test_runner;
  std::shared_ptr<llm::PagedAttentionOptions> paged_attention_options = ge::MakeShared<llm::PagedAttentionOptions>();
  std::shared_ptr<llm::BlockSpaceManager> block_space_manager = ge::MakeShared<llm::BlockSpaceManager>();
  test_runner.Initialize(paged_attention_options, block_space_manager, model_desc);
  EXPECT_EQ(test_runner.RunDecoder(1), SUCCESS);
  // wait request 1 timeout
  EXPECT_EQ(test_runner.RunDecoderAsync(2), SUCCESS);
  test_runner.Finalize();
  EXPECT_EQ(test_runner.GetResult(2), LLM_ENGINE_FINALIZED);
}
}  // namespace ge
