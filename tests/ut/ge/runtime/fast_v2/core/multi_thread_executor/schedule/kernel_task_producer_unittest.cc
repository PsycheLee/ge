/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "core/executor/multi_thread_topological/executor/schedule/producer/task_producer_factory.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/task_producer_type.h"
#include "core/executor/multi_thread_topological/executor/schedule/config/task_producer_config.h"
#include "core/executor/multi_thread_topological/executor/schedule/task/task_package.h"
#include "core/executor_error_code.h"
#include "fake_execution_data.h"

using namespace gert;

class KernelTaskProducerUnitTest : public testing::Test {
  void SetUp() override {
    KernelSpy::GetInstance().Clear();
  }
};

TEST_F(KernelTaskProducerUnitTest, should_run_all_kernel_for_two_nodes) {
  FakeExecutionData executionData(10);
  executionData.Chain({0, 1}).StartNodes({0});
  auto producer = TaskProducerFactory::GetInstance().Create(TaskProducerConfig{TaskProducerType::KERNEL, 10});
  producer->Prepare(executionData.Data());
  producer->StartUp();
  TaskPackage package = producer->Produce();
  ASSERT_EQ(package.size(), 1);
  TaskRun(package);
  KERNEL_RUN_EXPECT(0);
  producer->Recycle(package);
  package = producer->Produce();
  TaskRun(package);
  KERNEL_RUN_EXPECT(1);
  producer->Recycle(package);
  delete producer;
}

TEST_F(KernelTaskProducerUnitTest, should_run_all_kernel_for_two_nodes_failed) {
  FakeExecutionData executionData(10);
  executionData.Chain({0, 1}).StartNodes({0});
  executionData.FuncFailed(1, kStatusFailed);
  auto producer = TaskProducerFactory::GetInstance().Create(TaskProducerConfig{TaskProducerType::KERNEL, 10});
  producer->Prepare(executionData.Data());
  producer->StartUp();
  TaskPackage package = producer->Produce();
  ASSERT_EQ(package.size(), 1);
  TaskRun(package);
  KERNEL_RUN_EXPECT(0);
  producer->Recycle(package);
  package = producer->Produce();
  TaskRun(package);
  ASSERT_NE(producer->Recycle(package), ge::SUCCESS);
  producer->Dump();
  delete producer;
}

TEST_F(KernelTaskProducerUnitTest, run_two_node_end_of_sequence) {
  FakeExecutionData executionData(10);
  executionData.Chain({0}).StartNodes({0});
  executionData.FuncEndOfSequence(1, ge::END_OF_SEQUENCE);
  auto producer = TaskProducerFactory::GetInstance().Create(TaskProducerConfig{TaskProducerType::KERNEL, 10});
  producer->Prepare(executionData.Data());
  producer->StartUp();
  TaskPackage package = producer->Produce();
  ASSERT_EQ(package.size(), 1);
  TaskRun(package);
  KERNEL_RUN_EXPECT(0);
  ASSERT_EQ(producer->Recycle(package), ge::SUCCESS);
  package = producer->Produce();
  TaskRun(package);
  ASSERT_NE(producer->Recycle(package), ge::END_OF_SEQUENCE);
  producer->Dump();
  delete producer;
}

TEST_F(KernelTaskProducerUnitTest, should_run_all_kernel_for_two_chains) {
  FakeExecutionData executionData(10);
  executionData.Chain({3, 7, 6}).Chain({5, 8, 9}).StartNodes({3, 5});
  auto producer = TaskProducerFactory::GetInstance().Create(TaskProducerConfig{TaskProducerType::KERNEL, 10});
  producer->Prepare(executionData.Data());
  producer->StartUp();
  TaskPackage package = producer->Produce();
  ASSERT_EQ(package.size(), 2);
  TaskRun(package);
  KERNEL_RUN_EXPECT(3, 5);
  producer->Recycle(package);
  package = producer->Produce();
  TaskRun(package);
  KERNEL_RUN_EXPECT(7, 8);
  producer->Recycle(package);
  package = producer->Produce();
  TaskRun(package);
  KERNEL_RUN_EXPECT(6, 9);
  producer->Recycle(package);
  delete producer;
}

TEST_F(KernelTaskProducerUnitTest, fetch_task_three_times_success) {
  FakeExecutionData executionData(10);
  executionData.Chain({3, 7, 6}).Chain({5, 8, 9}).StartNodes({3, 5});
  auto producer = TaskProducerFactory::GetInstance().Create(TaskProducerConfig{TaskProducerType::KERNEL, 10});
  producer->Prepare(executionData.Data());
  producer->StartUp();
  // step1
  TaskPackage package = producer->Produce();
  ASSERT_EQ(package.size(), 2);
  TaskRun(package);
  KERNEL_RUN_EXPECT(3, 5);
  producer->Recycle(package);

  // step2
  package = producer->Produce();
  ASSERT_EQ(package.size(), 2);
  TaskRun(package);
  KERNEL_RUN_EXPECT(7, 8);
  producer->Recycle(package);

  // step3
  package = producer->Produce();
  ASSERT_EQ(package.size(), 2);
  TaskRun(package);
  KERNEL_RUN_EXPECT(6, 9);
  producer->Recycle(package);

  package = producer->Produce();
  ASSERT_EQ(package.size(), 0);
  delete producer;
}

TEST_F(KernelTaskProducerUnitTest, should_run_all_kernel_but_one_kernel_failed_for_three_chains) {
  FakeExecutionData executionData(10);
  executionData.Chain({1, 4, 7}).Chain({2, 5, 8}).Chain({3, 6, 9}).StartNodes({1, 2, 3});
  executionData.FuncFailed(4, kStatusFailed);
  auto producer = TaskProducerFactory::GetInstance().Create(TaskProducerConfig{TaskProducerType::KERNEL, 10});
  producer->Prepare(executionData.Data());
  producer->StartUp();
  TaskPackage package = producer->Produce();
  ASSERT_EQ(package.size(), 3);
  TaskRun(package);
  KERNEL_RUN_EXPECT(1, 2, 3);
  producer->Recycle(package);
  package = producer->Produce();
  TaskRun(package);
  KERNEL_RUN_EXPECT(5, 6);
  producer->Recycle(package);
  ASSERT_EQ(package.size(), 0);
  delete producer;
}
