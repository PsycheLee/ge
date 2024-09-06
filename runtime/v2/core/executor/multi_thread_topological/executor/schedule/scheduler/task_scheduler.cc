/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "task_scheduler.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/task_producer.h"
#include "core/executor/multi_thread_topological/executor/schedule/task/exec_task.h"
#include "common/checker.h"
#include "core/executor_error_code.h"
#include "securectype.h"

namespace gert {
TaskScheduler::TaskScheduler(TaskProducer &producer) : task_producer_(&producer) {
  worker_group_index_.fill(ExecTaskType::NORMAL);

  for (size_t i = 0; i < static_cast<size_t>(ExecTaskType::MAX); i++) {
    worker_groups_.emplace_back(ExecTaskType(i));
  }
}

TaskScheduler::~TaskScheduler() {
  (void)StopWorkers();
}

ge::Status TaskScheduler::AddWorker(TaskWorker &worker, ExecTaskType type) {
  GE_ASSERT_TRUE(type < ExecTaskType::MAX);

  worker_groups_[static_cast<size_t>(type)].Add(worker);
  worker_group_index_[static_cast<size_t>(type)] = type;
  return ge::SUCCESS;
}

ge::Status TaskScheduler::LaunchWorkers() {
  if (has_launched_) {
    return ge::SUCCESS;
  }

  for (auto &workerGroup : worker_groups_) {
    if (workerGroup.Start()) {
      has_launched_ = true;
    }
  }
  return has_launched_ ? ge::SUCCESS : ge::FAILED;
}

ge::Status TaskScheduler::StopWorkers() {
  for (size_t i = 0; i < static_cast<size_t>(ExecTaskType::MAX); i++) {
    TaskPackage completed_tasks;
    for (auto &worker_group : worker_groups_) {
      worker_group.WakeupWorkers();
      worker_group.WaitDoneAndStop(completed_tasks);
    }
    if (completed_tasks.size() > 0) {
      total_completed_count_ += completed_tasks.size();
      GE_ASSERT_SUCCESS(task_producer_->Recycle(completed_tasks));
    }
  }
  has_launched_ = false;
  return ge::SUCCESS;
}

ge::Status TaskScheduler::WakeupWorkers() {
  for (auto &worker_group : worker_groups_) {
    worker_group.WakeupWorkers();
  }
  return ge::SUCCESS;
}

ge::Status TaskScheduler::SleepWorkers() {
  for (auto &worker_group : worker_groups_) {
    worker_group.SleepWorkers();
  }
  return ge::SUCCESS;
}

bool TaskScheduler::ExecuteTasks(TaskWorkerId *curr_worker_group_ids) {
  TaskPackage unprocessed_tasks = task_producer_->Produce();
  if (unprocessed_tasks.size() > 0) {
    while (auto task = unprocessed_tasks.pop_front()) {
      auto exec_worker_group_id = static_cast<size_t>(worker_group_index_[static_cast<size_t>(task->GetType())]);
      TaskWorkerGroup &worker_group = worker_groups_[exec_worker_group_id];

      TaskWorkerId worker_id_max = worker_group.GetWorkerNum();
      if (worker_id_max != 0) {
        size_t execWorkerId = curr_worker_group_ids[exec_worker_group_id]++ % worker_id_max;
        if (worker_group.ExecuteTask(*task, execWorkerId)) {
          total_submitted_count_++;
        } else {
          unprocessed_tasks.push_front(*task);
        }
      }
    }
  } else {
    if (!ShouldScheduleMore()) {
      return false;
    }
  }
  return true;
}

ge::Status TaskScheduler::RecycleTasks() {
  for (TaskPackage completed_tasks; true;) {
    for (auto &workerGroup : worker_groups_) {
      workerGroup.FetchResult(completed_tasks);
    }
    if (completed_tasks.size() > 0) {
      total_completed_count_ += completed_tasks.size();
      GE_ASSERT_SUCCESS(task_producer_->Recycle(completed_tasks));
      break;
    }
  }
  return ge::SUCCESS;
}

ge::graphStatus TaskScheduler::Prepare(const ScheduleData &data) {
  GE_ASSERT_TRUE(data.execution_data != nullptr);
  GE_ASSERT_TRUE(data.schedule_limit > 0);

  GE_ASSERT_SUCCESS(task_producer_->Prepare(data.execution_data));
  GE_ASSERT_SUCCESS(LaunchWorkers());

  schedule_limit_ = data.schedule_limit;
  return ge::GRAPH_SUCCESS;
}

KernelStatus TaskScheduler::Schedule() {
  GE_ASSERT_SUCCESS(StartUp());

  TaskWorkerId exec_worker_group_ids[static_cast<size_t>(ExecTaskType::MAX)] = {0};

  WakeupWorkers();
  while (true) {
    if (!ExecuteTasks(exec_worker_group_ids)) {
      SleepWorkers();
      return kStatusSuccess;
    }
    if (RecycleTasks() != ge::SUCCESS) {
      return kStatusFailed;
    }
  }
}

KernelStatus TaskScheduler::Schedule(int sub_graph_type, ExecutorSubscriber *es) {
  GE_ASSERT_NOTNULL(es);
  GE_ASSERT_NOTNULL(es->callback);
  GE_ASSERT_SUCCESS(StartUp());
  for (auto &workerGroup : worker_groups_) {
    workerGroup.SetSubscriber(sub_graph_type, es);
  }

  TaskWorkerId exec_worker_group_ids[static_cast<size_t>(ExecTaskType::MAX)] = {0};

  es->callback(sub_graph_type, es->arg, kModelStart, nullptr, kStatusSuccess);

  WakeupWorkers();
  while (true) {
    if (!ExecuteTasks(exec_worker_group_ids)) {
      SleepWorkers();
      es->callback(sub_graph_type, es->arg, kModelEnd, nullptr, kStatusSuccess);
      return kStatusSuccess;
    }
    if (RecycleTasks() != ge::SUCCESS) {
      return kStatusFailed;
    }
  }
}

ge::Status TaskScheduler::StartUp() {
  GE_ASSERT_TRUE(has_launched_);
  GE_ASSERT_TRUE(schedule_limit_ != 0);
  GE_ASSERT_SUCCESS(task_producer_->StartUp());
  return ge::SUCCESS;
}

void TaskScheduler::DumpScheduler() const {
  GEEVENT("|-- Task Scheduler [%s]", has_launched_ ? "running" : "stopped");
  GEEVENT("    |-- scheduled count = %ld, completed count = %ld", total_submitted_count_, total_completed_count_);
}

void TaskScheduler::DumpProducer() const {
  task_producer_->Dump();
}

void TaskScheduler::DumpWorkersBrief() const {
  for (auto &worker_group : worker_groups_) {
    worker_group.DumpTitle();
  }
}

void TaskScheduler::DumpWorkersDetail() const {
  for (auto &worker_group : worker_groups_) {
    worker_group.Dump();
  }
}

void TaskScheduler::DumpBrief() const {
  DumpScheduler();
  DumpProducer();
  DumpWorkersBrief();
}

void TaskScheduler::Dump() const {
  DumpScheduler();
  DumpProducer();
  DumpWorkersDetail();
}
}  // namespace gert