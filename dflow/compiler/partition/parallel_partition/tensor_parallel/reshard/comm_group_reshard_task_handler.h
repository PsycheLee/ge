/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_COMM_GROUP_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_COMM_GROUP_RESHARD_TASK_HANDLER_H_

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"

namespace ge {
namespace tp {
template<typename T>
class CommGroupReshardTaskHandler : public ReshardTaskHandler {
 public:
  explicit CommGroupReshardTaskHandler(std::string op_type);
  ~CommGroupReshardTaskHandler() override = default;

  Status HandleReshardTask() override;

 protected:
  const CommGroup *GetCommGroup() const {
    return comm_group_;  // not null
  }

  virtual const T *GetReshardTaskInfo() const = 0;
  virtual Status SetAttrs(const T &task_info, const OpDescPtr &op_desc, size_t group_index);
  virtual Status PostProcess(const T &task_info, const NodePtr &hcom_node, NodePtr &out_node);
  Status DivByGroupSize(const NodePtr &hcom_node, NodePtr &div_node) const;

 private:
  Status CreateCommOpDesc(const T &task_info,
                          size_t group_index,
                          const std::vector<DeviceIndex> &device_list,
                          OpDescPtr &op_desc);
  Status HandleDynamicIo(const OpDescPtr &op_desc) const;

  void RecordHcomGroups(const std::vector<CommGroup> &comm_groups) const;

  std::string op_type_;
  const CommGroup *comm_group_ = nullptr;
};

class AllReduceReshardTaskHandler : public CommGroupReshardTaskHandler<AllReduceReshardTask> {
 public:
  AllReduceReshardTaskHandler();
  ~AllReduceReshardTaskHandler() override = default;
 protected:
  const AllReduceReshardTask *GetReshardTaskInfo() const override;
  Status SetAttrs(const AllReduceReshardTask &task_info, const OpDescPtr &op_desc, size_t group_index) override;
};

class AllReduceMeanReshardTaskHandler : public CommGroupReshardTaskHandler<AllReduceMeanReshardTask> {
 public:
  AllReduceMeanReshardTaskHandler();
  ~AllReduceMeanReshardTaskHandler() override = default;
 protected:
  const AllReduceMeanReshardTask *GetReshardTaskInfo() const override;
  Status SetAttrs(const AllReduceMeanReshardTask &task_info, const OpDescPtr &op_desc, size_t group_index) override;
  Status PostProcess(const AllReduceMeanReshardTask &task_info, const NodePtr &hcom_node, NodePtr &out_node) override;
};

class ReduceScatterReshardTaskHandler : public CommGroupReshardTaskHandler<ReduceScatterReshardTask> {
 public:
  ReduceScatterReshardTaskHandler();
  ~ReduceScatterReshardTaskHandler() override = default;
 protected:
  Status SetAttrs(const ReduceScatterReshardTask &task_info, const OpDescPtr &op_desc, size_t group_index) override;
  const ReduceScatterReshardTask *GetReshardTaskInfo() const override;
  Status PostProcess(const ReduceScatterReshardTask &task_info, const NodePtr &hcom_node, NodePtr &out_node) override;
};

class BroadcastReshardTaskHandler : public CommGroupReshardTaskHandler<BroadcastReshardTask> {
 public:
  BroadcastReshardTaskHandler();
 protected:
  Status SetAttrs(const BroadcastReshardTask &task_info, const OpDescPtr &op_desc, size_t group_index) override;
  const BroadcastReshardTask *GetReshardTaskInfo() const override {
    return context_->GetCommTask()->broadcast_reshard_task.get();
  }
};

class AllToAllReshardTaskHandler : public CommGroupReshardTaskHandler<AllToAllReshardTask> {
 public:
  AllToAllReshardTaskHandler();
  ~AllToAllReshardTaskHandler() override = default;
 protected:
  Status SetAttrs(const AllToAllReshardTask &task_info, const OpDescPtr &op_desc, size_t group_index) override;
  const AllToAllReshardTask *GetReshardTaskInfo() const override {
    return context_->GetCommTask()->all_to_all_reshard_task.get();
  }
};

class AllGatherReshardTaskHandler : public CommGroupReshardTaskHandler<AllGatherReshardTask> {
 public:
  AllGatherReshardTaskHandler();
  ~AllGatherReshardTaskHandler() override = default;
 protected:
  Status SetAttrs(const AllGatherReshardTask &task_info, const OpDescPtr &op_desc, size_t group_index) override;
  const AllGatherReshardTask *GetReshardTaskInfo() const override {
    return context_->GetCommTask()->all_gather_reshard_task.get();
  }
  Status PostProcess(const AllGatherReshardTask &task_info, const NodePtr &all_gather_node, NodePtr &out_node) override;

 private:
  Status CreateSplitNode(const NodePtr &all_gather_node,
                         int32_t num_splits,
                         NodePtr &split_node) const;

  Status CreateConcatNode(const NodePtr &split_node,
                          int32_t concat_dim,
                          NodePtr &concat_node) const;
};
}  // namespace tp
}  // namespace ge

#endif // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_COMM_GROUP_RESHARD_TASK_HANDLER_H_
