/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "nlohmann/json.hpp"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "depends/runtime/src/runtime_stub.h"

#include "macro_utils/dt_public_scope.h"
#include "graph/operator_factory_impl.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler_factory.h"
#include "macro_utils/dt_public_unscope.h"

using namespace testing;
namespace ge {
namespace tp {
using Json = nlohmann::json;

class ReshardTaskHandlerTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
//    .INPUT(size_splits, TensorType::IndexNumberType())
//    .INPUT(split_dim, TensorType({DT_INT32}))
    RegisterOpCreator(CONCATV2, {"concat_dim"}, {"y"});
    RegisterOpCreator(SLICE, {"x", "offsets", "size"}, {"y"});
    RegisterOpCreator(SLICEWITHAXES, {"x", "offsets", "size"}, {"y"});
    RegisterOpCreator(SPLIT, {"split_dim", "x"}, {});
    RegisterOpCreator(CAST, {"x"}, {"y"});
    RegisterOpCreator("Div", {"x1", "x2"}, {"y"});
    RegisterOpCreator(TRANSPOSE, {"x", "perm"}, {"y"});
    RegisterOpCreator(GATHERV2, {"x", "indices", "axis"}, {"y"});
    RegisterOpCreator(MUL, {"x1", "x2"}, {"y"});
    RegisterOpCreator(HCOMALLGATHER, {"x"}, {"y"});
    RegisterOpCreator(HCOMALLREDUCE, {"x"}, {"y"});
    RegisterOpCreator(HCOMREDUCESCATTER, {"x"}, {"y"});
    RegisterOpCreator(HCOMSEND, {"x"}, {});
    RegisterOpCreator(HCOMRECEIVE, {}, {"y"});

    backup_infer_func_ = std::move(OperatorFactoryImpl::operator_infershape_funcs_);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMALLGATHER, [](Operator &op) -> graphStatus {
      auto output_desc = op.GetInputDesc(0);
      int64_t rank_size = 0;
      GE_CHK_GRAPH_STATUS_RET(op.GetAttr("rank_size", rank_size));
      auto shape = output_desc.GetShape();
      shape.SetDim(0, shape.GetDim(0) * rank_size);
      output_desc.SetShape(shape);
      GE_CHK_GRAPH_STATUS_RET(op.UpdateOutputDesc("y", output_desc));
      return GRAPH_SUCCESS;
    });

    OperatorFactoryImpl::RegisterInferShapeFunc(CONCATV2, [](Operator &op) -> graphStatus {
      Tensor offsets_tensor;
      GE_CHK_GRAPH_STATUS_RET(op.GetInputConstData("concat_dim", offsets_tensor));
      return GRAPH_SUCCESS;
    });

    OperatorFactoryImpl::RegisterInferShapeFunc(TRANSPOSE, [](Operator &op) -> graphStatus {
      Tensor offsets_tensor;
      GE_CHK_GRAPH_STATUS_RET(op.GetInputConstData("perm", offsets_tensor));
      return GRAPH_SUCCESS;
    });

    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMALLREDUCE, [](Operator &op) -> graphStatus {
      return op.UpdateOutputDesc("y", op.GetInputDesc(0));
    });
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMREDUCESCATTER, [](Operator &op) -> graphStatus {
      return op.UpdateOutputDesc("y", op.GetInputDesc(0));
    });

    auto dumb_infer_func = [](Operator &op) { return GRAPH_SUCCESS; };
    OperatorFactoryImpl::RegisterInferShapeFunc(SLICE, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SLICEWITHAXES, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SPLIT, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(GATHERV2, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CONSTANT, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(MUL, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CAST, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc("Div", dumb_infer_func);
  }

  static void TearDownTestCase() {
    OperatorFactoryImpl::operator_infershape_funcs_ = std::move(backup_infer_func_);
  }

  static std::pair<ComputeGraphPtr, NodePtr> CreateGraphAndNode(const std::vector<int64_t> &shape,
                                                                int32_t num_inputs = 0,
                                                                int32_t num_outputs = 1,
                                                                const DataType data_type = DT_INT32) {
    DEF_GRAPH(test_graph) {
      auto input = OP_CFG("Input").InCnt(num_inputs).OutCnt(num_outputs)
          .TensorDesc(FORMAT_ND, data_type, shape);
      CHAIN(NODE("input_node", input));
    };
    auto root_graph = ToComputeGraph(test_graph);
    auto input_node = root_graph->FindNode("input_node");
    return std::make_pair(root_graph, input_node);
  }

  static void RegisterOpCreator(const std::string &op_type,
                                const std::vector<std::string> &input_names,
                                const std::vector<std::string> &output_names) {
    auto op_creator = [op_type, input_names, output_names](const std::string &name) -> Operator {
      auto op_desc = make_shared<OpDesc>(name, op_type);
      for (const auto &tensor_name : input_names) {
        op_desc->AddInputDesc(tensor_name, {});
      }
      for (const auto &tensor_name : output_names) {
        op_desc->AddOutputDesc(tensor_name, {});
      }
      return OpDescUtils::CreateOperatorFromOpDesc(op_desc);
    };
    OperatorFactoryImpl::RegisterOperatorCreator(op_type, op_creator);
  }

  static std::shared_ptr<std::map<std::string, InferShapeFunc>> backup_infer_func_;
  static void DeviceIndexToLogicDeviceMap(std::map<DeviceIndex, std::vector<int32_t>> *device_index_to_logic_device_id) {
    for (int32_t i = 0; i < 2; ++i) {
      for (int32_t j = 0; j < 8; ++j) {
        (*device_index_to_logic_device_id)[DeviceIndex{"NPU", std::vector<int32_t>{0, i, j}}] = {0, i, j};
        (*device_index_to_logic_device_id)[DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, i, j}}] = {0, i, j};
      }
    }
    return ;
  }
};

std::shared_ptr<std::map<std::string, InferShapeFunc>> ReshardTaskHandlerTest::backup_infer_func_;

namespace {
class ReshardTestRunner {
 public:
  Status Run(const NodePtr &src_node, const CommTask &comm_task) {
    InitContext(src_node, &comm_task);
    task_handler_ = ReshardTaskHandlerFactory::GetInstance().Create(comm_task.task_type, &context_);
    GE_CHECK_NOTNULL(task_handler_);
    GE_CHK_STATUS_RET_NOLOG(task_handler_->HandleReshardTask());
    result_graph_ = partition_state_.root_graphs_[graph_name_][device_index_];
    return SUCCESS;
  }

  void InitContext(const NodePtr &src_node, const CommTask *comm_task) {
    graph_name_ = src_node->GetOwnerComputeGraph()->GetName();
    context_.SetCommTask(comm_task);
    context_.SetPartitionState(&partition_state_);
    context_.SetDeviceIndex(&device_index_);
    context_.SetOriginalGraphName(graph_name_);
    tp_node_ = context_.AddNode(src_node->GetOpDesc());
    context_.SetSrcAnchorsFromNode(*tp_node_);
  }

  void ResetContext() {
    context_.SetCommTask(nullptr);
    context_.SetPartitionState(nullptr);
    context_.SetDeviceIndex(nullptr);
    context_.src_anchors_.clear();
  }

  DeviceIndex device_index_;
  ReshardTaskContext context_;
  PartitionState partition_state_;
  std::unique_ptr<ReshardTaskHandler> task_handler_;
  std::string graph_name_;
  ComputeGraphPtr result_graph_;
  NodePtr tp_node_;
};
}  // namespace


TEST_F(ReshardTaskHandlerTest, SliceReshardTaskHandler) {
  CommTask comm_task;
  comm_task.task_type = "Slice";
  comm_task.slice_reshard_task = MakeUnique<SliceReshardTask>();
  comm_task.slice_reshard_task->offsets = {2, 4};
  comm_task.slice_reshard_task->sizes = {2, 8};

  auto g_and_n = CreateGraphAndNode({4, 12});
  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto slice_node = runner.result_graph_->FindFirstNodeMatchType("Slice");
  ASSERT_TRUE(slice_node != nullptr);
}

TEST_F(ReshardTaskHandlerTest, SliceAxesReshardTaskHandler) {
  CommTask comm_task;
  comm_task.task_type = "Slice";
  comm_task.slice_reshard_task = MakeUnique<SliceReshardTask>();
  comm_task.slice_reshard_task->axes = {1, 2};
  comm_task.slice_reshard_task->offsets = {2, 4};
  comm_task.slice_reshard_task->sizes = {2, 8};

  auto g_and_n = CreateGraphAndNode({4, 12});

  ReshardTestRunner runner;
  const auto input = g_and_n.first->FindFirstNodeMatchType("Input");
  GeShape shape({-1, 4, 12});
  input->GetOpDesc()->MutableOutputDesc(0)->SetShape(shape);
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto slice_node = runner.result_graph_->FindFirstNodeMatchType("Slice");
  ASSERT_TRUE(slice_node == nullptr);
  auto slice_with_axes_node = runner.result_graph_->FindFirstNodeMatchType("SliceWithAxes");
  ASSERT_TRUE(slice_with_axes_node != nullptr);
}

//  0, 1 | 2, 3
//  -----------
//  4, 5 | 6, 7
//
// shape: [4, 12]
TEST_F(ReshardTaskHandlerTest, SliceByAxisReshardTaskHandler) {
  std::map<int32_t, std::vector<std::vector<int32_t>>> axis_groups {
      {0, {{0, 1, 2, 3}, {4, 5, 6, 7}}},
      {1, {{0, 1, 4, 5}, {2, 3, 6, 7}}},
  };

  std::vector<std::vector<int64_t>> expected_offsets = {
      {0, 0}, {0, 0}, {0, 6}, {0, 6},
      {2, 0}, {2, 0}, {2, 6}, {2, 6}
  };

  CommTask comm_task;
  comm_task.task_type = "SliceByAxis";
  comm_task.slice_by_axis_reshard_task = std::make_shared<SliceByAxisReshardTask>();
  auto &axis_to_slice_deployments = comm_task.slice_by_axis_reshard_task->axis_to_slice_deployments;
  std::vector<DeviceIndex> device_list;
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 0}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 1}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 2}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 3}});

  for (const auto &axis_and_slice_deployments : axis_groups) {
    auto axis = axis_and_slice_deployments.first;
    for (const auto &device_ids : axis_and_slice_deployments.second) {
      std::vector<DeviceIndex> device_indices;
      std::transform(device_ids.cbegin(), device_ids.cend(), std::back_inserter(device_indices),
                     [&device_list](int32_t device_id) {
        return device_list[device_id];
      });
      axis_to_slice_deployments[axis].emplace_back(device_indices);
    }
  }

  for (size_t i = 0U; i < device_list.size(); ++i) {
    auto g_and_n = CreateGraphAndNode({4, 12});
    ReshardTestRunner runner;
    runner.device_index_ = device_list[i];
    runner.partition_state_.InitDeviceMesh(device_list);
    ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
    auto slice_node = runner.result_graph_->FindFirstNodeMatchType("Slice");
    ASSERT_TRUE(slice_node != nullptr);

    ASSERT_TRUE(slice_node->GetInDataAnchor(1)->GetPeerOutAnchor());
    auto gather_node = slice_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
    ASSERT_TRUE(gather_node != nullptr);
    auto offsets_node = gather_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
    ASSERT_TRUE(offsets_node != nullptr);
    ConstGeTensorPtr tensor;
    ASSERT_TRUE(AttrUtils::GetTensor(offsets_node->GetOpDesc(), ATTR_NAME_WEIGHTS, tensor));
    auto tensor_data = reinterpret_cast<const int64_t *>(tensor->GetData().GetData());
    std::vector<int64_t> slice_offsets(tensor_data + 2 * i, tensor_data + 2 * i + 2);
    ASSERT_EQ(expected_offsets[i], slice_offsets);
  }
}

//  0, 1 | 2, 3
//  -----------
//  4, 5 | 6, 7
//
// shape: [4, 12]
TEST_F(ReshardTaskHandlerTest, SliceByAxisReshardTaskHandler_ReuseGraph) {
  setenv("REUSE_GRAPH", "1", 1);
  std::map<int32_t, std::vector<std::vector<int32_t>>> axis_groups {
      {0, {{0, 1, 2, 3}, {4, 5, 6, 7}}},
      {1, {{0, 1, 4, 5}, {2, 3, 6, 7}}},
  };

  std::vector<std::vector<int64_t>> expected_offsets = {
      {0, 0}, {0, 0}, {0, 6}, {0, 6},
      {2, 0}, {2, 0}, {2, 6}, {2, 6}
  };

  CommTask comm_task;
  comm_task.task_type = "SliceByAxis";
  comm_task.slice_by_axis_reshard_task = std::make_shared<SliceByAxisReshardTask>();
  auto &axis_to_slice_deployments = comm_task.slice_by_axis_reshard_task->axis_to_slice_deployments;
  std::vector<DeviceIndex> device_list;
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 0}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 1}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 2}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 1, 3}});

  for (const auto &axis_and_slice_deployments : axis_groups) {
    auto axis = axis_and_slice_deployments.first;
    for (const auto &device_ids : axis_and_slice_deployments.second) {
      std::vector<DeviceIndex> device_indices;
      std::transform(device_ids.cbegin(), device_ids.cend(), std::back_inserter(device_indices),
                     [&device_list](int32_t device_id) {
                       return device_list[device_id];
                     });
      axis_to_slice_deployments[axis].emplace_back(device_indices);
    }
  }

  auto g_and_n = CreateGraphAndNode({4, 12});
  ReshardTestRunner runner;
  runner.device_index_ = device_list[0];
  runner.partition_state_.InitDeviceMesh(device_list);
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto slice_node = runner.result_graph_->FindFirstNodeMatchType("Slice");
  ASSERT_TRUE(slice_node != nullptr);

  ASSERT_TRUE(slice_node->GetInDataAnchor(1)->GetPeerOutAnchor());
  auto gather_node = slice_node->GetInDataAnchor(1)->GetPeerOutAnchor()->GetOwnerNode();
  ASSERT_TRUE(gather_node != nullptr);
  auto offsets_node = gather_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
  ASSERT_TRUE(offsets_node != nullptr);
  ConstGeTensorPtr tensor;
  ASSERT_TRUE(AttrUtils::GetTensor(offsets_node->GetOpDesc(), ATTR_NAME_WEIGHTS, tensor));
  auto tensor_data = reinterpret_cast<const int64_t *>(tensor->GetData().GetData());
  std::vector<int64_t> slice_offsets(tensor_data, tensor_data + 2);
  GE_DUMP(runner.result_graph_, "TestSliceByAxisReshardTaskHandler_ReuseGraph");

  unsetenv("REUSE_GRAPH");
}

TEST_F(ReshardTaskHandlerTest, SplitReshardTaskHandler) {
  CommTask comm_task;
  comm_task.task_type = "Split";
  comm_task.split_reshard_task = MakeUnique<SplitReshardTask>();
  SplitReshardTask &task_info = *comm_task.split_reshard_task;
  task_info.num_split = 2;
  task_info.split_dim = 0;
  auto g_and_n = CreateGraphAndNode({8, 3});

  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto split_node = runner.result_graph_->FindFirstNodeMatchType("Split");
  ASSERT_TRUE(split_node != nullptr);

  int64_t num_split;
  ASSERT_TRUE(AttrUtils::GetInt(split_node->GetOpDesc(), SPLIT_ATTR_NAME_NUM_SPLIT, num_split));
  EXPECT_EQ(num_split, 2);
}

TEST_F(ReshardTaskHandlerTest, ModifyValueCommTask) {
  CommTask comm_task;
  comm_task.task_type = "ModifyValue";
  comm_task.modify_value_reshard_task = MakeUnique<ModifyValueReshardTask>();
  auto &task_info = *comm_task.modify_value_reshard_task;
  task_info.value = {1, 1, 1, 2};
  task_info.op_type = MUL;
  auto g_and_n = CreateGraphAndNode({4});

  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto div_node = runner.result_graph_->FindFirstNodeMatchType(MUL);
  ASSERT_TRUE(div_node != nullptr);

  auto constant_node = runner.result_graph_->FindFirstNodeMatchType(CONSTANT);
  ASSERT_TRUE(constant_node != nullptr);

  ASSERT_TRUE(runner.tp_node_->GetOutDataAnchor(0)->IsLinkedWith(div_node->GetInDataAnchor(0)));
  ASSERT_TRUE(constant_node->GetOutDataAnchor(0)->IsLinkedWith(div_node->GetInDataAnchor(1)));

  ASSERT_EQ(runner.context_.GetOutputNode(), div_node);
}

TEST_F(ReshardTaskHandlerTest, ModifyValueCommTaskFloatType) {
  CommTask comm_task;
  comm_task.task_type = "ModifyValue";
  comm_task.modify_value_reshard_task = MakeUnique<ModifyValueReshardTask>();
  auto &task_info = *comm_task.modify_value_reshard_task;
  task_info.value = {1, 1, 1, 2};
  task_info.op_type = MUL;
  auto g_and_n = CreateGraphAndNode({4}, 0, 1, DT_FLOAT);

  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto div_node = runner.result_graph_->FindFirstNodeMatchType(MUL);
  ASSERT_TRUE(div_node != nullptr);

  auto constant_node = runner.result_graph_->FindFirstNodeMatchType(CONSTANT);
  ASSERT_TRUE(constant_node != nullptr);

  ASSERT_TRUE(runner.tp_node_->GetOutDataAnchor(0)->IsLinkedWith(div_node->GetInDataAnchor(0)));
  ASSERT_TRUE(constant_node->GetOutDataAnchor(0)->IsLinkedWith(div_node->GetInDataAnchor(1)));

  ASSERT_EQ(runner.context_.GetOutputNode(), div_node);
}

TEST_F(ReshardTaskHandlerTest, ModifyValueCommTaskFp16Type) {
  CommTask comm_task;
  comm_task.task_type = "ModifyValue";
  comm_task.modify_value_reshard_task = MakeUnique<ModifyValueReshardTask>();
  auto &task_info = *comm_task.modify_value_reshard_task;
  task_info.value = {1, 1, 1, 2};
  task_info.op_type = MUL;
  auto g_and_n = CreateGraphAndNode({4}, 0, 1, DT_FLOAT16);

  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto div_node = runner.result_graph_->FindFirstNodeMatchType(MUL);
  ASSERT_TRUE(div_node != nullptr);

  auto constant_node = runner.result_graph_->FindFirstNodeMatchType(CONSTANT);
  ASSERT_TRUE(constant_node != nullptr);

  ASSERT_TRUE(runner.tp_node_->GetOutDataAnchor(0)->IsLinkedWith(div_node->GetInDataAnchor(0)));
  ASSERT_TRUE(constant_node->GetOutDataAnchor(0)->IsLinkedWith(div_node->GetInDataAnchor(1)));

  ASSERT_EQ(runner.context_.GetOutputNode(), div_node);
}

//  "axis_slices": [
//      [[0, 2], [2, 4]],
//      [[0, 4]],
//      [[0, 3], [3, 6], [6, 9]],
//   ]
TEST_F(ReshardTaskHandlerTest, ConcatReshardTaskHandler) {
  CommTask comm_task;
  comm_task.task_type = "Concat";
  comm_task.concat_reshard_task = MakeUnique<ConcatReshardTask>();
  comm_task.concat_reshard_task->concat_dim = 0;
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4}, 0, 6);
  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto concat_node = runner.result_graph_->FindFirstNodeMatchType(CONCATV2);
  ASSERT_TRUE(concat_node != nullptr);
  ASSERT_EQ(concat_node->GetAllInDataAnchorsSize(), 7);
  for (const auto &in_data_anchor : concat_node->GetAllInDataAnchors()) {
    ASSERT_TRUE(in_data_anchor->GetPeerOutAnchor() != nullptr);
  }
}

TEST_F(ReshardTaskHandlerTest, UniqueConcatReshardTaskHandler) {
  ReshardTestRunner runner;
  DeviceIndex device_index{"NPU", {0, 0, 1}};
  runner.device_index_ = device_index;
  std::vector<DeviceIndex> src_device_indices;
  src_device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  src_device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  src_device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  src_device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  CommTask comm_task;
  comm_task.task_type = "UniqueConcat";
  comm_task.unique_concat_reshard_task = MakeUnique<UniqueConcatReshardTask>();
  comm_task.unique_concat_reshard_task->concat_dim = 0;
  comm_task.unique_concat_reshard_task->src_device_indices = src_device_indices;
  comm_task.unique_concat_reshard_task->dst_device_index = device_index;
  DEF_GRAPH(test_graph) {
    auto input1 = OP_CFG("Input").InCnt(0).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, std::vector<int64_t>{2, 4});
    auto input2 = OP_CFG("Input").InCnt(0).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, std::vector<int64_t>{2, 4});
    auto input3 = OP_CFG("Input").InCnt(0).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, std::vector<int64_t>{2, 4});
    auto input4 = OP_CFG("Input").InCnt(0).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, std::vector<int64_t>{2, 4});
    CHAIN(NODE("input_node1", input1));
    CHAIN(NODE("input_node2", input2));
    CHAIN(NODE("input_node3", input3));
    CHAIN(NODE("input_node4", input4));
  };
  auto root_graph = ToComputeGraph(test_graph);
  auto input_node1 = root_graph->FindNode("input_node1");
  auto input_node2 = root_graph->FindNode("input_node2");
  auto input_node3 = root_graph->FindNode("input_node3");
  auto input_node4 = root_graph->FindNode("input_node4");
  ASSERT_EQ(runner.Run(input_node1, comm_task), SUCCESS);
  auto concat_node = runner.result_graph_->FindFirstNodeMatchType(CONCATV2);
  ASSERT_TRUE(concat_node == nullptr);
  runner.ResetContext();
  ASSERT_EQ(runner.Run(input_node2, comm_task), SUCCESS);
  concat_node = runner.result_graph_->FindFirstNodeMatchType(CONCATV2);
  ASSERT_TRUE(concat_node == nullptr);
  runner.ResetContext();
  ASSERT_EQ(runner.Run(input_node3, comm_task), SUCCESS);
  concat_node = runner.result_graph_->FindFirstNodeMatchType(CONCATV2);
  ASSERT_TRUE(concat_node == nullptr);
  runner.ResetContext();
  ASSERT_EQ(runner.Run(input_node4, comm_task), SUCCESS);
  concat_node = runner.result_graph_->FindFirstNodeMatchType(CONCATV2);
  ASSERT_TRUE(concat_node != nullptr);
  ASSERT_EQ(concat_node->GetAllInDataAnchorsSize(), 5);
  for (const auto &in_data_anchor : concat_node->GetAllInDataAnchors()) {
    ASSERT_TRUE(in_data_anchor->GetPeerOutAnchor() != nullptr);
  }
}

TEST_F(ReshardTaskHandlerTest, TransposeReshardTaskHandler) {
  CommTask comm_task;
  comm_task.task_type = "Transpose";
  comm_task.transpose_reshard_task = MakeUnique<TransposeReshardTask>();
  comm_task.transpose_reshard_task->perm = {1, 0};
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4}, 0, 1);
  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto transpose_node = runner.result_graph_->FindFirstNodeMatchType(TRANSPOSE);
  ASSERT_TRUE(transpose_node != nullptr);
}

TEST_F(ReshardTaskHandlerTest, AllGatherReshardTaskHandler) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomAllGather",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 2]},
      {"engine_type": "NPU", "index": [0, 0, 3]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 4]},
      {"engine_type": "NPU", "index": [0, 0, 5]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 6]},
      {"engine_type": "NPU", "index": [0, 0, 7]}
    ]
  ],
  "axis": 0
}
)";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  ASSERT_TRUE(comm_task.all_gather_reshard_task != nullptr);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});

  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 6};
  runner.device_index_ = device_index;

  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto all_gather_node = runner.result_graph_->FindFirstNodeMatchType(HCOMALLGATHER);
  ASSERT_TRUE(all_gather_node != nullptr);
  std::string group_name;
  ASSERT_TRUE(AttrUtils::GetStr(all_gather_node->GetOpDesc(), ATTR_NAME_GROUP, group_name));
  ASSERT_TRUE(runner.partition_state_.hcom_group_allocator_.GetGroups().count(group_name) > 0);
  const auto dev_list = runner.partition_state_.hcom_group_allocator_.GetGroups().at(group_name);
  ASSERT_EQ(dev_list, comm_task.all_gather_reshard_task->comm_groups[3].device_indices);
}

TEST_F(ReshardTaskHandlerTest, AllGatherReshardTaskHandler_BufferPool) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomAllGather",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 2]},
      {"engine_type": "NPU", "index": [0, 0, 3]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 4]},
      {"engine_type": "NPU", "index": [0, 0, 5]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 6]},
      {"engine_type": "NPU", "index": [0, 0, 7]}
    ]
  ],
  "axis": 0,
  "output_allocator": "BufferPoolAllocator"
}
)";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  ASSERT_TRUE(comm_task.all_gather_reshard_task != nullptr);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});

  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 6};
  runner.device_index_ = device_index;


  ParallelOptionParser::Instance().graph_parallel_option_.data_parallel_option.model_weight_prefetch_buffer_size = 50;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto all_gather_node = runner.result_graph_->FindFirstNodeMatchType(HCOMALLGATHER);
  ASSERT_TRUE(all_gather_node != nullptr);
  std::string group_name;
  ASSERT_TRUE(AttrUtils::GetStr(all_gather_node->GetOpDesc(), ATTR_NAME_GROUP, group_name));
  ASSERT_TRUE(runner.partition_state_.hcom_group_allocator_.GetGroups().count(group_name) > 0);
  const auto dev_list = runner.partition_state_.hcom_group_allocator_.GetGroups().at(group_name);
  ASSERT_EQ(dev_list, comm_task.all_gather_reshard_task->comm_groups[3].device_indices);
  ParallelOptionParser::Instance().ResetStatus();
}

TEST_F(ReshardTaskHandlerTest, AllGatherReshardTaskHandler_Axis_1) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomAllGather",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 2]},
      {"engine_type": "NPU", "index": [0, 0, 3]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 4]},
      {"engine_type": "NPU", "index": [0, 0, 5]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 6]},
      {"engine_type": "NPU", "index": [0, 0, 7]}
    ]
  ],
  "axis": 1
}
)";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  ASSERT_TRUE(comm_task.all_gather_reshard_task != nullptr);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});

  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 6};
  runner.device_index_ = device_index;

  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto all_gather_node = runner.result_graph_->FindFirstNodeMatchType(HCOMALLGATHER);
  ASSERT_TRUE(all_gather_node != nullptr);
  std::string group_name;
  ASSERT_TRUE(AttrUtils::GetStr(all_gather_node->GetOpDesc(), ATTR_NAME_GROUP, group_name));
  ASSERT_TRUE(runner.partition_state_.hcom_group_allocator_.GetGroups().count(group_name) > 0);
  const auto dev_list = runner.partition_state_.hcom_group_allocator_.GetGroups().at(group_name);
  ASSERT_EQ(dev_list, comm_task.all_gather_reshard_task->comm_groups[3].device_indices);

  GE_DUMP(runner.result_graph_, "AllGatherReshardTaskHandler_Axis_1");
}

TEST_F(ReshardTaskHandlerTest, HcomSendRecvReshardTaskHandler) {
  SendRecvReshardTask task_info;
  task_info.comm_pairs.resize(1);
  task_info.comm_pairs[0].src_device_index = DeviceIndex{"NPU", {0, 0, 1}};
  task_info.comm_pairs[0].dst_device_index = DeviceIndex{"NPU", {0, 0, 2}};
  CommTask comm_task{};
  comm_task.task_type = "SendReceive";
  comm_task.send_recv_reshard_task = MakeUnique<SendRecvReshardTask>(task_info);

  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});

  ReshardTestRunner runner;
  runner.device_index_ = DeviceIndex{"NPU", {0, 0, 1}};
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto send_node = runner.result_graph_->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_TRUE(send_node != nullptr);

  auto receive_node = runner.result_graph_->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_TRUE(receive_node == nullptr);
  DeviceIndex dst_device_index {"NPU", {0, 0, 2}};
  auto recv_graph = runner.partition_state_.root_graphs_[g_and_n.first->GetName()][dst_device_index];
  ASSERT_TRUE(recv_graph != nullptr);
  receive_node = recv_graph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_TRUE(receive_node != nullptr);
}

TEST_F(ReshardTaskHandlerTest, HcomAllReduceReshardTaskHandler) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomAllReduce",
  "reduction": "sum",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 2]},
      {"engine_type": "NPU", "index": [0, 0, 3]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 4]},
      {"engine_type": "NPU", "index": [0, 0, 5]}
    ],
    [
      {"engine_type": "NPU", "index": [0, 0, 6]},
      {"engine_type": "NPU", "index": [0, 0, 7]}
    ]
  ]
}
)";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});
  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 3};
  runner.device_index_ = device_index;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto all_reduce_node = runner.result_graph_->FindFirstNodeMatchType(HCOMALLREDUCE);
  ASSERT_TRUE(all_reduce_node != nullptr);
  std::string group_name;
  ASSERT_TRUE(AttrUtils::GetStr(all_reduce_node->GetOpDesc(), ATTR_NAME_GROUP, group_name));
  ASSERT_TRUE(runner.partition_state_.hcom_group_allocator_.GetGroups().count(group_name) > 0);
  const auto dev_list = runner.partition_state_.hcom_group_allocator_.GetGroups().at(group_name);
  ASSERT_EQ(dev_list, comm_task.all_reduce_reshard_task->comm_groups[1].device_indices);
}

TEST_F(ReshardTaskHandlerTest, HcomAllReduceMeanReshardTaskHandler) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomAllReduceMean",
  "axis": 0,
  "value": 3,
  "parallel_group": "-1",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ]
  ]
}
      )";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});
  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 1};
  runner.device_index_ = device_index;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto all_reduce_node = runner.result_graph_->FindFirstNodeMatchType(HCOMALLREDUCE);
  ASSERT_TRUE(all_reduce_node != nullptr);
  std::string group_name;
  ASSERT_TRUE(AttrUtils::GetStr(all_reduce_node->GetOpDesc(), ATTR_NAME_GROUP, group_name));
  ASSERT_TRUE(runner.partition_state_.hcom_group_allocator_.GetGroups().count(group_name) > 0);
  const auto dev_list = runner.partition_state_.hcom_group_allocator_.GetGroups().at(group_name);
  ASSERT_EQ(dev_list, comm_task.all_reduce_mean_reshard_task->comm_groups[0].device_indices);
  GE_DUMP(runner.result_graph_, "TestHcomAllReduceMeanReshardTaskHandler");
}

TEST_F(ReshardTaskHandlerTest, HcomReduceScatterReshardTaskHandler) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomReduceScatter",
  "reduction": "sum",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ]
  ]
}
      )";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});
  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 1};
  runner.device_index_ = device_index;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto reduce_scatter_node = runner.result_graph_->FindFirstNodeMatchType(HCOMREDUCESCATTER);
  ASSERT_TRUE(reduce_scatter_node != nullptr);
  auto div_node = runner.result_graph_->FindFirstNodeMatchType("Div");
  ASSERT_TRUE(div_node == nullptr);
  std::string group_name;
  ASSERT_TRUE(AttrUtils::GetStr(reduce_scatter_node->GetOpDesc(), ATTR_NAME_GROUP, group_name));
  ASSERT_TRUE(runner.partition_state_.hcom_group_allocator_.GetGroups().count(group_name) > 0);
  const auto dev_list = runner.partition_state_.hcom_group_allocator_.GetGroups().at(group_name);
  ASSERT_EQ(dev_list, comm_task.reduce_scatter_reshard_task->comm_groups[0].device_indices);
  GE_DUMP(runner.result_graph_, "TestHcomAllReduceMeanReshardTaskHandler");
}

TEST_F(ReshardTaskHandlerTest, HcomReduceScatterReshardTaskHandler_Mean) {
  const std::string &json_str =
      R"(
{
  "task_type": "HcomReduceScatter",
  "reduction": "mean",
  "parallel_group": "-1",
  "comm_groups": [
    [
      {"engine_type": "NPU", "index": [0, 0, 0]},
      {"engine_type": "NPU", "index": [0, 0, 1]}
    ]
  ]
}
      )";
  CommTask comm_task{};
  ASSERT_EQ(TensorParallelAttrs::FromJson(json_str, comm_task), SUCCESS);
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4});
  ReshardTestRunner runner;
  DeviceIndex device_index;
  device_index.engine_type = "NPU";
  device_index.indices = {0, 0, 1};
  runner.device_index_ = device_index;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto reduce_scatter_node = runner.result_graph_->FindFirstNodeMatchType(HCOMREDUCESCATTER);
  ASSERT_TRUE(reduce_scatter_node != nullptr);
  auto div_node = runner.result_graph_->FindFirstNodeMatchType("Div");
  ASSERT_TRUE(div_node != nullptr);
}

TEST_F(ReshardTaskHandlerTest, CastReshardTaskHandler) {
  CommTask comm_task;
  comm_task.task_type = kCommTaskTypeCast;
  comm_task.cast_reshard_task = MakeUnique<CastReshardTask>();
  comm_task.cast_reshard_task->dst_type = DT_FLOAT16;
  auto g_and_n = CreateGraphAndNode(std::vector<int64_t>{2, 4}, 0, 1);
  ReshardTestRunner runner;
  ASSERT_EQ(runner.Run(g_and_n.second, comm_task), SUCCESS);
  auto cast_node = runner.result_graph_->FindFirstNodeMatchType(CAST);
  ASSERT_TRUE(cast_node != nullptr);
  ASSERT_EQ(cast_node->GetAllInDataAnchorsSize(), 1);
  int32_t dst_type = -1;
  AttrUtils::GetInt(cast_node->GetOpDesc(), CAST_ATTR_DST_TYPE, dst_type);
  ASSERT_EQ(dst_type, static_cast<int32_t>(comm_task.cast_reshard_task->dst_type));
}
}  // namespace tp
}  // namespace ge
