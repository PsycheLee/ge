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
#include "graph/ge_local_context.h"
#include "graph/utils/op_desc_utils.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "common/checker.h"
#include "depends/runtime/src/runtime_stub.h"
#include "graph/utils/graph_utils_ex.h"

#include "macro_utils/dt_public_scope.h"
#include "graph/operator_factory_impl.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_applier.h"
#include "inc/kernel_factory.h"
#include "inc/kernel.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "exec_runtime/execution_runtime.h"
#include "macro_utils/dt_public_unscope.h"

using namespace testing;
namespace ge {
namespace tp {
using Json = nlohmann::json;
namespace {
class RuntimeMock : public RuntimeStub {
 public:
  rtError_t rtGetIsHeterogenous(int32_t *heterogeneous) override {
    *heterogeneous = 1;
    return RT_ERROR_NONE;
  }
};

class MockSliceKernel : public Kernel {
 public:
  Status Compute(const ge::OpDescPtr op_desc_ptr,
                 const vector<ge::ConstGeTensorPtr> &input,
                 vector<ge::GeTensorPtr> &v_output) override {
    std::vector<int64_t> begin_list;
    std::vector<int64_t> size_list;
    // Get attr;
    GE_ASSERT_TRUE(AttrUtils::GetListInt(op_desc_ptr, "offsets", begin_list));
    GE_ASSERT_TRUE(AttrUtils::GetListInt(op_desc_ptr, "size", size_list));
    const auto &x_tensor = input.at(0);  // index 0 is guaranteed to be valid by input size check.
    std::vector<int64_t> x_dims = x_tensor->GetTensorDesc().GetShape().GetDims();
    std::vector<int64_t> stride_list;

    for (size_t i = 0; i < x_dims.size(); i++) {
      int64_t x_dim_i = x_dims[i];
      int64_t begin_i = begin_list[i];
      int64_t size_i = size_list[i];
      if (size_i == -1) {
        size_i = x_dim_i - begin_i;
        size_list[i] = size_i;
      } else if (begin_i + size_i > x_dim_i) {
        GELOGW("SliceDKernel dim[%zu] of attr size is out of range, node name: %s.", i, op_desc_ptr->GetName().c_str());
        return NOT_CHANGED;
      }
      stride_list.push_back(1);
    }

    auto x_data_type = x_tensor->GetTensorDesc().GetDataType();
    auto output_tensor_desc = op_desc_ptr->GetOutputDesc(0);
    GeTensorPtr output_ptr = std::make_shared<GeTensor>(output_tensor_desc);
    output_ptr->MutableTensorDesc().SetShape(GeShape(size_list));
    output_ptr->MutableTensorDesc().SetDataType(x_data_type);
    void *data = reinterpret_cast<void *>(const_cast<uint8_t *>(x_tensor->GetData().data()));
    int64_t x_data_size = x_tensor->GetTensorDesc().GetShape().GetShapeSize();
    GE_ASSERT_SUCCESS(OpUtils::SetOutputSliceData(data, x_data_size, x_data_type, x_dims, begin_list, size_list,
                                                  output_ptr.get(), stride_list));
    v_output.emplace_back(output_ptr);
    return SUCCESS;
  }
};

class MockExchangeService : public ExchangeService {
 public:
  Status CreateQueue(const int32_t device_id,
                     const string &name,
                     const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override {
    return 0;
  }
  Status DestroyQueue(const int32_t device_id, const uint32_t queue_id) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id,
                 const uint32_t queue_id,
                 const void *const data,
                 const size_t size,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id,
                 const uint32_t queue_id,
                 const size_t size,
                 const FillFunc &fill_func,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const std::vector<BuffInfo> &buffs,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status EnqueueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t m_buf, int32_t timeout) override {
    return 0;
  }
  Status Peek(const int32_t device_id, const uint32_t queue_id, size_t &size) override {
    return 0;
  }
  Status Dequeue(const int32_t device_id,
                 const uint32_t queue_id,
                 void *const data,
                 const size_t size,
                 ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueTensor(const int32_t device_id,
                       const uint32_t queue_id,
                       GeTensor &tensor,
                       ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t *m_buf, int32_t timeout) override {
    return 0;
  }
  void ResetQueueInfo(const int32_t device_id, const uint32_t queue_id) override {
    return;
  }
};

class MockModelDeployer : public ModelDeployer {
 public:
  Status DeployModel(const FlowModelPtr &flow_model,
                     const vector<uint32_t> &input_queue_ids,
                     const vector<uint32_t> &output_queue_ids,
                     DeployResult &deploy_result) override {
    return SUCCESS;
  }
  Status Undeploy(uint32_t model_id) override {
    return SUCCESS;
  }

  Status GetDeviceMeshIndex(const int32_t device_id, std::vector<int32_t> &node_mesh_index) override {
    node_mesh_index = {0, 0, device_id, 0};
    return SUCCESS;
  }
  Status GetValidLogicDeviceId(std::string &device_id) override {
    return SUCCESS;
  }
};

class MockExecutionRuntime : public ExecutionRuntime {
 public:
  Status Initialize(const map<std::string, std::string> &options) override {
    return SUCCESS;
  }
  Status Finalize() override {
    return SUCCESS;
  }
  ModelDeployer &GetModelDeployer() override {
    return model_deployer_;
  }
  ExchangeService &GetExchangeService() override {
    return exchange_service_;
  }

 private:
  MockModelDeployer model_deployer_;
  MockExchangeService exchange_service_;
};
}  // namespace

class TensorParallelPartitionerTest : public testing::Test {
 protected:
  static std::shared_ptr<std::map<std::string, InferShapeFunc>> backup_infer_func_;
  static Shape output_shape_;

  static void SetUpTestCase() {
    RegisterOpCreator(SLICED, {"x"}, {"y"});
    RegisterOpCreator(CONCATV2, {"concat_dim"}, {"y"});
    RegisterOpCreator(SLICE, {"x", "offsets", "size"}, {"y"});
    RegisterOpCreator(SLICEWITHAXES, {"x", "offsets", "size"}, {"y"});
    RegisterOpCreator(RESHAPE, {"x", "shape"}, {"y"});
    RegisterOpCreator(TRANSPOSE, {"x"}, {"y"});
    RegisterOpCreator(SPLIT, {"split_dim", "x"}, {});
    RegisterOpCreator(HCOMALLGATHER, {"x"}, {"y"});
    RegisterOpCreator(HCOMALLREDUCE, {"x"}, {"y"});
    RegisterOpCreator(HCOMSEND, {"x"}, {});
    RegisterOpCreator(HCOMRECEIVE, {}, {"y"});
    RegisterOpCreator(END, {"x"}, {"y"});
    RegisterOpCreator(PLACEHOLDER, {"x"}, {"y"});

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

    const auto slice_infer_func = [](Operator &op) -> graphStatus {Tensor offsets_tensor;
      if (!output_shape_.GetDims().empty()) {
        TensorDesc tensordesc_output = op.GetOutputDescByName("y");
        tensordesc_output.SetShape(output_shape_);
        GELOGI("output_shape=%s", ToString(tensordesc_output.GetShape().GetDims()).c_str());
        (void) op.UpdateOutputDesc("y", tensordesc_output);
      }
      return GRAPH_SUCCESS;
    };
    OperatorFactoryImpl::RegisterInferShapeFunc(SLICE, slice_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SLICEWITHAXES, slice_infer_func);
    auto dumb_infer_func = [](Operator &op) { return GRAPH_SUCCESS; };
    OperatorFactoryImpl::RegisterInferShapeFunc("DstNode", dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc("MyNeg", dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(DATA, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(REDUCESUM, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(PARTITIONEDCALL, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMALLREDUCE, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(NETOUTPUT, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(RELU, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(GATHERV2, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CONSTANT, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CONCATV2, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(RESHAPE, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(TRANSPOSE, dumb_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SPLIT, dumb_infer_func);

    ge::KernelFactory::Instance().creator_map_[SLICED] = []() {
      return MakeShared<MockSliceKernel>();
    };
    ExecutionRuntime::SetExecutionRuntime(MakeShared<MockExecutionRuntime>());
  }

  static void TearDownTestCase() {
    OperatorFactoryImpl::operator_infershape_funcs_ = std::move(backup_infer_func_);
    ge::KernelFactory::Instance().creator_map_.erase(SLICED);
  }

  static std::pair<ComputeGraphPtr, NodePtr> CreateGraphAndNode(const std::vector<int64_t> &shape,
                                                                int32_t num_inputs = 0,
                                                                int32_t num_outputs = 1) {
    DEF_GRAPH(test_graph) {
      auto input = OP_CFG("Input").InCnt(num_inputs).OutCnt(num_outputs)
          .TensorDesc(FORMAT_ND, DT_INT32, shape);
      auto dst_node = OP_CFG("DstNode").InCnt(num_outputs).OutCnt(0)
          .TensorDesc(FORMAT_ND, DT_INT32, shape);
      CHAIN(NODE("input_node", input)->NODE("dst_node", dst_node));
    };
    auto root_graph = ToComputeGraph(test_graph);
    auto input_node = root_graph->FindNode("input_node");
    root_graph->TopologicalSorting();
    return std::make_pair(root_graph, input_node);
  }

/*
 *    net_output   (NPU)
 *        |
 *  npu_assign_node   (NPU)
 *        |
 * host_cpu_square_node  (HOST_CPU)
 *        |
 *     npu_data  (NPU)
*/
  static std::pair<ComputeGraphPtr, std::vector<NodePtr>> CreateHeterGraphAndNode(const std::vector<int64_t> &shape,
                                                                                  int32_t num_inputs = 0,
                                                                                  int32_t num_outputs = 1) {
    DEF_GRAPH(test_graph) {
      auto npu_data = OP_CFG("DATA").InCnt(num_inputs).OutCnt(num_outputs)
          .TensorDesc(FORMAT_ND, DT_INT32, shape);
      auto host_cpu_square_node = OP_CFG("Square").InCnt(num_outputs).OutCnt(num_outputs)
          .TensorDesc(FORMAT_ND, DT_INT32, shape);
      auto npu_assign_node = OP_CFG("Assign").InCnt(num_outputs).OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, shape);
      auto net_output = OP_CFG("NetOutput").InCnt(num_outputs).OutCnt(0)
          .TensorDesc(FORMAT_ND, DT_INT32, shape);
      CHAIN(NODE("npu_data", npu_data)
                ->NODE("host_cpu_square_node", host_cpu_square_node)
                ->NODE("npu_assign_node", npu_assign_node)
                ->NODE("net_output", net_output));
    };
    auto root_graph = ToComputeGraph(test_graph);
    auto npu_data = root_graph->FindNode("npu_data");
    auto host_cpu_square_node = root_graph->FindNode("host_cpu_square_node");
    auto npu_assign_node = root_graph->FindNode("npu_assign_node");
    auto net_output = root_graph->FindNode("net_output");
    root_graph->TopologicalSorting();
    std::vector<NodePtr> nodes{npu_data, host_cpu_square_node, npu_assign_node, net_output};
    return std::make_pair(root_graph, nodes);
  }

  static void CreateGraphWithPartitionedCall(ComputeGraphPtr &root_graph, ComputeGraphPtr &subgraph) {
    DEF_GRAPH(g_sub) {
      auto pc_data = OP_CFG(DATA)
          .InCnt(1)
          .OutCnt(1)
          .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto neg = OP_CFG("MyNeg")
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto net_output = OP_CFG(NETOUTPUT)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
      CHAIN(NODE("pc_data", pc_data)->NODE("dst_node", neg)->NODE("pc_NetOutput", net_output));
    };

    subgraph = ToComputeGraph(g_sub);

    DEF_GRAPH(g0) {
      auto constant = OP_CFG(CONSTANT)
          .InCnt(0)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto partitioned_call = OP_CFG(PARTITIONEDCALL)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8})
          .Build("root_PartitionedCall");

      auto relu_op = OP_CFG(RELU)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      partitioned_call->RegisterSubgraphIrName("f", SubgraphType::kStatic);
      partitioned_call->AddSubgraphName(subgraph->GetName());
      partitioned_call->SetSubgraphInstanceName(0, subgraph->GetName());
      CHAIN(NODE("constant", constant)->NODE(partitioned_call)->NODE("root_relu", relu_op));
    };

    root_graph = ToComputeGraph(g0);
    subgraph->SetParentNode(root_graph->FindNode("root_PartitionedCall"));
    subgraph->SetParentGraph(root_graph);
    root_graph->AddSubGraph(subgraph);
    ASSERT_EQ(root_graph->TopologicalSorting(), GRAPH_SUCCESS);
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

  static std::string TensorDeploymentAttr() {
    const std::string &tensor_deployment_attr =
        R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}],
      [{"engine_type": "NPU", "index": [0, 0, 1]}],
      [{"engine_type": "NPU", "index": [0, 0, 2]}],
      [{"engine_type": "NPU", "index": [0, 0, 3]}]
    ],
    "axis_slices": [
      [[0, 2], [2, 4]],
      [[0, 4], [4, 8]]
    ]
  }
}
)";
    return tensor_deployment_attr;
  }

  static std::string TensorDeploymentOnHostDevAttr() {
    const std::string &tensor_deployment_attr =
        R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}, {"engine_type": "HOST_CPU", "index": [0, 0, 0]}],
      [{"engine_type": "NPU", "index": [0, 0, 1]}, {"engine_type": "HOST_CPU", "index": [0, 0, 1]}]
    ],
    "axis_slices": [
      [[0, 2]],
      [[0, 2], [2, 8]]
    ]
  }
}
)";
    return tensor_deployment_attr;
  }

  static std::string SrcNodeDeployment1DevAttr() {
    const std::string &node_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]}
  ]
}
        )";
    return node_deployment_attr;
  }

  static std::string SrcNodeDeploymentAttr() {
    const std::string &node_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1]},
    {"engine_type": "NPU", "index": [0, 0, 2]},
    {"engine_type": "NPU", "index": [0, 0, 3]}
  ]
}
        )";
    return node_deployment_attr;
  }

  static std::string DstNodeDeploymentAttr() {
    const std::string &tensor_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 4]},
    {"engine_type": "NPU", "index": [0, 0, 5]},
    {"engine_type": "NPU", "index": [0, 0, 6]},
    {"engine_type": "NPU", "index": [0, 0, 7]}
  ]
}
        )";
    return tensor_deployment_attr;
  }

  static std::string SrcNodeDeploymentAttrForHostCpu() {
    const std::string &node_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
  ]
}
        )";
    return node_deployment_attr;
  }

  static std::string DstNodeDeploymentAttrForHostCpu() {
    const std::string &node_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
  ]
}
        )";
    return node_deployment_attr;
  }

  static std::string ReshardResForSliceAndSendRecv() {
    return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [2, 4],
            "size": [4, 8]
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 4]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 5]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 6]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 7]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "dst_node", "input_index": 0}
      ]
    }
  ]
]
)";
  }

  static std::string ReshardResForSliceAndSendRecvDstToSrc() {
    return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 4]},
        {"engine_type": "NPU", "index": [0, 0, 5]},
        {"engine_type": "NPU", "index": [0, 0, 6]},
        {"engine_type": "NPU", "index": [0, 0, 7]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 4]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 5]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 6]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 7]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "pc_NetOutput", "input_index": 0}
      ]
    }
  ]
]
    )";
  }

  static std::string ReshardResForSliceAndSendRecvOneToFour() {
    return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {"task_type": "Slice", "offsets": [0, 2], "size": [0, 4]}
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 4]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "dst_node", "input_index": 0}
      ]
    },
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {"task_type": "Slice", "offsets": [0, 2], "size": [4, 8]}
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 5]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "dst_node", "input_index": 0}
      ]
    },
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {"task_type": "Slice", "offsets": [2, 4], "size": [0, 4]}
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 6]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "dst_node", "input_index": 0}
      ]
    },
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {"task_type": "Slice", "offsets": [2, 4], "size": [4, 8]}
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 7]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "dst_node", "input_index": 0}
      ]
    }
  ]
]
)";
  }

  static std::string NodeDeploymentAttr2Dev() {
    const std::string &tensor_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1]}
  ]
}
        )";
    return tensor_deployment_attr;
  }

  static std::string NodeDeploymentAttr2DevAndHost() {
    const std::string &tensor_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
  ]
}
        )";
    return tensor_deployment_attr;
  }

  static std::string NodeDeploymentAttr2Host() {
    const std::string &tensor_deployment_attr =
        R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
  ]
}
        )";
    return tensor_deployment_attr;
  }

  static std::string ReshardBySlice() {
    return R"(
[
    [
        {
            "device_list": [
                {"engine_type": "NPU", "index": [0, 0, 0]}
            ],
            "comm_steps": [
                {
                    "id": 0,
                    "input_ids": [],
                    "comm_task": {"task_type": "Slice", "offsets": [0, 0], "size": [1, 8]}
                }
            ],
            "peer_inputs": [
                {"step_id": 0, "node_name": "Sum", "input_index": 0}
            ]
        },
        {
            "device_list": [
                {"engine_type": "NPU", "index": [0, 0, 1]}
            ],
            "comm_steps": [
                {
                    "id": 0,
                    "input_ids": [],
                    "comm_task": {"task_type": "Slice", "offsets": [1, 0], "size": [1, 8]}
                }
            ],
            "peer_inputs": [
                {"step_id": 0, "node_name": "Sum", "input_index": 0}
            ]
        }
    ]
]
)";
  }

  static std::string ReshardBySliceOnDevHost() {
    return R"(
[
    [
        {
            "device_list": [
                {"engine_type": "NPU", "index": [0, 0, 0]},
                {"engine_type": "NPU", "index": [0, 0, 1]}
            ],
            "comm_steps": [
                {
                    "id": 0,
                    "input_ids": [],
                    "comm_task": {"task_type": "Slice", "offsets": [0, 0], "size": [1, 8]}
                }
            ],
            "peer_inputs": [
                {"step_id": 0, "node_name": "Assign2", "input_index": 0}
            ]
        },
        {
            "device_list": [
                {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
            ],
            "comm_steps": [
                {
                    "id": 0,
                    "input_ids": [],
                    "comm_task": {"task_type": "Slice", "offsets": [1, 0], "size": [1, 8]}
                }
            ],
            "peer_inputs": [
                {"step_id": 0, "node_name": "Assign1", "input_index": 0}
            ]
        }
    ]
]
)";
  }

  static std::string ReshardByAllReduce() {
    return R"(
[
    [
        {
            "output_index": 0,
            "device_list": [
                {"engine_type": "NPU", "index": [0, 0, 0]},
                {"engine_type": "NPU", "index": [0, 0, 1]}
            ],
            "comm_steps": [
                {
                    "id": 0,
                    "input_ids": [],
                    "comm_task": {
                        "task_type": "HcomAllReduce",
                        "parallel_group": "-1",
                        "reduction": "sum",
                        "comm_groups": [
                            [
                                {"engine_type": "NPU", "index": [0, 0, 0]},
                                {"engine_type": "NPU", "index": [0, 0, 1]}
                            ]
                        ]
                    }
                }
            ],
            "peer_inputs": [
                {"step_id": 0, "node_name": "Node_Output", "input_index": 0}
            ]
        }
    ]
]
)";
  }

  static std::map<DeviceIndex, std::vector<int32_t>> DeviceIndexToLogicDeviceMap() {
    std::map<DeviceIndex, std::vector<int32_t>> result;
    for (int32_t i = 0; i < 2; ++i) {
      for (int32_t j = 0; j < 8; ++j) {
        result[DeviceIndex{"NPU", std::vector<int32_t>{0, i, j}}] = {0, i, j, 0};
        result[DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, i, j}}] = {0, i, j, 0};
      }
    }
    return result;
  }
};

std::shared_ptr<std::map<std::string, InferShapeFunc>> TensorParallelPartitionerTest::backup_infer_func_;

TEST_F(TensorParallelPartitionerTest, ApplyReshard_SliceAndSendRecv) {
  auto g_and_n = CreateGraphAndNode({4, 8}, 0, 1);
  auto graph = g_and_n.first;
  const auto &node = g_and_n.second;
  const auto dst_op_desc = graph->FindNode("dst_node")->GetOpDesc();

  AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForSliceAndSendRecv());
  AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, TensorDeploymentAttr());
  AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(graph->FindNode("dst_node")->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttr());
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  auto root_graphs = partitioner.partition_state_.root_graphs_;

  NodeDeployment dst_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*dst_op_desc, dst_node_deployment);
  for (const auto &device_index : dst_node_deployment.devices) {
    const auto tp_graph = root_graphs[graph->GetName()][device_index];
    for (const auto &node : tp_graph->GetDirectNode()) {
      GELOGD("tp_graph ：%s, graph_node_size: %zu, node:%s", tp_graph->GetName().c_str(), tp_graph->GetDirectNodesSize(), node->GetName().c_str());
    }
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 2);
    auto dst_node = tp_graph->FindNode("dst_node");
    ASSERT_TRUE(dst_node != nullptr);
    auto receive_node = tp_graph->FindFirstNodeMatchType(HCOMRECEIVE);
    ASSERT_TRUE(receive_node != nullptr);
    NodeIo dst_node_io("dst_node", 0);
    NodeIo expected_src_node_io(receive_node->GetName(), 0);
    NodeIo src_node_io;
    ASSERT_EQ(partitioner.partition_state_.node_connections_.GetSourceInput(device_index, dst_node_io, src_node_io),
              SUCCESS);
    ASSERT_EQ(src_node_io, expected_src_node_io);
  }
  NodeDeployment src_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*node->GetOpDesc(), src_node_deployment);
  for (const auto &device_index : src_node_deployment.devices) {
    const auto tp_graph = root_graphs[graph->GetName()][device_index];
    for (const auto &node : tp_graph->GetDirectNode()) {
      GELOGD("tp_graph ：%s, graph_node_size: %zu, node:%s", tp_graph->GetName().c_str(), tp_graph->GetDirectNodesSize(), node->GetName().c_str());
    }
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 5);
    auto src_node = tp_graph->FindNode("input_node");
    ASSERT_TRUE(src_node != nullptr);
    auto slice_node = tp_graph->FindFirstNodeMatchType("Slice");
    ASSERT_TRUE(slice_node != nullptr);
    auto send_node = tp_graph->FindFirstNodeMatchType(HCOMSEND);
    ASSERT_TRUE(send_node != nullptr);
    ASSERT_TRUE(src_node->GetOutDataAnchor(0)->IsLinkedWith(slice_node->GetInDataAnchor(0)));
    ASSERT_TRUE(slice_node->GetOutDataAnchor(0)->IsLinkedWith(send_node->GetInDataAnchor(0)));
  }
}

TEST_F(TensorParallelPartitionerTest, BuildShardedGraph_SliceAndSendRecv) {
  auto g_and_n = CreateGraphAndNode({4, 8}, 0, 1);
  auto graph = g_and_n.first;
  const auto &node = g_and_n.second;
  const auto dst_op_desc = graph->FindNode("dst_node")->GetOpDesc();

  AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForSliceAndSendRecv());
  AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, TensorDeploymentAttr());
  AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(graph->FindNode("dst_node")->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttr());
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  auto root_graphs = partitioner.partition_state_.root_graphs_;

  NodeDeployment src_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*node->GetOpDesc(), src_node_deployment);
  for (const auto &device_index : src_node_deployment.devices) {
    const auto tp_graph = root_graphs[graph->GetName()][device_index];
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 5);
    auto src_node = tp_graph->FindNode("input_node");
    ASSERT_TRUE(src_node != nullptr);
    auto slice_node = tp_graph->FindFirstNodeMatchType("Slice");
    ASSERT_TRUE(slice_node != nullptr);
    auto send_node = tp_graph->FindFirstNodeMatchType(HCOMSEND);
    ASSERT_TRUE(send_node != nullptr);
    ASSERT_TRUE(src_node->GetOutDataAnchor(0)->IsLinkedWith(slice_node->GetInDataAnchor(0)));
    ASSERT_TRUE(slice_node->GetOutDataAnchor(0)->IsLinkedWith(send_node->GetInDataAnchor(0)));
  }

  NodeDeployment dst_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*dst_op_desc, dst_node_deployment);
  for (const auto &device_index : dst_node_deployment.devices) {
    const auto tp_graph = root_graphs[graph->GetName()][device_index];
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 2);
    auto dst_node = tp_graph->FindNode("dst_node");
    ASSERT_TRUE(dst_node != nullptr);
    auto receive_node = tp_graph->FindFirstNodeMatchType(HCOMRECEIVE);
    ASSERT_TRUE(receive_node != nullptr);
    NodeIo dst_node_io("dst_node", 0);
    NodeIo expected_src_node_io(receive_node->GetName(), 0);
    NodeIo src_node_io;
    ASSERT_EQ(partitioner.partition_state_.node_connections_.GetSourceInput(device_index, dst_node_io, src_node_io),
              SUCCESS);
    ASSERT_EQ(src_node_io, expected_src_node_io);
  }
}

TEST_F(TensorParallelPartitionerTest, BuildShardedGraph_SliceAndSendRecv_1_to_4) {
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto dst_node = OP_CFG("DstNode").InCnt(1).OutCnt(0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    CHAIN(NODE("data", data)->NODE("dst_node", dst_node));
  };
  auto graph = ToComputeGraph(test_graph);
  graph->TopologicalSorting();
  const auto &data_node = graph->FindNode("data");

  const auto dst_op_desc = graph->FindNode("dst_node")->GetOpDesc();
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForSliceAndSendRecvOneToFour());
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(dst_op_desc, ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttr());
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(graph);
  ASSERT_EQ(partitioner.BuildShardedGraph(graph), SUCCESS);
  auto root_graphs = partitioner.partition_state_.root_graphs_;
  ASSERT_EQ(root_graphs.size(), 1);
  ASSERT_EQ(root_graphs[graph->GetName()].size(), 5);
  DeviceIndex host_device{"HOST_CPU", {0, 0, 0}};
  auto host_graph = root_graphs[graph->GetName()][host_device];
  auto src_node = host_graph->FindNode("data");
  ASSERT_TRUE(src_node != nullptr);

  auto slice_node = host_graph->FindFirstNodeMatchType("Slice");
  ASSERT_TRUE(slice_node != nullptr);
  // 当前HOST_CPU不支持HCOMSEND算子，offload场景下会创建END算子，并将该连接关系转移到NETOUTPUT上（没有NETOUTPUT就创建）
  auto send_node = host_graph->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_TRUE(send_node != nullptr);
  ASSERT_TRUE(src_node->GetOutDataAnchor(0)->IsLinkedWith(slice_node->GetInDataAnchor(0)));
  ASSERT_TRUE(slice_node->GetOutDataAnchor(0)->IsLinkedWith(send_node->GetInDataAnchor(0)));

  NodeDeployment node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*dst_op_desc, node_deployment);
  for (const auto &device_index : node_deployment.devices) {
    const auto tp_graph = root_graphs[graph->GetName()][device_index];
    auto dst_node = tp_graph->FindNode("dst_node");
    ASSERT_TRUE(dst_node != nullptr);
    auto receive_node = tp_graph->FindFirstNodeMatchType(HCOMRECEIVE);
    ASSERT_TRUE(receive_node != nullptr);

    NodeIo dst_node_io("dst_node", 0);
    NodeIo expected_src_node_io(receive_node->GetName(), 0);
    NodeIo src_node_io;
    ASSERT_EQ(partitioner.partition_state_.node_connections_.GetSourceInput(device_index, dst_node_io, src_node_io),
              SUCCESS);
    ASSERT_EQ(src_node_io, expected_src_node_io);
  }
}

TEST_F(TensorParallelPartitionerTest, BuildShardedGraph_PartitionedCall) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr subgraph;
  CreateGraphWithPartitionedCall(root_graph, subgraph);
  ASSERT_TRUE(root_graph != nullptr);

  auto constant_node = root_graph->FindNode("constant");
  auto partitioned_call_node = root_graph->FindNode("root_PartitionedCall");
  auto root_relu_node = root_graph->FindNode("root_relu");

  auto pc_data = subgraph->FindNode("pc_data");
  auto pc_neg_node = subgraph->FindNode("dst_node");
  auto pc_netoutput_node = subgraph->FindNode("pc_NetOutput");

  std::vector<uint8_t> float_value(4 * 8 * sizeof(int32_t));
  auto *int_value = reinterpret_cast<int32_t *>(float_value.data());
  for (int32_t i = 0; i < 32; ++i) {
    int_value[i] = i;
  }
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(float_value);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);

  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(constant_node->GetOpDesc()->MutableOutputDesc(0),
                    ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttr());
  AttrUtils::SetTensor(constant_node->GetOpDesc(), ATTR_NAME_WEIGHTS, value_tensor);
  AttrUtils::SetStr(root_relu_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(pc_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(pc_data->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForSliceAndSendRecv());
  AttrUtils::SetStr(pc_neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttr());
  AttrUtils::SetStr(pc_neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForSliceAndSendRecvDstToSrc());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(root_graph);
  ASSERT_EQ(partitioner.BuildShardedGraph(root_graph), SUCCESS);

  // [0,  1,  2,  3,  4,  5,  6,  7],
  // [8,  9,  10, 11, 12, 13, 14, 15],
  // [16, 17, 18, 19, 20, 21, 22, 23],
  // [24, 25, 26, 27, 28, 29, 30, 31]
  std::vector<std::vector<int32_t>> expected;
  expected.emplace_back(std::vector<int32_t>{{0, 1, 2, 3, 8, 9, 10, 11}});
  expected.emplace_back(std::vector<int32_t>{{4, 5, 6, 7, 12, 13, 14, 15}});
  expected.emplace_back(std::vector<int32_t>{{16, 17, 18, 19, 24, 25, 26, 27}});
  expected.emplace_back(std::vector<int32_t>{{20, 21, 22, 23, 28, 29, 30, 31}});
  for (int32_t i = 0; i < 4; ++i) {
    DeviceIndex device_index{"NPU", {0, 0, i}};
    const auto &const_node = partitioner.partition_state_.all_nodes_by_device_[device_index][constant_node->GetName()];
    ASSERT_TRUE(const_node != nullptr);
    ConstGeTensorPtr sharded_tensor;
    ASSERT_TRUE(AttrUtils::GetTensor(const_node->GetOpDesc(), ATTR_NAME_WEIGHTS, sharded_tensor));
    ASSERT_TRUE(sharded_tensor->GetData().data() != nullptr);
    ASSERT_EQ(sharded_tensor->GetData().size(), 2 * 4 * sizeof(int32_t));
    const auto *const_value = reinterpret_cast<const int32_t *>(sharded_tensor->GetData().data());
    std::vector<int32_t> result(const_value, const_value + 8);
    ASSERT_EQ(result, expected[i]);
  }
}

TEST_F(TensorParallelPartitionerTest, SliceReduceSum) {
  DEF_GRAPH(test_graph) {
    auto input = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto constant = OP_CFG(CONSTANT)
        .InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {2});
    auto reduce_sum = OP_CFG(REDUCESUM).InCnt(2).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    CHAIN(NODE("arg_0", input)->NODE("Sum", reduce_sum)->NODE("Node_Output", net_output));
    CHAIN(NODE("Const", constant)->NODE("Sum", reduce_sum));
  };

  ComputeGraphPtr root_graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(root_graph != nullptr);
  root_graph->TopologicalSorting();

  auto data_node = root_graph->FindFirstNodeMatchType(DATA);
  auto constant_node = root_graph->FindFirstNodeMatchType(CONSTANT);
  auto reduce_sum_node = root_graph->FindFirstNodeMatchType(REDUCESUM);
  auto netoutput_node = root_graph->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_TRUE(reduce_sum_node != nullptr);
  ASSERT_TRUE(constant_node != nullptr);
  ASSERT_TRUE(reduce_sum_node != nullptr);
  ASSERT_TRUE(netoutput_node != nullptr);

  int32_t reduce_axes[2] = {0, 1};
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(reinterpret_cast<uint8_t *>(reduce_axes), 8);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);

  // deploy at 2 device
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(reduce_sum_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  // reshard by add slice after data
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardBySlice());
  AttrUtils::SetStr(reduce_sum_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardByAllReduce());
  root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(root_graph);
  ASSERT_EQ(partitioner.BuildShardedGraph(root_graph), SUCCESS);
}

TEST_F(TensorParallelPartitionerTest, SliceReduceSumConstDevHost) {
  DEF_GRAPH(test_graph) {
    auto input = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto constant = OP_CFG(CONSTANT)
        .InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {2});
    auto reduce_sum = OP_CFG(REDUCESUM).InCnt(2).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    CHAIN(NODE("arg_0", input)->NODE("Sum", reduce_sum)->NODE("Node_Output", net_output));
    CHAIN(NODE("Const", constant)->NODE("Sum", reduce_sum));
    CHAIN(NODE("Const", constant)->NODE("Square", square));
  };

  ComputeGraphPtr root_graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(root_graph != nullptr);
  root_graph->TopologicalSorting();

  auto data_node = root_graph->FindFirstNodeMatchType(DATA);
  auto constant_node = root_graph->FindFirstNodeMatchType(CONSTANT);
  auto reduce_sum_node = root_graph->FindFirstNodeMatchType(REDUCESUM);
  auto netoutput_node = root_graph->FindFirstNodeMatchType(NETOUTPUT);
  auto square_node = root_graph->FindFirstNodeMatchType(SQUARE);
  ASSERT_TRUE(reduce_sum_node != nullptr);
  ASSERT_TRUE(constant_node != nullptr);
  ASSERT_TRUE(reduce_sum_node != nullptr);
  ASSERT_TRUE(netoutput_node != nullptr);
  ASSERT_TRUE(square_node != nullptr);

  int32_t reduce_axes[2] = {0, 1};
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(reinterpret_cast<uint8_t *>(reduce_axes), 8);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);

  // deploy at 2 device
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2DevAndHost());
  AttrUtils::SetStr(reduce_sum_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Host());
  // reshard by add slice after data
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardBySlice());
  root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(root_graph);
  ASSERT_EQ(partitioner.BuildShardedGraph(root_graph), SUCCESS);
  ASSERT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(2)->GetDirectNodesSize(), 2);
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(3)->GetDirectNodesSize(), 2);
}

TEST_F(TensorParallelPartitionerTest, InitGraph_ConstWithShardOnDevHost) {
  DEF_GRAPH(test_graph) {
    auto var1 = OP_CFG(VARIABLE)
        .InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {2, 8});
    auto var2 = OP_CFG(VARIABLE)
        .InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {2, 8});
    auto constant = OP_CFG(CONSTANT)
        .InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {2});
    auto trunc = OP_CFG(RANDOMUNIFORM).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto assign1 = OP_CFG(ASSIGN).InCnt(2).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto assign2 = OP_CFG(ASSIGN).InCnt(2).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {2, 8});
    auto net_output = OP_CFG(NETOUTPUT)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {});
    CHAIN(NODE("Const", constant)->NODE("trunc", trunc)->EDGE(0, 0)->NODE("Assign1", assign1));
    CHAIN(NODE("trunc", trunc)->EDGE(0, 0)->NODE("Assign2", assign2));
    CHAIN(NODE("Var1", var1)->NODE("Assign1", assign1));
    CHAIN(NODE("Var2", var2)->NODE("Assign2", assign2));
    CTRL_CHAIN(NODE("Assign1", assign1)->NODE(NODE_NAME_NET_OUTPUT, net_output));
    CTRL_CHAIN(NODE("Assign2", assign2)->NODE(NODE_NAME_NET_OUTPUT, net_output));
  };

  ComputeGraphPtr root_graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(root_graph != nullptr);

  auto var1_node = root_graph->FindNode("Var1");
  auto var2_node = root_graph->FindNode("Var2");
  auto assign1_node = root_graph->FindNode("Assign1");
  auto assign2_node = root_graph->FindNode("Assign2");
  auto constant_node = root_graph->FindFirstNodeMatchType(CONSTANT);
  auto trunc_node = root_graph->FindFirstNodeMatchType(RANDOMUNIFORM);
  auto netoutput_node = root_graph->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_TRUE(var1_node != nullptr);
  ASSERT_TRUE(constant_node != nullptr);
  ASSERT_TRUE(var2_node != nullptr);
  ASSERT_TRUE(netoutput_node != nullptr);
  ASSERT_TRUE(assign1_node != nullptr);
  ASSERT_TRUE(assign2_node != nullptr);
  ASSERT_TRUE(trunc_node != nullptr);
  root_graph->TopologicalSorting();

  int32_t reduce_axes[2] = {0, 1};
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(reinterpret_cast<uint8_t *>(reduce_axes), 8);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);

  // deploy at 2 device
  AttrUtils::SetStr(var1_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Host());
  AttrUtils::SetStr(assign1_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Host());
  AttrUtils::SetStr(var2_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(assign2_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2Dev());
  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2DevAndHost());
  AttrUtils::SetStr(trunc_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2DevAndHost());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NodeDeploymentAttr2DevAndHost());
  // reshard by add slice after data
  AttrUtils::SetStr(trunc_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardBySliceOnDevHost());
  AttrUtils::SetStr(*(trunc_node->GetOpDesc()->MutableOutputDesc(0)), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentOnHostDevAttr());
  root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(root_graph);
  ASSERT_EQ(partitioner.BuildShardedGraph(root_graph), SUCCESS);
  ASSERT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  std::vector<std::string> engines = {"HOST_CPU", "HOST_CPU", "NPU", "NPU"};
  std::vector<std::string> shapes = {"2,2", "2,6", "2,2", "2,6"};
  int32_t index = 0;
  for (auto &graph : root_graph->GetAllSubgraphs()) {
    EXPECT_EQ(graph->GetDirectNodesSize(), 8);
    trunc_node = graph->FindFirstNodeMatchType(RANDOMUNIFORM);
    ASSERT_TRUE(trunc_node != nullptr);
    ASSERT_TRUE(trunc_node->GetOutDataNodesSize() == 1);
    EXPECT_EQ(trunc_node->GetOutDataNodes().at(0)->GetType(), SLICE);
    auto slice_node = graph->FindFirstNodeMatchType(SLICE);
    ASSERT_TRUE(slice_node != nullptr);
    ASSERT_TRUE(slice_node->GetOutDataNodesSize() == 1);
    EXPECT_EQ(slice_node->GetOutDataNodes().at(0)->GetType(), ASSIGN);
    std::string engine_type;
    (void)AttrUtils::GetStr(graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, engine_type);
    EXPECT_EQ(engines[index], engine_type);
    EXPECT_EQ(shapes[index], slice_node->GetOpDesc()->GetInputDesc(0).GetOriginShape().ToString());
    index++;
  }
}

TEST_F(TensorParallelPartitionerTest, AxisSlicesToTensorSlices) {
  {
    std::vector<std::vector<DimSlice>> axis_slices;
    auto ret = TensorParallelUtils::AxisSlicesToTensorSlices(axis_slices, axis_slices);
    ASSERT_EQ(ret, SUCCESS);
    ASSERT_EQ(axis_slices.size(), 1);
  }

  {
    std::vector<std::vector<DimSlice>> axis_slices(1);
    auto ret = TensorParallelUtils::AxisSlicesToTensorSlices(axis_slices, axis_slices);
    ASSERT_EQ(ret, PARAM_INVALID);
  }
}

TEST_F(TensorParallelPartitionerTest, InitForSpmdMode) {
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_MODEL_DEPLOY_MODE] = kModelDeployModeSpmd;
  graph_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0,1]";
  GetThreadLocalContext().SetGraphOption(graph_options);

  auto graph = std::make_shared<ComputeGraph>("graph");
  const auto device_mapping = DeviceIndexToLogicDeviceMap();
  TensorParallelPartitioner partitioner(graph);
  ASSERT_EQ(partitioner.InitForDeployMode(device_mapping), SUCCESS);
  GetThreadLocalContext().SetGraphOption({});
  ASSERT_EQ(partitioner.partition_state_.selected_device_indices_.size(), 4U);
}

static ComputeGraphPtr BuildControlOpIfGraph() {
  DEF_GRAPH(then_branch) {
    auto data = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});
    CHAIN(NODE("then_arg_0", data)->NODE("then_Node_Output", net_output));
  };

  DEF_GRAPH(else_branch) {
    auto data = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});
    auto neg_op = OP_CFG("Neg")
        .InCnt(1)
        .OutCnt(2)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});
    CHAIN(NODE("else_arg_0", data)->NODE("neg", neg_op)->NODE("else_Node_Output", net_output));
  };

  auto then_graph = ToComputeGraph(then_branch);
  auto else_graph = ToComputeGraph(else_branch);

  DEF_GRAPH(if_graph) {
    auto pred_data = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});

    auto value_data = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});

    auto if_op = OP_CFG(IF)
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8})
        .Build("if");

    if_op->MutableOutputDesc(0)->SetShape(GeShape({4, 8}));
    if_op->RegisterSubgraphIrName("then_branch", SubgraphType::kStatic);
    if_op->RegisterSubgraphIrName("else_branch", SubgraphType::kStatic);
    if_op->AddSubgraphName(then_graph->GetName());
    if_op->SetSubgraphInstanceName(0, then_graph->GetName());
    if_op->AddSubgraphName(else_graph->GetName());
    if_op->SetSubgraphInstanceName(1, else_graph->GetName());

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_FLOAT, {4, 8});

    CHAIN(NODE("arg_pred", pred_data)->NODE(if_op)->NODE("Node_Output", net_output));
    CHAIN(NODE("arg_value", value_data)->NODE(if_op));
  };

  auto root_graph = ToComputeGraph(if_graph);
  auto if_node = root_graph->FindFirstNodeMatchType(IF);
  EXPECT_TRUE(if_node != nullptr);
  then_graph->SetParentNode(if_node);
  then_graph->SetParentGraph(root_graph);
  else_graph->SetParentNode(if_node);
  else_graph->SetParentGraph(root_graph);
  root_graph->AddSubgraph(then_graph);
  root_graph->AddSubgraph(else_graph);
  root_graph->TopologicalSorting();
  return root_graph;
}

TEST_F(TensorParallelPartitionerTest, TestControlOp_If_MarkAttr) {
  auto graph = BuildControlOpIfGraph();
  AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, "0_1");
  for (const auto &node : graph->GetAllNodes()) {
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, TensorDeploymentAttr());
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  }

  const auto device_mapping = DeviceIndexToLogicDeviceMap();
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, device_mapping);

  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);
  ASSERT_EQ(tp::TensorParallelUtils::SinkSubgraphsOwnerShipToPartitionGraph(compute_graph), SUCCESS);
  ASSERT_EQ(compute_graph->GetAllSubgraphs().size(), 4U);
  for (const auto &subgraph : compute_graph->GetAllSubgraphs()) {
    subgraph->SetParentGraph(nullptr);
    subgraph->SetParentNode(nullptr);
    const auto &if_node = subgraph->FindFirstNodeMatchType(IF);
    ASSERT_TRUE(if_node != nullptr);
    DeviceIndex device_index;
    std::string json;
    ASSERT_TRUE(AttrUtils::GetStr(subgraph, ATTR_NAME_DEVICE_INDEX, json));
    ASSERT_EQ(TensorParallelAttrs::FromJson(json, device_index), SUCCESS);
    std::string append_name = "_" + TensorParallelUtils::ShortKey(device_index);
    std::vector<std::string> expected_subgraph_names{"then_branch" + append_name, "else_branch" + append_name};
    ASSERT_EQ(if_node->GetOpDesc()->GetSubgraphInstanceNames(), expected_subgraph_names);
    ASSERT_EQ(subgraph->GetAllNodesSize(), 9U);
    for (const auto &sub_subgraph : subgraph->GetAllSubgraphs()) {
      std::string session_graph_id;
      AttrUtils::GetStr(sub_subgraph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
      ASSERT_EQ(session_graph_id, "0_1");
    }
  }
}

TEST_F(TensorParallelPartitionerTest, TestControlOp_If_MarkAttr_Spmd) {
  auto graph = BuildControlOpIfGraph();
  AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, "0_1");
  for (const auto &node : graph->GetAllNodes()) {
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, TensorDeploymentAttr());
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  }

  const auto device_mapping = DeviceIndexToLogicDeviceMap();
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, device_mapping);

  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_MODEL_DEPLOY_MODE] = kModelDeployModeSpmd;
  graph_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[1]";
  GetThreadLocalContext().SetGraphOption(graph_options);

  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);
  ASSERT_EQ(tp::TensorParallelUtils::SinkSubgraphsOwnerShipToPartitionGraph(compute_graph), SUCCESS);
  GetThreadLocalContext().SetGraphOption({});

  EXPECT_EQ(compute_graph->GetAllSubgraphs().size(), 1U);
  const auto subgraph = compute_graph->GetAllSubgraphs()[0];
  std::cout << subgraph->GetName() << std::endl;
  subgraph->SetParentGraph(nullptr);
  subgraph->SetParentNode(nullptr);
  const auto &if_node = subgraph->FindFirstNodeMatchType(IF);
  ASSERT_TRUE(if_node != nullptr);
  DeviceIndex device_index;
  std::string json;
  ASSERT_TRUE(AttrUtils::GetStr(subgraph, ATTR_NAME_DEVICE_INDEX, json));
  ASSERT_EQ(TensorParallelAttrs::FromJson(json, device_index), SUCCESS);
  std::string append_name = "_" + TensorParallelUtils::ShortKey(device_index);
  std::vector<std::string> expected_subgraph_names{"then_branch" + append_name, "else_branch" + append_name};
  ASSERT_EQ(if_node->GetOpDesc()->GetSubgraphInstanceNames(), expected_subgraph_names);
  ASSERT_EQ(subgraph->GetAllNodesSize(), 9U);

  for (const auto &sub_subgraph : subgraph->GetAllSubgraphs()) {
    std::string session_graph_id;
    AttrUtils::GetStr(sub_subgraph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
    ASSERT_EQ(session_graph_id, "0_1");
  }
}

TEST_F(TensorParallelPartitionerTest, RecoverControlDependencies) {
  std::vector<int64_t> shape{4, 8};
  DEF_GRAPH(test_graph) {
    auto variable = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto identity = OP_CFG(IDENTITY).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto constant = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, shape);
    auto assign = OP_CFG(ASSIGN).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("var", variable)->EDGE(0, 0)->NODE("read_variable", identity)->NODE("Node_Output", net_output));
    CHAIN(NODE("var", variable)->EDGE(0, 0)->NODE("assign", assign)->CTRL_EDGE()->NODE("Node_Output", net_output));
    CHAIN(NODE("const", constant)->EDGE(0, 1)->NODE("assign", assign));
    CHAIN(NODE("assign", assign)->CTRL_EDGE()->NODE("read_variable", identity));
  };

  ComputeGraphPtr graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  for (const auto &node : graph->GetAllNodes()) {
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  }

  const auto &variable_node =  graph->FindFirstNodeMatchType(VARIABLE);
  ASSERT_NE(variable_node, nullptr);

  tp::CommGroup comm_group;
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  tp::CommStep comm_step;
  comm_step.id = 1;
  comm_step.comm_task.task_type = kCommTaskTypeHcomAllReduce;
  comm_step.comm_task.all_reduce_reshard_task = MakeShared<AllReduceReshardTask>();
  comm_step.comm_task.all_reduce_reshard_task->comm_groups.emplace_back(std::move(comm_group));
  OutputReshardRes reshard_res;
  reshard_res.comm_steps.emplace_back(std::move(comm_step));
  reshard_res.peer_inputs.emplace_back(PeerInput{1, "read_variable", 0});
  ReshardAttr reshard_attr;
  reshard_attr.reshard_infos.resize(1U);
  reshard_attr.reshard_infos[0].emplace_back(std::move(reshard_res));

  AttrUtils::SetStr(variable_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, TensorParallelAttrs::ToJson(reshard_attr));
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[1]";
  GetThreadLocalContext().SetGraphOption(graph_options);

  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);
  GetThreadLocalContext().SetGraphOption({});

  auto g0 = compute_graph->GetAllSubgraphs()[0U];
  const auto &reshard_node = g0->FindFirstNodeMatchType(HCOMALLREDUCE);
  const auto &assign_node = g0->FindFirstNodeMatchType(ASSIGN);
  ASSERT_NE(reshard_node, nullptr);
  ASSERT_NE(assign_node, nullptr);
  ASSERT_TRUE(assign_node->GetOutControlAnchor()->IsLinkedWith(reshard_node->GetInControlAnchor()));
}

/**
 * Var
 *  |-----
 *  |     |
 *  |   Neg2  Const
 *  |     |    /
 *  |   Assign
 *  |     :
 *   \   :
 *    Neg
 *     |
 *  NetOutput
 */
TEST_F(TensorParallelPartitionerTest, RecoverControlDependencies_PreventLoop) {
  std::vector<int64_t> shape{4, 8};
  DEF_GRAPH(test_graph) {
    auto variable = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto neg_2 = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto constant = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, shape);
    auto assign = OP_CFG(ASSIGN).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("var", variable)->EDGE(0, 0)->NODE("neg", neg)->NODE("Node_Output", net_output));
    CHAIN(NODE("var", variable)->EDGE(0, 0)->NODE("neg_2", neg_2)->NODE("assign", assign)->CTRL_EDGE()->NODE(
        "Node_Output", net_output));
    CHAIN(NODE("const", constant)->EDGE(0, 1)->NODE("assign", assign));
    CHAIN(NODE("assign", assign)->CTRL_EDGE()->NODE("neg", neg));
  };

  ComputeGraphPtr graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  for (const auto &node : graph->GetAllNodes()) {
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  }

  const auto &variable_node =  graph->FindFirstNodeMatchType(VARIABLE);
  ASSERT_NE(variable_node, nullptr);

  tp::CommGroup comm_group;
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  tp::CommStep comm_step;
  comm_step.id = 1;
  comm_step.comm_task.task_type = kCommTaskTypeHcomAllReduce;
  comm_step.comm_task.all_reduce_reshard_task = MakeShared<AllReduceReshardTask>();
  comm_step.comm_task.all_reduce_reshard_task->comm_groups.emplace_back(std::move(comm_group));
  OutputReshardRes reshard_res;
  reshard_res.comm_steps.emplace_back(std::move(comm_step));
  reshard_res.peer_inputs.emplace_back(PeerInput{1, "neg", 0});
  reshard_res.peer_inputs.emplace_back(PeerInput{1, "neg_2", 0});
  ReshardAttr reshard_attr;
  reshard_attr.reshard_infos.resize(1U);
  reshard_attr.reshard_infos[0].emplace_back(std::move(reshard_res));

  AttrUtils::SetStr(variable_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, TensorParallelAttrs::ToJson(reshard_attr));
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[1]";
  GetThreadLocalContext().SetGraphOption(graph_options);

  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);
  GetThreadLocalContext().SetGraphOption({});

  auto g0 = compute_graph->GetAllSubgraphs()[0U];
  ASSERT_EQ(g0->TopologicalSorting(), GRAPH_SUCCESS);
  const auto &reshard_node = g0->FindFirstNodeMatchType(HCOMALLREDUCE);
  const auto &assign_node = g0->FindFirstNodeMatchType(ASSIGN);
  const auto &neg_node = g0->FindNode("neg");
  ASSERT_NE(reshard_node, nullptr);
  ASSERT_NE(assign_node, nullptr);
  ASSERT_NE(neg_node, nullptr);
  ASSERT_FALSE(assign_node->GetOutControlAnchor()->IsLinkedWith(reshard_node->GetInControlAnchor()));
  ASSERT_TRUE(assign_node->GetOutControlAnchor()->IsLinkedWith(neg_node->GetInControlAnchor()));
}

static std::string ReshardResFor4SliceAnd4SendRecvForSquare() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [0, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 1,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [2, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 2,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [4, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 3,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [6, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 4,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[3, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 4, "node_name": "Square", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor4SliceByAxesAndAllGather() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SliceByAxis",
            "axis_to_slice_deployments": [
              [0, [
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,0]
                  }],
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,1]
                  }],
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,2]
                  }],
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,3]
                  }]
              ]]
            ]
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "HcomAllGather",
              "parallel_group": "-1",
              "output_allocator": "BufferPool",
              "comm_groups": [
                [
                  {"engine_type": "NPU", "index": [0, 0, 0]},
                  {"engine_type": "NPU", "index": [0, 0, 1]},
                  {"engine_type": "NPU", "index": [0, 0, 2]},
                  {"engine_type": "NPU", "index": [0, 0, 3]}
                ]
              ],
              "axis": 1
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "Square", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor4SendRecvAndUniqueConcat() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "UniqueConcat",
            "concat_dim": 0,
            "src_device_indices": [
              {"engine_type": "NPU", "index": [0, 0, 0]},
              {"engine_type": "NPU", "index": [0, 0, 1]},
              {"engine_type": "NPU", "index": [0, 0, 2]},
              {"engine_type": "NPU", "index": [0, 0, 3]}
            ],
            "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}
Shape ge::tp::TensorParallelPartitionerTest::output_shape_{};

/**
 *     Data
 *      |
 *    Square (切dim0)
 *      |
 *   NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_1) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);
  ASSERT_EQ(recv_node_0, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  RuntimeStub::Reset();
}

/**
 *     Data                   Data
 *      |                      |
 *    Square (切dim1) --->    SliceByAxes
 *      |                      |
 *   NetOutput                AllGather
 *                             |
 *                            Square
 *                             |
 *                            NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_SliceByAxes) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4, -1};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
  };
  output_shape_ = Shape({2, 4, -1});
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceByAxesAndAllGather());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICEWITHAXES);
  ASSERT_NE(slice_node, nullptr);
  std::vector<int64_t> expect_slice_out_shape{2, 4, -1};
  EXPECT_EQ(slice_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims(), expect_slice_out_shape);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  output_shape_ = {};
  RuntimeStub::Reset();
}

/**
 *     Data                   Data
 *      |                      |
 *    Square (切dim1) --->    Slice
 *      |                      |
 *   NetOutput                AllGather
 *                             |
 *                            Square
 *                             |
 *                            NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_Slice) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4, 1};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
  };
  output_shape_ = Shape({2, 4, 1});
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceByAxesAndAllGather());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  ASSERT_NE(slice_node, nullptr);
  std::vector<int64_t> expect_slice_out_shape{2, 4, 1};
  EXPECT_EQ(slice_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims(), expect_slice_out_shape);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  RuntimeStub::Reset();
}

static std::string ReshardResFor4SliceAnd4SendRecv_2dims() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [0, 0],
            "size": [4, 0]
          }
        },
        {
          "id": 1,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [4, 0],
            "size": [4, 0]
          }
        },
        {
          "id": 2,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [0, 0],
            "size": [0, 2]
          }
        },
        {
          "id": 3,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [0, 2],
            "size": [0, 2]
          }
        },
        {
          "id": 4,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[3, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 4, "node_name": "Square", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor4SendRecvAndUniqueConcat_2dims() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "UniqueConcat",
            "concat_dim": 0,
            "src_device_indices": [
              {"engine_type": "NPU", "index": [0, 0, 0]},
              {"engine_type": "NPU", "index": [0, 0, 2]}
            ],
            "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
          }
        },
        {
          "id": 2,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "UniqueConcat",
            "concat_dim": 0,
            "src_device_indices": [
              {"engine_type": "NPU", "index": [0, 0, 1]},
              {"engine_type": "NPU", "index": [0, 0, 3]}
            ],
            "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
          }
        },
        {
          "id": 3,
          "input_ids": [[1, 0], [2, 0]],
          "comm_task": {
            "task_type": "UniqueConcat",
            "concat_dim": 1,
            "src_device_indices": [
              {"engine_type": "HOST_CPU", "index": [0, 0, 1]},
              {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
            ],
            "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 3, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}

/**
 *     Data
 *      |
 *    Square (切dim0和dim1)
 *      |
 *   NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_2) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecv_2dims());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat_2dims());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &node_size = output_subgraph->GetAllNodesSize();
  ASSERT_EQ(node_size, 11);
  ASSERT_NE(concat_node, nullptr);
  ASSERT_EQ(recv_node_0, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  RuntimeStub::Reset();
}

static std::string ReshardResForAllGather() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "HcomAllGather",
              "parallel_group": "-1",
              "output_allocator": "BufferPool",
              "comm_groups": [
                [
                  {"engine_type": "NPU", "index": [0, 0, 0]},
                  {"engine_type": "NPU", "index": [0, 0, 1]},
                  {"engine_type": "NPU", "index": [0, 0, 2]},
                  {"engine_type": "NPU", "index": [0, 0, 3]}
                ]
              ],
              "axis": 0
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "Relu", "input_index": 0}
      ]
    }
  ]
]
    )";
}

static std::string ReshardResForAllGatherTranspose() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "HcomAllGather",
              "parallel_group": "-1",
              "output_allocator": "BufferPool",
              "comm_groups": [
                [
                  {"engine_type": "NPU", "index": [0, 0, 0]},
                  {"engine_type": "NPU", "index": [0, 0, 1]},
                  {"engine_type": "NPU", "index": [0, 0, 2]},
                  {"engine_type": "NPU", "index": [0, 0, 3]}
                ]
              ],
              "axis": 0
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "Reshape",
            "shape": [4, -1, 2, 1]
          }
        },
        {
          "id": 2,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "Transpose",
            "perm": [1, 2, 3, 0]
          }
        },
        {
          "id": 3,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "Reshape",
            "shape": [-1, 2, 4]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 3, "node_name": "Relu", "input_index": 0}
      ]
    }
  ]
]
    )";
}

static std::string ReshardResFor4NPU1SendRecv() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}

/**
 *     Data
 *      |
 *    Square (切dim0)
 *      |
 *     Relu (不可切)
 *      |
 *   NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_3) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto relu = OP_CFG(RELU).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("Relu", relu)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto relu_node = graph->FindNode("Relu");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForAllGather());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4NPU1SendRecv());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  ASSERT_EQ(output_subgraph, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  const auto &allgather_node = g0->FindFirstNodeMatchType(HCOMALLGATHER);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  ASSERT_NE(allgather_node, nullptr);
  RuntimeStub::Reset();
}

/**
 *     Data                       Data                        Data
 *      |                          |  \\_______   \____        |
 *    Square (切dim1)            Slice Slice  Slice   Slice   Square
 *      |               -->        |  / _____/  ______/    +   |
 *     Relu (不可切)             NetOutput                     AllGather
 *      |                                                      |
 *   NetOutput                                                Reshape(New)
 *                                                             |
 *                                                            Transpose(New)
 *                                                             |
 *                                                            Reshape(New)
 *                                                             |
 *                                                            Relu
 *                                                             |
 *                                                            NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_9) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{-1, 2, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto relu = OP_CFG(RELU).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("Relu", relu)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto relu_node = graph->FindNode("Relu");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForAllGatherTranspose());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4NPU1SendRecv());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_with_axes_node = input_subgraph->FindFirstNodeMatchType(SLICEWITHAXES);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(send_node_0, nullptr);
  ASSERT_NE(slice_with_axes_node, nullptr);
  std::vector<int64_t> axes;
  std::vector<int64_t> expect_axes{1, 2};
  EXPECT_TRUE(AttrUtils::GetListInt(slice_with_axes_node->GetOpDesc(), "axes", axes));
  EXPECT_EQ(expect_axes, axes);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  ASSERT_EQ(output_subgraph, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  const auto &allgather_node = g0->FindFirstNodeMatchType(HCOMALLGATHER);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  ASSERT_NE(allgather_node, nullptr);
  RuntimeStub::Reset();
}

static std::string ReshardResForHostCpu1SendRecv() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "Square", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor1NPU1SendRecv() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}

/**
 *     Data
 *      |
 *    Square (不可切)
 *      |
 *   NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_4) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeployment1DevAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForHostCpu1SendRecv());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor1NPU1SendRecv());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  ASSERT_EQ(input_subgraph, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  ASSERT_EQ(output_subgraph, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  ASSERT_EQ(g0->GetAllNodesSize(), 3);
  RuntimeStub::Reset();
}

static std::string ReshardResForHostCpu4SendRecvForRelu() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 1,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 2,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 3,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "Relu", "input_index": 0},
        {"step_id": 1, "node_name": "Relu", "input_index": 0},
        {"step_id": 2, "node_name": "Relu", "input_index": 0},
        {"step_id": 3, "node_name": "Relu", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor1NPU1SendRecv1() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "NetOutput", "input_index": 1}
      ]
    }
  ]
]
)";
}

/**
 *     Data              Data
 *      |                 |
 *    Square (切dim0)    Relu (不可切）
 *          \           /
 *            NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_5) {
RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data_0 = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto data_1 = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 1);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto relu = OP_CFG(RELU).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data0", data_0)->NODE("Square", square)->EDGE(0, 0)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Data1", data_1)->NODE("Relu", relu)->EDGE(0, 1)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node_0 = graph->FindNode("Data0");
  auto data_node_1 = graph->FindNode("Data1");
  auto square_node = graph->FindNode("Square");
  auto relu_node = graph->FindNode("Relu");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node_0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(data_node_1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node_0->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(data_node_1->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForHostCpu4SendRecvForRelu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor1NPU1SendRecv1());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);
  ASSERT_EQ(recv_node_0, nullptr);
  ASSERT_EQ(output_subgraph->GetAllNodesSize(), 8);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  RuntimeStub::Reset();
}

static std::string ReshardResForForSquareAndRelu() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [0, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 1,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [2, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 2,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [4, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 3,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [6, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 4,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[3, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 4, "node_name": "Square", "input_index": 0}
      ]
    },
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "Relu", "input_index": 0}
      ]
    }
  ]
]
)";
}

/**
 *                 Data
 *              /        \
 *    Square (切dim0)     Relu (不可切)
 *              \        /
 *              NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_6) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto relu = OP_CFG(RELU).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->EDGE(0, 0)->NODE("Square", square)->EDGE(0, 0)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Data", data)->EDGE(0, 0)->NODE("Relu", relu)->EDGE(0, 1)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto relu_node = graph->FindNode("Relu");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForForSquareAndRelu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor1NPU1SendRecv1());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);
  ASSERT_EQ(recv_node_0, nullptr);
  ASSERT_EQ(output_subgraph->GetAllNodesSize(), 8);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  RuntimeStub::Reset();
}

static std::string ReshardResForForSquareAndNetOutput() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [0, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 1,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [2, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 2,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [4, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 3,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "offsets": [6, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 4,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[3, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 4, "node_name": "Square", "input_index": 0}
      ]
    },
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "NetOutput", "input_index": 1}
      ]
    }
  ]
]
)";
}

/**
 *                 Data
 *              /        \
 *    Square (切dim0)     |
 *              \        /
 *              NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_7) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->EDGE(0, 0)->NODE("Square", square)->EDGE(0, 0)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Data", data)->EDGE(0, 1)->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForForSquareAndNetOutput());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);
  ASSERT_EQ(recv_node_0, nullptr);
  ASSERT_EQ(output_subgraph->GetAllNodesSize(), 8);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  RuntimeStub::Reset();
}

/**
 *           Data
 *            |
 *          Square (不切)
 *        /        \
 *      NoOp        |
 *        \        /
 *         NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_MasterSlave_8) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto noop = OP_CFG(NOOP).InCnt(0).OutCnt(0);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Square", square)->Ctrl()->NODE("NoOp", noop)->Ctrl()->NODE("NetOutput", netoutput));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto noop_node = graph->FindNode("NoOp");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeployment1DevAttr());
  AttrUtils::SetStr(noop_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeployment1DevAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForHostCpu1SendRecv());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor1NPU1SendRecv());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  ASSERT_EQ(input_subgraph, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  ASSERT_EQ(output_subgraph, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  const auto &noop = g0->FindFirstNodeMatchType(NOOP);
  const auto &netoutput = g0->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  ASSERT_EQ(g0->GetAllNodesSize(), 4);
  ASSERT_EQ(noop->GetOutControlAnchor()->IsLinkedWith(netoutput->GetInControlAnchor()), true);
  RuntimeStub::Reset();
}

static std::string ReshardResForNpuDataSendRecv0() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "host_cpu_square_node", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string NpuDataTensorDeploymentAttr0() {
  const std::string &npu_data_tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}]
    ]
  }
}
)";
  return npu_data_tensor_deployment_attr;
}

static std::string NpuDataNodeDeploymentAttr0() {
  const std::string &npu_data_node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]}
  ]
}
        )";
  return npu_data_node_deployment_attr;
}

static std::string ReshardResForSquareSendRecv0() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ],
            "parallel_group": "-1"
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_assign_node", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string CpuSquareTensorDeploymentAttr0() {
  const std::string &cpu_square_tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "HOST_CPU", "index": [0, 0, 0]}]
    ]
  }
}
)";
  return cpu_square_tensor_deployment_attr;
}

static std::string CpuSquareNodeDeploymentAttr0() {
  const std::string &cpu_square_node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
  ]
}
        )";
  return cpu_square_node_deployment_attr;
}

static std::string NpuAssignNodeDeploymentAttr0() {
  const std::string &npu_assign_node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]}
  ]
}
        )";
  return npu_assign_node_deployment_attr;
}

static std::string NpuNodeDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]}
  ]
}
        )";
  return tensor_deployment_attr;
}
static std::string ReshardResForNpuSquareSendRecv1_0() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "host_cpu_square_node0", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResForNpuSquareSendRecv1_1() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "host_cpu_square_node1", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string NpuDataTensorDeploymentAttr1() {
  const std::string &npu_data_tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}]
    ]
  }
}
)";
  return npu_data_tensor_deployment_attr;
}
static std::string CpuNodeDeploymentAttr() {
  const std::string &cpu_square_node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
  ]
}
        )";
  return cpu_square_node_deployment_attr;
}
static std::string CpuTensorDeploymentAttr() {
  const std::string &npu_assign_tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "HOST_CPU", "index": [0, 0, 0]}]
    ]
  }
}
)";
  return npu_assign_tensor_deployment_attr;
}
static std::string ReshardResForCpuAbsSendRecv1_0() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_abs_node0", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResForCpuAbsSendRecv1_1() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_abs_node1", "input_index": 0}
      ]
    }
  ]
]
)";
}
/*
 *    net_output   (NPU)
 *        |
 *  npu_assign_node   (NPU)
 *        |
 * host_cpu_square_node  (HOST_CPU)
 *        |
 *     npu_data  (NPU)
*/
TEST_F(TensorParallelPartitionerTest, BuildShardedGraph_CreateSendRecvP2pNode0_OffloadSmallestNetwork) {
  DEF_GRAPH(test_graph) {
    auto npu_data = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto host_cpu_square_node = OP_CFG(SQUARE).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto npu_assign_node = OP_CFG(ASSIGN).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    CHAIN(NODE("npu_data", npu_data)
              ->NODE("host_cpu_square_node", host_cpu_square_node)
              ->NODE("npu_assign_node", npu_assign_node)
              ->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(test_graph);
  auto npu_data = root_graph->FindNode("npu_data");
  auto host_cpu_square_node = root_graph->FindNode("host_cpu_square_node");
  auto npu_assign_node = root_graph->FindNode("npu_assign_node");
  auto net_output = root_graph->FindNode("net_output");
  root_graph->TopologicalSorting();
  const auto npu_data_op_desc = root_graph->FindNode("npu_data")->GetOpDesc();
  const auto host_cpu_square_op_desc = root_graph->FindNode("host_cpu_square_node")->GetOpDesc();
  const auto npu_assign_opdesc = root_graph->FindNode("npu_assign_node")->GetOpDesc();
  const auto net_output_opdesc = root_graph->FindNode("net_output")->GetOpDesc();

  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForNpuDataSendRecv0());
  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, NpuDataTensorDeploymentAttr0());
  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuDataNodeDeploymentAttr0());

  AttrUtils::SetStr(host_cpu_square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForSquareSendRecv0());
  AttrUtils::SetStr(host_cpu_square_node->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, CpuSquareTensorDeploymentAttr0());
  AttrUtils::SetStr(host_cpu_square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuSquareNodeDeploymentAttr0());

  AttrUtils::SetStr(root_graph->FindNode("npu_assign_node")->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuAssignNodeDeploymentAttr0());
  AttrUtils::SetStr(root_graph->FindNode("net_output")->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuAssignNodeDeploymentAttr0());

  root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(root_graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  auto root_graphs = partitioner.partition_state_.root_graphs_;
  auto graph_names_and_event_defs =
      compute_graph->TryGetExtAttr<std::map<std::string, std::map<std::string, std::vector<Endpoint>>>>("_model_events",
                                                                                                        {});
  EXPECT_EQ(graph_names_and_event_defs.size(), 2L);
  EXPECT_EQ(compute_graph->GetAllSubgraphs().size(), 2L);
  NodeDeployment npu_data_node_deployment;
  NodeDeployment host_cpu_square_node_deployment;
  NodeDeployment npu_assign_node_deployment;
  NodeDeployment npu_netouput_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*npu_data_op_desc, npu_data_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*host_cpu_square_op_desc, host_cpu_square_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*npu_assign_opdesc, npu_assign_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*net_output_opdesc, npu_netouput_node_deployment);
  for (const auto &device_index : npu_data_node_deployment.devices) {
    const auto tp_graph = root_graphs[root_graph->GetName()][device_index];
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 5);
    auto npu_data = tp_graph->FindNode("npu_data");
    ASSERT_TRUE(npu_data != nullptr);
    auto send_node = tp_graph->FindFirstNodeMatchType("HcomSend");
    ASSERT_TRUE(send_node != nullptr);
    auto recv_node = tp_graph->FindFirstNodeMatchType("HcomReceive");
    ASSERT_TRUE(recv_node != nullptr);

    NodeIo src_node_io;
    NodeIo expected_src_node_io("npu_data", 0);
    NodeIo dst_node_io {"host_cpu_square_node", 0};
    (void)partitioner.partition_state_.node_connections_.GetSourceInput(device_index, dst_node_io, src_node_io);
    ASSERT_EQ(src_node_io, expected_src_node_io);
  }
  for (const auto &device_index : host_cpu_square_node_deployment.devices) {
    const auto tp_graph = root_graphs[root_graph->GetName()][device_index];
    auto host_cpu_data = tp_graph->FindFirstNodeMatchType("Data");
    ASSERT_TRUE(host_cpu_data != nullptr);
    auto host_cpu_netoutput = tp_graph->FindFirstNodeMatchType("NetOutput");
    ASSERT_TRUE(host_cpu_netoutput != nullptr);
  }
}


/*
 *    net_output   (NPU)
 *        |
 *  npu_assign_node   (NPU)
 *        |
 * host_cpu_assign_node (HOST_CPU)
 *      \      /
 *    npu_square (NPU)
 *        |
 *     npu_data  (NPU)
*/
static std::string ReshardToHostCpuAttr() {
  return R"(
[
  [
    {
      "device_list": [],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 2]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "host_cpu_square_node", "input_index": 0}
      ]
    }
  ]
]
    )";
}
static std::string SrcNPUNodeDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1]},
    {"engine_type": "NPU", "index": [0, 0, 2]},
    {"engine_type": "NPU", "index": [0, 0, 3]}
  ]
}
        )";
  return tensor_deployment_attr;
}
static std::string HostCpuTensorDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "HOST_CPU", "index": [0, 0, 0]}],
      [{"engine_type": "HOST_CPU", "index": [0, 0, 1]}],
      [{"engine_type": "HOST_CPU", "index": [0, 0, 2]}],
      [{"engine_type": "HOST_CPU", "index": [0, 0, 3]}]
    ]
  }
}
)";
  return tensor_deployment_attr;
}
static std::string HostCpuNodeDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 2]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 3]}
  ]
}
        )";
  return tensor_deployment_attr;
}
static std::string ReshardToNpuAttr() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
        {"engine_type": "HOST_CPU", "index": [0, 0, 1]},
        {"engine_type": "HOST_CPU", "index": [0, 0, 2]},
        {"engine_type": "HOST_CPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              },
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              },
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_assign_node", "input_index": 0}
      ]
    }
  ]
]
)";
}

TEST_F(TensorParallelPartitionerTest, BuildShardedGraph_CreateSendRecvP2pNode1_OffloadWithTpShardingNetwork) {
  DEF_GRAPH(test_graph) {
    auto npu_data = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto host_cpu_square_node = OP_CFG(SQUARE).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto npu_assign_node = OP_CFG(ASSIGN).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    CHAIN(NODE("npu_data", npu_data)
              ->NODE("host_cpu_square_node", host_cpu_square_node)
              ->NODE("npu_assign_node", npu_assign_node)
              ->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(test_graph);
  auto npu_data = root_graph->FindNode("npu_data");
  auto host_cpu_square_node = root_graph->FindNode("host_cpu_square_node");
  auto npu_assign_node = root_graph->FindNode("npu_assign_node");
  auto net_output = root_graph->FindNode("net_output");
  root_graph->TopologicalSorting();
  const auto npu_data_op_desc = root_graph->FindNode("npu_data")->GetOpDesc();
  const auto host_cpu_square_op_desc = root_graph->FindNode("host_cpu_square_node")->GetOpDesc();
  const auto npu_assign_opdesc = root_graph->FindNode("npu_assign_node")->GetOpDesc();
  const auto net_output_opdesc = root_graph->FindNode("net_output")->GetOpDesc();

  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardToHostCpuAttr());
  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, TensorDeploymentAttr());
  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNPUNodeDeploymentAttr());

  AttrUtils::SetStr(host_cpu_square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardToNpuAttr());
  AttrUtils::SetStr(host_cpu_square_node->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, HostCpuTensorDeploymentAttr());
  AttrUtils::SetStr(host_cpu_square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, HostCpuNodeDeploymentAttr());

  AttrUtils::SetStr(root_graph->FindNode("npu_assign_node")->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNPUNodeDeploymentAttr());
  AttrUtils::SetStr(root_graph->FindNode("net_output")->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNPUNodeDeploymentAttr());

  root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(root_graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  auto root_graphs = partitioner.partition_state_.root_graphs_;
  auto graph_names_and_event_defs =
      compute_graph->TryGetExtAttr<std::map<std::string, std::map<std::string, std::vector<Endpoint>>>>("_model_events",
                                                                                                        {});
  EXPECT_EQ(graph_names_and_event_defs.size(), 8L);
  EXPECT_EQ(compute_graph->GetAllSubgraphs().size(), 8L);
  NodeDeployment npu_data_node_deployment;
  NodeDeployment host_cpu_square_node_deployment;
  NodeDeployment npu_assign_node_deployment;
  NodeDeployment npu_netouput_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*npu_data_op_desc, npu_data_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*host_cpu_square_op_desc, host_cpu_square_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*npu_assign_opdesc, npu_assign_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*net_output_opdesc, npu_netouput_node_deployment);
  for (const auto &device_index : npu_data_node_deployment.devices) {
    const auto tp_graph = root_graphs[root_graph->GetName()][device_index];
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 5);
    auto npu_data = tp_graph->FindNode("npu_data");
    ASSERT_TRUE(npu_data != nullptr);
    auto send_node = tp_graph->FindFirstNodeMatchType("HcomSend");
    ASSERT_TRUE(send_node != nullptr);
    auto recv_node = tp_graph->FindFirstNodeMatchType("HcomReceive");
    ASSERT_TRUE(recv_node != nullptr);

    NodeIo src_node_io;
    NodeIo expected_src_node_io("npu_data", 0);
    NodeIo dst_node_io {"host_cpu_square_node", 0};
    (void)partitioner.partition_state_.node_connections_.GetSourceInput(device_index, dst_node_io, src_node_io);
    ASSERT_EQ(src_node_io, expected_src_node_io);
  }
  for (const auto &device_index : host_cpu_square_node_deployment.devices) {
    const auto tp_graph = root_graphs[root_graph->GetName()][device_index];
    auto host_cpu_data = tp_graph->FindFirstNodeMatchType("Data");
    ASSERT_TRUE(host_cpu_data != nullptr);
    auto host_cpu_netoutput = tp_graph->FindFirstNodeMatchType("NetOutput");
    ASSERT_TRUE(host_cpu_netoutput != nullptr);
  }
}

TEST_F(TensorParallelPartitionerTest, BuildShardedGraph_CreateSendRecvP2pNode2_OffloadMultiOptimizerNetwork) {
  DEF_GRAPH(root_graph_name) {
   auto npu_data_opdesc = OP_CFG(DATA)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128,3,224,224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128,3,224,224})
       .Build("npu_data");
   auto npu_square_opdesc0 = OP_CFG(SQUARE)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("npu_square_node0");
   auto npu_square_opdesc1 = OP_CFG(SQUARE)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("npu_square_node1");
   auto npu_abs_opdesc0 = OP_CFG(ABSVAL)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("npu_abs_node0");
   auto npu_abs_opdesc1 = OP_CFG(ABSVAL)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("npu_abs_node1");
   auto npu_add_opdesc = OP_CFG(ADD)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(2)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("npu_add_node");

   auto host_cpu_square_opdesc0 = OP_CFG(SQUARE)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("host_cpu_square_node0");
   auto host_cpu_square_opdesc1 = OP_CFG(SQUARE)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("host_cpu_square_node1");
   auto host_cpu_add_opdesc = OP_CFG(ADD)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(2)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("host_cpu_add_node");
   auto host_cpu_abs_opdesc0 = OP_CFG(ABSVAL)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("host_cpu_abs_node0");
   auto host_cpu_abs_opdesc1 = OP_CFG(ABSVAL)
       .Attr(ATTR_NAME_INDEX, 0)
       .InCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .OutCnt(1)
       .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
       .Build("host_cpu_abs_node1");
   auto root_net_output_opdesc = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("root_net_output_node");
   CHAIN(NODE(npu_data_opdesc)->EDGE(0, 0)->NODE(npu_square_opdesc0)->NODE(host_cpu_square_opdesc0));
   CHAIN(NODE(npu_data_opdesc)->EDGE(0, 0)->NODE(npu_square_opdesc1)->NODE(host_cpu_square_opdesc1));

   CHAIN(NODE(host_cpu_square_opdesc0)->EDGE(0, 0)->NODE(host_cpu_add_opdesc)->EDGE(0, 0)->NODE(host_cpu_abs_opdesc0));
   CHAIN(NODE(host_cpu_square_opdesc1)->EDGE(0, 1)->NODE(host_cpu_add_opdesc)->EDGE(0, 0)->NODE(host_cpu_abs_opdesc1));

   CHAIN(NODE(host_cpu_abs_opdesc0)->NODE(npu_abs_opdesc0)->EDGE(0, 0)->NODE(npu_add_opdesc));
   CHAIN(NODE(host_cpu_abs_opdesc1)->NODE(npu_abs_opdesc1)->EDGE(0, 1)->NODE(npu_add_opdesc));

   CHAIN(NODE(npu_add_opdesc)->NODE(root_net_output_opdesc));
   //  CHAIN(NODE(npu_data_opdesc)->CTRL_EDGE()->NODE(root_net_output));  // 控制边
 };

  auto compute_root_graph = ToComputeGraph(root_graph_name);
  compute_root_graph->TopologicalSorting();

  auto host_cpu_square_node0 = compute_root_graph->FindNode("host_cpu_square_node0");
  auto host_cpu_square_node1 = compute_root_graph->FindNode("host_cpu_square_node1");
  auto host_cpu_add_node = compute_root_graph->FindNode("host_cpu_add_node");
  auto host_cpu_abs_node0 = compute_root_graph->FindNode("host_cpu_abs_node0");
  auto host_cpu_abs_node1 = compute_root_graph->FindNode("host_cpu_abs_node1");

  auto npu_data = compute_root_graph->FindNode("npu_data");
  auto npu_square_node0 = compute_root_graph->FindNode("npu_square_node0");
  auto npu_square_node1 = compute_root_graph->FindNode("npu_square_node1");
  auto npu_abs_node0 = compute_root_graph->FindNode("npu_abs_node0");
  auto npu_abs_node1 = compute_root_graph->FindNode("npu_abs_node1");
  auto npu_add_node = compute_root_graph->FindNode("npu_add_node");
  auto root_net_output_node = compute_root_graph->FindNode("root_net_output_node");


  // (1) 部署在NPU节点，
  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(npu_abs_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(npu_abs_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(npu_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(root_net_output_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());


  // NPU square0节点
  AttrUtils::SetStr(npu_square_node0->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForNpuSquareSendRecv1_0());
  AttrUtils::SetStr(npu_square_node0->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, NpuDataTensorDeploymentAttr1());
  AttrUtils::SetStr(npu_square_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  // NPU square1节点
  AttrUtils::SetStr(npu_square_node1->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForNpuSquareSendRecv1_1());
  AttrUtils::SetStr(npu_square_node1->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, NpuDataTensorDeploymentAttr1());
  AttrUtils::SetStr(npu_square_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());

  // HOST_CPU square0节点
  AttrUtils::SetStr(host_cpu_square_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());
  // HOST_CPU square1节点
  AttrUtils::SetStr(host_cpu_square_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());
  // HOST_CPU add 节点
  AttrUtils::SetStr(host_cpu_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());

  //  HOST_CPU abs0 节点
  AttrUtils::SetStr(host_cpu_abs_node0->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForCpuAbsSendRecv1_0());
  AttrUtils::SetStr(host_cpu_abs_node0->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, CpuTensorDeploymentAttr());
  AttrUtils::SetStr(host_cpu_abs_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());

  //  HOST_CPU abs1 节点
  AttrUtils::SetStr(host_cpu_abs_node1->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForCpuAbsSendRecv1_1());
  AttrUtils::SetStr(host_cpu_abs_node1->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, CpuTensorDeploymentAttr());
  AttrUtils::SetStr(host_cpu_abs_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());

  // (5) 设置 <deviceIndex, Logic_device_id>的映射关系
  compute_root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(compute_root_graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  auto root_graphs = partitioner.partition_state_.root_graphs_;
  NodeDeployment npu_data_node_deployment;
  NodeDeployment host_cpu_add_node_deployment;
  TensorParallelUtils::GetDeviceDeployment(*npu_data->GetOpDesc(), npu_data_node_deployment);
  TensorParallelUtils::GetDeviceDeployment(*host_cpu_add_node->GetOpDesc(), host_cpu_add_node_deployment);
  for (const auto &device_index : npu_data_node_deployment.devices) {
    const auto tp_graph = root_graphs[compute_root_graph->GetName()][device_index];
    GELOGD("tp_graph ：%s, graph_node_size: %zu", tp_graph->GetName().c_str(), tp_graph->GetDirectNodesSize());
    ASSERT_EQ(tp_graph->GetDirectNodesSize(), 11);
    auto npu_data = tp_graph->FindNode("npu_data");
    ASSERT_TRUE(npu_data != nullptr);
    auto send_node = tp_graph->FindFirstNodeMatchType("HcomSend");
    ASSERT_TRUE(send_node != nullptr);
    auto recv_node = tp_graph->FindFirstNodeMatchType("HcomReceive");
    ASSERT_TRUE(recv_node != nullptr);
  }
  for (const auto &device_index : host_cpu_add_node_deployment.devices) {
    const auto tp_graph = root_graphs[compute_root_graph->GetName()][device_index];
    auto host_cpu_data = tp_graph->FindFirstNodeMatchType("Data");
    ASSERT_TRUE(host_cpu_data != nullptr);
    auto host_cpu_netoutput = tp_graph->FindFirstNodeMatchType("NetOutput");
    ASSERT_TRUE(host_cpu_netoutput != nullptr);
    GELOGD("tp_graph ：%s, graph_node_size: %zu", tp_graph->GetName().c_str(), tp_graph->GetDirectNodesSize());
    for (const auto &node : tp_graph->GetDirectNode()) {
      GELOGD("  node: %s, nodeType: %s", node->GetName().c_str(), node->GetType().c_str());
    }
  }
}

/*
 *  data0    data1
 *    |        |
 *  abs0     abs1
 *    |       |
 *   END    netoutput
 *        |
 *        |
 *        |
 *
 *    *  data0    data1
 *    |        |
 *  abs0     abs1
 *    |       |
 *    netoutput
 * */
TEST_F(TensorParallelPartitionerTest, ShardedGraphBuilder_HandleEndsWithNetOutPut_SubgraphWithEndsAndNetoutput) {
  DEF_GRAPH(root_graph_name) {
    auto npu_data0 = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto npu_data1 = OP_CFG(DATA).InCnt(1).OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto abs0 = OP_CFG(ABSVAL).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto abs1 = OP_CFG(ABSVAL).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto end = OP_CFG(END).InCnt(1).OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    CHAIN(NODE("npu_data0", npu_data0)->NODE("abs0", abs0)->NODE("end", end));
    CHAIN(NODE("npu_data1", npu_data1)->NODE("abs1", abs1)->NODE("net_output", net_output));
  };
  auto compute_root_graph = ToComputeGraph(root_graph_name);
  compute_root_graph->TopologicalSorting();
  std::vector<NodePtr> ends{compute_root_graph->FindNode("end")};

  ShardedGraphBuilder graph_builder(compute_root_graph, nullptr);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(graph_builder.HandleEndsWithNetOutPut(compute_root_graph, ends), SUCCESS);
  auto end = compute_root_graph->FindFirstNodeMatchType(END);
  ASSERT_TRUE(end == nullptr);
}

/**
 *     Data  Const
 *      |  / (控制边)
 *    Square (切dim0)
 *      |
 *   NetOutput
 */
TEST_F(TensorParallelPartitionerTest, BuildShardGraph_InputControlConstNode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto constant = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Constant", constant)->CTRL_EDGE()->NODE("Square", square));
  };
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto constant_node = graph->FindNode("Constant");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  std::vector<uint8_t> float_value(4 * 8 * sizeof(DT_FLOAT));
  auto *int_value = reinterpret_cast<float32_t *>(float_value.data());
  for (int32_t i = 0; i < 32; ++i) {
    int_value[i] = i;
  }
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(float_value);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr compute_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(compute_graph), SUCCESS);

  const auto &input_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_0");
  const auto &slice_node = input_subgraph->FindFirstNodeMatchType(SLICE);
  const auto &send_node_0 = input_subgraph->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_NE(slice_node, nullptr);
  ASSERT_EQ(send_node_0, nullptr);

  const auto &output_subgraph = compute_graph->GetSubgraph(compute_graph->GetName() + "_HOST_CPU_0_0_1");
  const auto &concat_node = output_subgraph->FindFirstNodeMatchType(CONCATV2);
  const auto &recv_node_0 = output_subgraph->FindFirstNodeMatchType(HCOMRECEIVE);
  ASSERT_NE(concat_node, nullptr);
  ASSERT_EQ(recv_node_0, nullptr);

  const auto &g0 = compute_graph->GetSubgraph(compute_graph->GetName() + "_NPU_0_0_0");
  const auto &recv_node_1 = g0->FindFirstNodeMatchType(HCOMRECEIVE);
  const auto &send_node_1 = g0->FindFirstNodeMatchType(HCOMSEND);
  ASSERT_EQ(recv_node_1, nullptr);
  ASSERT_EQ(send_node_1, nullptr);
  RuntimeStub::Reset();
}
}  // namespace tp
}  // namespace ge
