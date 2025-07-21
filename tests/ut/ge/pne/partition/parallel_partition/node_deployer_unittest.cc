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
#include "graph/passes/graph_builder_utils.h"
#include "graph/utils/constant_utils.h"
#include "common/file_constant_utils.h"
#include "ut/ge/ffts_plus_proto_tools.h"

#include "macro_utils/dt_public_scope.h"
#include "graph/operator_factory_impl.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_applier.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/node_deployer.h"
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
}  // namespace

class NodeDeployerTest : public testing::Test {
 protected:
  static std::shared_ptr<std::map<std::string, InferShapeFunc>> backup_infer_func_;

  static void SetUpTestCase() {
    RegisterOpCreator(SLICED, {"x"}, {"y"});
    backup_infer_func_ = std::move(OperatorFactoryImpl::operator_infershape_funcs_);
    ge::KernelFactory::Instance().creator_map_[SLICED] = []() {
      return MakeShared<MockSliceKernel>();
    };
  }

  static void TearDownTestCase() {
    OperatorFactoryImpl::operator_infershape_funcs_ = std::move(backup_infer_func_);
    ge::KernelFactory::Instance().creator_map_.erase(SLICED);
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

std::shared_ptr<std::map<std::string, InferShapeFunc>> NodeDeployerTest::backup_infer_func_;

TEST_F(NodeDeployerTest, TestReadFileConstantByTpOffset) {
  ge::ut::GraphBuilder builder("graph");
  auto const1 = builder.AddNode("const1", "Const", 0, 1, FORMAT_NCHW, DT_UINT8, {1, 8, 2, 2});
  ge::GeTensorPtr tensor = std::make_shared<GeTensor>();
  std::vector<uint8_t> value(8 * 2 * 2);
  std::vector<int64_t> shape{1, 8, 2, 2};
  tensor->MutableTensorDesc().SetShape(GeShape(shape));
  tensor->SetData(value);
  tensor->MutableTensorDesc().SetDataType(DT_UINT8);
  tensor->MutableTensorDesc().SetFormat(FORMAT_NCHW);
  ConstantUtils::SetWeight(const1->GetOpDesc(), 0, tensor);
  (void)AttrUtils::SetStr(const1->GetOpDesc(), ATTR_NAME_WEIGHT_SHA256, "1234567");
  auto graph = builder.GetGraph();
  auto ret = FileConstantUtils::ConvertConstToFileConst(graph);
  EXPECT_EQ(ret, SUCCESS);

  auto fileconstant_node = graph->FindFirstNodeMatchType(FILECONSTANT);
  ASSERT_NE(fileconstant_node, nullptr);
  const std::string &tensor_deployment_attr = R"(
      {
        "shard_deployment": {
          "device_indices_each_slice": [
            [{"engine_type": "NPU", "index": [0, 0, 0]}],
            [{"engine_type": "NPU", "index": [0, 0, 1]}],
            [{"engine_type": "NPU", "index": [0, 0, 2]}],
            [{"engine_type": "NPU", "index": [0, 0, 3]}]
          ],
          "axis_slices": [
            [[0, 1]],
            [[0, 2], [2, 4], [4, 6], [6, 8]],
            [[0, 2]],
            [[0, 2]]
          ]
        }
      }
  )";
  ASSERT_GT(fileconstant_node->GetOpDesc()->GetAllOutputsDescSize(), 0);
  auto output_desc = fileconstant_node->GetOpDesc()->MutableOutputDesc(0);
  AttrUtils::SetStr(fileconstant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(output_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_attr);
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(graph);
  partitioner.Initialize();
  ASSERT_GT(partitioner.root_graph_->GetDirectNodesSize(), 0);
  for (const auto &node : partitioner.root_graph_->GetDirectNode()) {
    NodeDeployer node_deployer(&partitioner.partition_state_, node);
    ASSERT_EQ(node_deployer.DeployNode(), SUCCESS);
    for (auto &fut : partitioner.partition_state_.fut_rets) {
      ASSERT_EQ(fut.get(), SUCCESS);
    }
    DeviceIndex device_index{"NPU", {0, 0, 0}};
    auto tp_graph = partitioner.partition_state_.GetOrCreateGraph(device_index, node_deployer.orig_graph_name_);
    auto sliced_node = tp_graph->FindFirstNodeMatchType(CONSTANT);
    ASSERT_EQ(sliced_node != nullptr, true);
    std::vector<int64_t> dims{1, 2, 2, 2};
    ASSERT_EQ(sliced_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims(), dims);
  }
}

TEST_F(NodeDeployerTest, TestReadFileConstantDirectly) {
  ge::ut::GraphBuilder builder("graph");
  auto const1 = builder.AddNode("const1", "Const", 0, 1, FORMAT_NCHW, DT_UINT8, {1, 8, 2, 2});
  ge::GeTensorPtr tensor = std::make_shared<GeTensor>();
  std::vector<uint8_t> value(8 * 2 * 2);
  std::vector<int64_t> shape{1, 8, 2, 2};
  tensor->MutableTensorDesc().SetShape(GeShape(shape));
  tensor->SetData(value);
  tensor->MutableTensorDesc().SetDataType(DT_UINT8);
  ConstantUtils::SetWeight(const1->GetOpDesc(), 0, tensor);
  (void)AttrUtils::SetStr(const1->GetOpDesc(), ATTR_NAME_WEIGHT_SHA256, "1234567");
  auto graph = builder.GetGraph();
  auto ret = FileConstantUtils::ConvertConstToFileConst(graph);
  EXPECT_EQ(ret, SUCCESS);

  auto fileconstant_node = graph->FindFirstNodeMatchType(FILECONSTANT);
  ASSERT_NE(fileconstant_node, nullptr);
  const std::string &tensor_deployment_attr = R"(
      {
        "shard_deployment": {
          "device_indices_each_slice": [
            [{"engine_type": "NPU", "index": [0, 0, 0]}],
            [{"engine_type": "NPU", "index": [0, 0, 1]}],
            [{"engine_type": "NPU", "index": [0, 0, 2]}],
            [{"engine_type": "NPU", "index": [0, 0, 3]}]
          ],
          "axis_slices": [
            [[0, 1]],
            [[0, 4], [4, 8]],
            [[0, 1], [1, 2]],
            [[0, 2]]
          ]
        }
      }
  )";
  ASSERT_GT(fileconstant_node->GetOpDesc()->GetAllOutputsDescSize(), 0);
  auto output_desc = fileconstant_node->GetOpDesc()->MutableOutputDesc(0);
  AttrUtils::SetStr(fileconstant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(output_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_attr);
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  TensorParallelPartitioner partitioner(graph);
  partitioner.Initialize();
  ASSERT_GT(partitioner.root_graph_->GetDirectNodesSize(), 0);
  for (const auto &node : partitioner.root_graph_->GetDirectNode()) {
    NodeDeployer node_deployer(&partitioner.partition_state_, node);
    ASSERT_EQ(node_deployer.DeployNode(), SUCCESS);
    for (auto &fut : partitioner.partition_state_.fut_rets) {
      ASSERT_EQ(fut.get(), SUCCESS);
    }
    DeviceIndex device_index{"NPU", {0, 0, 0}};
    auto tp_graph = partitioner.partition_state_.GetOrCreateGraph(device_index, node_deployer.orig_graph_name_);
    auto sliced_node = tp_graph->FindFirstNodeMatchType(CONSTANT);
    ASSERT_EQ(sliced_node != nullptr, true);
    std::vector<int64_t> dims{1, 4, 1, 2};
    ASSERT_EQ(sliced_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims(), dims);
  }
}

TEST_F(NodeDeployerTest, TestRefData) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  GeRootModelPtr ge_root_model = std::make_shared<GeRootModel>();
  EXPECT_EQ(ge_root_model->Initialize(graph), SUCCESS);
  ge_root_model->SetModelName("test_name");

  NodePtr node = CreateNode(*graph, "refdata", ge::REFDATA, 1, 1);
  node->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape({1, 16, 16, 16}));
  node->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({1, 16, 16, 16}));

  dlog_setlevel(0, 0, 0);
  TensorParallelPartitioner partitioner(graph);
  partitioner.Initialize();
  NodeDeployer node_deployer(&partitioner.partition_state_, node);
  ASSERT_EQ(node_deployer.UpdateRefDataTensorDescSize(node), SUCCESS);
  DeviceIndex device_index{"NPU", {0, 0, 1}};
  tp::DimSlice dim_slice;
  dim_slice.begin = 0;
  dim_slice.end = 8;
  std::map<DeviceIndex, std::vector<DimSlice>> slice;
  slice[device_index].emplace_back(dim_slice);
  node_deployer.inputs_is_sharded_.emplace_back(true);
  node_deployer.tensor_sharding_by_input_.emplace_back(slice);
  ASSERT_EQ(node_deployer.UpdateNodeInputs(node, device_index), SUCCESS);
  dlog_setlevel(3, 3, 0);
}

}  // namespace tp
}  // namespace ge
