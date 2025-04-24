/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "can_fuse/backend/asc_backend_fusion_decider.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/node.h"
#include "graph/utils/graph_utils.h"
#include "graph/operator_factory.h"
#include "graph/utils/op_desc_utils.h"
#include "ascir_ops.h"
#include "utils/autofuse_attrs.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "can_fuse/fusion_strategy_solver.h"
#include "utils/auto_fuse_config.h"
#include "post_process/asc_backend_post_processor.h"
#include "ascgen_log.h"
#include "utils/autofuse_utils.h"

namespace ge {
class AscBackendFusionDeciderTest : public testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_DEBUG, 0);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
};

namespace {
class GraphBuilder {
 public:
  GraphBuilder(const std::string &name) {
    graph_ = std::make_shared<ComputeGraph>(name);
  }

  GraphBuilder(const std::string &name, const std::string &node_type) {
    graph_ = std::make_shared<ComputeGraph>(name);
    node_type_ = node_type;
  }

  NodePtr AddNode(const std::string &name, const std::string &type, int32_t in_cnt, int32_t out_cnt,
                  Format format = FORMAT_NCHW, DataType data_type = DT_FLOAT,
                  std::vector<int64_t> shape = {1, 1, 1, 1}) {
    auto tensor_desc = std::make_shared<GeTensorDesc>();
    tensor_desc->SetShape(GeShape(std::move(shape)));
    tensor_desc->SetFormat(format);
    tensor_desc->SetDataType(data_type);
    tensor_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();

    auto op_desc = std::make_shared<OpDesc>(name, (node_type_ == "") ? type : "AscBackend");
    for (int32_t i = 0; i < in_cnt; ++i) {
      op_desc->AddInputDesc(tensor_desc->Clone());
    }
    for (int32_t i = 0; i < out_cnt; ++i) {
      op_desc->AddOutputDesc(tensor_desc->Clone());
    }
    op_desc->AddInferFunc([](Operator &op) { return GRAPH_SUCCESS; });
    return graph_->AddNode(op_desc);
  }

  void AddDataEdge(const NodePtr &src_node, int32_t src_idx, const NodePtr &dst_node, int32_t dst_idx) {
    GraphUtils::AddEdge(src_node->GetOutDataAnchor(src_idx), dst_node->GetInDataAnchor(dst_idx));
  }

  NodePtr AddNodeByIr(const std::string &op_name, const std::string &op_type) {
    auto op = ge::OperatorFactory::CreateOperator(op_name.c_str(), op_type.c_str());
    if (op.IsEmpty()) {
      return nullptr;
    }
    OpDescPtr op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
    return graph_->AddNode(op_desc);
  }

  void AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node) {
    GraphUtils::AddEdge(src_node->GetOutControlAnchor(), dst_node->GetInControlAnchor());
  }

  ComputeGraphPtr GetGraph() {
    graph_->TopologicalSorting();
    return graph_;
  }

 private:
  ComputeGraphPtr graph_;
  std::string node_type_;
};

/**
 *      netoutput1
 *         |
 *       shapeNo1
 *        |
 *      addnYes1
 *     /    \.
 *   /       \.
 * const1   const2
 */
ComputeGraphPtr BuildGraph1(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto const1 = builder.AddNode("const1", "CONSTANT", 0, 1);
  auto const2 = builder.AddNode("const2", "CONSTANT", 0, 1);
  auto addn1 = builder.AddNode("addn1", "AddNYes", 2, 1);
  auto shape1 = builder.AddNode("shape1", "ShapeNo", 1, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NETOUTPUT", 1, 0);

  builder.AddDataEdge(const1, 0, addn1, 0);
  builder.AddDataEdge(const2, 0, addn1, 1);
  builder.AddDataEdge(addn1, 0, shape1, 0);
  builder.AddDataEdge(shape1, 0, netoutput1, 0);

  return builder.GetGraph();
}

/**
 *
 *          netoutput1
 *        /   \      \.
 *     add1  assign1   \.
 *    /   \  /     \     \.
 * var1  var2    const1  var3
 */
ComputeGraphPtr BuildGraph2(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto var1 = builder.AddNode("var1", "Variable", 0, 1);
  auto var2 = builder.AddNode("var2", "VariableV2", 0, 1);
  auto var3 = builder.AddNode("var3", "VarHandleOp", 0, 1);
  auto const1 = builder.AddNode("const1", "Const", 0, 1);
  auto add1 = builder.AddNode("add1", "Add", 2, 1);
  auto assign1 = builder.AddNode("assign1", "Assign", 2, 1);
  auto netoutput1 = builder.AddNode("netoutput1", "Netoutput", 3, 0);

  builder.AddDataEdge(var1, 0, add1, 0);
  builder.AddDataEdge(var2, 0, add1, 1);
  builder.AddDataEdge(var2, 0, assign1, 1);
  builder.AddDataEdge(var3, 0, netoutput1, 2);
  builder.AddDataEdge(const1, 0, assign1, 0);
  builder.AddDataEdge(add1, 0, netoutput1, 0);
  builder.AddDataEdge(assign1, 0, netoutput1, 1);

  return builder.GetGraph();
}

/**
 *         netoutput1
 *          /       \.
 *    shapeNo1     add1
 *         \      /   |
 *      huberLoss1    |
 *    /      |    \   |
 *  /       |      \  |
 * const1  const2  const3
 */
ComputeGraphPtr BuildGraph3(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto const1 = builder.AddNode("const1", "Const", 0, 1);
  auto const2 = builder.AddNode("const2", "Const", 0, 1);
  auto const3 = builder.AddNode("const3", "Const", 0, 1);
  auto huberLoss1 = builder.AddNode("huberLoss1", "HuberLossYes", 3, 2);
  auto shape1 = builder.AddNode("shape1", "ShapeNo", 1, 1);
  auto add1 = builder.AddNode("add1", "Add", 2, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NetOutput", 2, 0);

  builder.AddDataEdge(const1, 0, huberLoss1, 0);
  builder.AddDataEdge(const2, 0, huberLoss1, 1);
  builder.AddDataEdge(const3, 0, huberLoss1, 2);
  builder.AddDataEdge(huberLoss1, 0, shape1, 0);
  builder.AddDataEdge(huberLoss1, 1, add1, 0);
  builder.AddDataEdge(shape1, 0, netoutput1, 0);
  builder.AddDataEdge(add1, 0, netoutput1, 1);
  builder.AddDataEdge(const3, 0, add1, 1);
  return builder.GetGraph();
}

/**
 *    const0  const1
 *       \    /
 *        add0
 * const2   |    const3
 *   \    /   \   /
 *    add1    add2
 *     |       |
 *     netoutput
 */
ComputeGraphPtr BuildGraph4(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto const0 = builder.AddNode("const0", "Const", 0, 1);
  auto const1 = builder.AddNode("const1", "Const", 0, 1);
  auto const2 = builder.AddNode("const2", "Const", 0, 1);
  auto const3 = builder.AddNode("const3", "Const", 0, 1);
  auto add0 = builder.AddNode("add0", "Add", 2, 1);
  auto add1 = builder.AddNode("add1", "Add", 2, 1);
  auto add2 = builder.AddNode("add2", "Add", 2, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NetOutput", 2, 0);

  builder.AddDataEdge(const0, 0, add0, 0);
  builder.AddDataEdge(const1, 0, add0, 1);
  builder.AddDataEdge(const2, 0, add1, 0);
  builder.AddDataEdge(add0, 0, add1, 1);
  builder.AddDataEdge(add0, 0, add2, 0);
  builder.AddDataEdge(const3, 0, add2, 1);
  builder.AddDataEdge(add1, 0, netoutput1, 0);
  builder.AddDataEdge(add2, 0, netoutput1, 1);
  return builder.GetGraph();
}

/**
 *            netoutput1
 *          /     |      \.
 * shapeNo1  shapeNo2   add1
 *         \/         /  |
 *         huberLoss1    |
 *      /      |    \    |
 *     /       |      \  |
 *   const1  const2  const3
 */
ComputeGraphPtr BuildGraph5(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto const1 = builder.AddNode("const1", "Const", 0, 1);
  auto const2 = builder.AddNode("const2", "Const", 0, 1);
  auto const3 = builder.AddNode("const3", "Const", 0, 1);
  auto huberLoss1 = builder.AddNode("huberLoss1", "HuberLossYes", 3, 2);
  auto shape1 = builder.AddNode("shape1", "ShapeNo", 1, 1);
  auto shape2 = builder.AddNode("shape2", "ShapeNo", 1, 1);
  auto add1 = builder.AddNode("add1", "Add", 2, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NetOutput", 3, 0);

  builder.AddDataEdge(const1, 0, huberLoss1, 0);
  builder.AddDataEdge(const2, 0, huberLoss1, 1);
  builder.AddDataEdge(const3, 0, huberLoss1, 2);
  builder.AddDataEdge(huberLoss1, 0, shape1, 0);
  builder.AddDataEdge(huberLoss1, 0, shape2, 0);
  builder.AddDataEdge(huberLoss1, 1, add1, 0);
  builder.AddDataEdge(shape1, 0, netoutput1, 0);
  builder.AddDataEdge(shape2, 0, netoutput1, 1);
  builder.AddDataEdge(add1, 0, netoutput1, 2);
  builder.AddDataEdge(const3, 0, add1, 1);
  return builder.GetGraph();
}

/**
 *    const0 
 *       |
 *   stridedSlice1
 *       |
 *   stridedSlice2
 *       |
 *    netoutput
 */
ComputeGraphPtr BuildGraphSlice(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto const0 = builder.AddNode("const0", "Const", 0, 1);
  auto stridedSlice1 = builder.AddNode("stridedSlice1", "StridedSlice", 1, 1);
  auto stridedSlice2 = builder.AddNode("stridedSlice2", "StridedSlice", 1, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NetOutput", 1, 0);

  builder.AddDataEdge(const0, 0, stridedSlice1, 0);
  builder.AddDataEdge(stridedSlice1, 0, stridedSlice2, 0);
  builder.AddDataEdge(stridedSlice2, 0, netoutput1, 0);
  return builder.GetGraph();
}

std::shared_ptr<AscGraph> CreatAddAscGraph(ge::AscGraph &graph, bool is_incremental = true) {
  auto ONE = Symbol(1);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  std::string extern_name;
  if (is_incremental) {
    extern_name = std::to_string(AutofuseUtils::GenUniqueNumber());
  }
  ge::ascir_op::Data x1(("x1_add" + extern_name).c_str(), graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1.y.repeats = {A, B, C, D, E};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x1Local(("x1Local_add" + extern_name).c_str());
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.repeats = {A, B, C, D, E};
  *x1Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Data x2(("x2_add" + extern_name).c_str(), graph);
  x2.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x2.attr.sched.loop_axis = c.id;
  *x2.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2.y.repeats = {A, B, C, D, E};
  *x2.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x2Local(("x2Local_add" + extern_name).c_str());
  x2Local.x = x2.y;
  x2Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.repeats = {A, B, C, D, E};
  *x2Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Add add(("add_add" + extern_name).c_str());
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;
  add.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *add.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *add.y.repeats = {A, B, C, D, E};
  *add.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Store x_store(("x_store_add" + extern_name).c_str());
  x_store.x = add.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_store.y.repeats = {A, B, C, D, E};
  *x_store.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Output x_out(("x_out_add" + extern_name).c_str());
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out.y.repeats = {A, B, C, D, E};
  *x_out.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  auto x_out_node = graph.FindNode(("x_out_add" + extern_name).c_str());
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatBroadcastAddAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");
  const Expression F = graph.CreateSizeVar("F");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  auto f = graph.CreateAxis("F", F);

  ge::ascir_op::Data x1("x1_broadcast_add", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1.y.repeats = {A, B, C, D, E, ONE};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE, ZERO};

  ge::ascir_op::Load x1Local("x1Local_broadcast_add");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.repeats = {A, B, C, D, E, F};
  *x1Local.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Data x2("x2_broadcast_add", graph);
  x2.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x2.attr.sched.loop_axis = c.id;
  *x2.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x2.y.repeats = {A, B, C, D, E, F};
  *x2.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Load x2Local("x2Local_broadcast_add");
  x2Local.x = x2.y;
  x2Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x2Local.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x2Local.y.repeats = {A, B, C, D, E, F};
  *x2Local.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Add add("add_broadcast_add");
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;
  add.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *add.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *add.y.repeats = {A, B, C, D, E, F};
  *add.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Store x_store("x_store_broadcast_add");
  x_store.x = add.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_store.y.repeats = {A, B, C, D, E, F};
  *x_store.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Output x_out("x_out_broadcast_add");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_out.y.repeats = {A, B, C, D, E, F};
  *x_out.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};
  auto x_out_node = graph.FindNode("x_out_broadcast_add");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatBroadcastAbsAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");
  const Expression F = graph.CreateSizeVar("F");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  auto f = graph.CreateAxis("F", F);

  ge::ascir_op::Data x1("x1_broadcast_abs", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1.y.repeats = {A, B, C, D, E, ONE};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE, ZERO};

  ge::ascir_op::Load x1Local("x1Local_broadcast_abs");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.repeats = {A, B, C, D, E, F};
  *x1Local.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Abs abs("add_broadcast_abs");
  abs.x = x1Local.y;
  abs.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *abs.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *abs.y.repeats = {A, B, C, D, E, F};
  *abs.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Store x_store("x_store_broadcast_abs");
  x_store.x = abs.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_store.y.repeats = {A, B, C, D, E, F};
  *x_store.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Output x_out("x_out_broadcast_abs");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_out.y.repeats = {A, B, C, D, E, F};
  *x_out.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};
  auto x_out_node = graph.FindNode("x_out_broadcast_abs");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatBroadcastAbsAfterBroadcastAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");
  const Expression F = graph.CreateSizeVar("F");
  const Expression G = graph.CreateSizeVar("G");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  auto f = graph.CreateAxis("F", F);
  auto g = graph.CreateAxis("G", G);

  ge::ascir_op::Data x1("x1_broadcast2_abs", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *x1.y.repeats = {A, B, C, D, E, ONE, ONE};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE, ZERO, ZERO};

  ge::ascir_op::Load x1Local("x1Local_broadcast2_abs");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *x1Local.y.repeats = {A, B, C, D, E, F, G};
  *x1Local.y.strides = {B * C * D * E * F * G, C * D * E * F * G, D * E * F * G, E * F * G, F * G, G, ONE};

  ge::ascir_op::Abs abs("add_broadcast2_abs");
  abs.x = x1Local.y;
  abs.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *abs.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *abs.y.repeats = {A, B, C, D, E, F, G};
  *abs.y.strides = {B * C * D * E * F * G, C * D * E * F * G, D * E * F * G, E * F * G, F * G, G, ONE};

  ge::ascir_op::Store x_store("x_store_broadcast2_abs");
  x_store.x = abs.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *x_store.y.repeats = {A, B, C, D, E, F, G};
  *x_store.y.strides = {B * C * D * E * F * G, C * D * E * F * G, D * E * F * G, E * F * G, F * G, G, ONE};

  ge::ascir_op::Output x_out("x_out_broadcast2_abs");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id, g.id};
  *x_out.y.repeats = {A, B, C, D, E, F, G};
  *x_out.y.strides = {B * C * D * E * F * G, C * D * E * F * G, D * E * F * G, E * F * G, F * G, G, ONE};

  auto x_out_node = graph.FindNode("x_out_broadcast2_abs");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatCalcRstdAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);

  ge::ascir_op::Data x1("x1_calc_rstd", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1.y.repeats = {A, B, C, D, E};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x1Local("x1Local_calc_rstd");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.repeats = {A, B, C, D, E};
  *x1Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Data x2("x2_calc_rstd", graph);
  x2.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x2.attr.sched.loop_axis = c.id;
  *x2.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2.y.repeats = {A, B, C, D, E};
  *x2.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x2Local("x2Local_calc_rstd");
  x2Local.x = x2.y;
  x2Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.repeats = {A, B, C, D, E};
  *x2Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Data x3("x3_calc_rstd", graph);
  x3.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x3.attr.sched.loop_axis = c.id;
  *x3.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x3.y.repeats = {A, B, C, D, E};
  *x3.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x3Local("x3Local_calc_rstd");
  x3Local.x = x3.y;
  x3Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x3Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x3Local.y.repeats = {A, B, C, D, E};
  *x3Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::FlashSoftmax calcRstd("calcRstd_calc_rstd");
  calcRstd.x1 = x1Local.y;
  calcRstd.x2 = x2Local.y;
  calcRstd.x3 = x3Local.y;
  calcRstd.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *calcRstd.y1.axis = {a.id, b.id, c.id, d.id, e.id};
  *calcRstd.y1.repeats = {A, B, C, D, E};
  *calcRstd.y1.strides = {B * C * D * E, C * D * E, D * E, E, ONE};
  *calcRstd.y2.axis = {a.id, b.id, c.id, d.id, e.id};
  *calcRstd.y2.repeats = {A, B, C, D, E};
  *calcRstd.y2.strides = {B * C * D * E, C * D * E, D * E, E, ONE};
  *calcRstd.y3.axis = {a.id, b.id, c.id, d.id, e.id};
  *calcRstd.y3.repeats = {A, B, C, D, E};
  *calcRstd.y3.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Store x_store("x_store_calc_rstd");
  x_store.x = calcRstd.y1;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_store.y.repeats = {A, B, C, D, E};
  *x_store.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};
  ge::ascir_op::Store x_store1("x_store1_calc_rstd");
  x_store1.x = calcRstd.y2;
  x_store1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_store1.attr.sched.loop_axis = c.id;
  *x_store1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_store1.y.repeats = {A, B, C, D, E};
  *x_store1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Output x_out("x_out_calc_rstd");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out.y.repeats = {A, B, C, D, E};
  *x_out.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};
  ge::ascir_op::Output x_out1("x_out1_calc_rstd");
  x_out1.x = x_store1.y;
  x_out1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out1.attr.sched.loop_axis = c.id;
  *x_out1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out1.y.repeats = {A, B, C, D, E};
  *x_out1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  auto x_out_node = graph.FindNode("x_out_calc_rstd");
  auto x_out_node1 = graph.FindNode("x_out1_calc_rstd");
  AscGraphUtils::GetComputeGraph(graph)->AddOutputNodeByIndex(x_out_node, 0);
  AscGraphUtils::GetComputeGraph(graph)->AddOutputNodeByIndex(x_out_node1, 1);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatSubAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);

  ge::ascir_op::Data x1("x1_sub", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1.y.repeats = {A, B, C, D, E};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x1Local("x1Local_sub");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.repeats = {A, B, C, D, E};
  *x1Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Data x2("x2_sub", graph);
  x2.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x2.attr.sched.loop_axis = c.id;
  *x2.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2.y.repeats = {A, B, C, D, E};
  *x2.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x2Local("x2Local_sub");
  x2Local.x = x2.y;
  x2Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.repeats = {A, B, C, D, E};
  *x2Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Sub sub("sub_sub");
  sub.x1 = x1Local.y;
  sub.x2 = x2Local.y;
  sub.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *sub.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *sub.y.repeats = {A, B, C, D, E};
  *sub.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Store x_store("x_store_sub");
  x_store.x = sub.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_store.y.repeats = {A, B, C, D, E};
  *x_store.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Output x_out("x_out_sub");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out.y.repeats = {A, B, C, D, E};
  *x_out.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  auto x_out_node = graph.FindNode("x_out_sub");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

// dim 2做了reduce
std::shared_ptr<AscGraph> CreatReduceAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);

  ge::ascir_op::Data x1("x1_reduce", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1.y.repeats = {A, B, C, D, E};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x1Local("x1Local_reduce");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.repeats = {A, B, C, D, E};
  *x1Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Max reduce("reduce_reduce");
  reduce.x = x1Local.y;
  reduce.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *reduce.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *reduce.y.repeats = {A, ONE, C, D, E};
  *reduce.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  ge::ascir_op::Store x_store("x_store_reduce");
  x_store.x = reduce.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_store.y.repeats = {A, ONE, C, D, E};
  *x_store.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  ge::ascir_op::Output x_out("x_out_reduce");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out.y.repeats = {A, ONE, C, D, E};
  *x_out.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  auto x_out_node = graph.FindNode("x_out_reduce");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatAbsAfterReduceAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar(1);
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);

  ge::ascir_op::Data x1("x1_abs_after_reduce", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1.y.repeats = {A, ONE, C, D, E};
  *x1.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  ge::ascir_op::Load x1Local("x1Local_abs_after_reduce");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.repeats = {A, ONE, C, D, E};
  *x1Local.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  ge::ascir_op::Abs abs("abs_abs_after_reduce");
  abs.x = x1Local.y;
  abs.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *abs.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *abs.y.repeats = {A, ONE, C, D, E};
  *abs.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  ge::ascir_op::Store x_store("x_store_abs_after_reduce");
  x_store.x = abs.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_store.y.repeats = {A, ONE, C, D, E};
  *x_store.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  ge::ascir_op::Output x_out("x_out_abs_after_reduce");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out.y.repeats = {A, ONE, C, D, E};
  *x_out.y.strides = {B * C * D * E, ZERO, D * E, E, ONE};

  auto x_out_node = graph.FindNode("x_out_abs_after_reduce");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatAbsBroadcastAfterReduceAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar(1);
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");
  const Expression F = graph.CreateSizeVar("F");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  auto f = graph.CreateAxis("F", F);

  ge::ascir_op::Data x1("x1_abs_after_reduce", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1.y.repeats = {A, ONE, C, D, E, ONE};
  *x1.y.strides = {B * C * D * E, ZERO, D * E, E, ONE, ZERO};

  ge::ascir_op::Load x1Local("x1Local_abs_after_reduce");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.repeats = {A, ONE, C, D, E, F};
  *x1Local.y.strides = {B * C * D * E * F, ZERO, D * E * F, E * F, F, ONE};

  ge::ascir_op::Abs abs("abs_abs_after_reduce");
  abs.x = x1Local.y;
  abs.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *abs.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *abs.y.repeats = {A, ONE, C, D, E, F};
  *abs.y.strides = {B * C * D * E * F, ZERO, D * E * F, E * F, F, ONE};

  ge::ascir_op::Store x_store("x_store_abs_after_reduce");
  x_store.x = abs.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_store.y.repeats = {A, ONE, C, D, E, F};
  *x_store.y.strides = {B * C * D * E * F, ZERO, D * E * F, E * F, F, ONE};

  ge::ascir_op::Output x_out("x_out_abs_after_reduce");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_out.y.repeats = {A, ONE, C, D, E, F};
  *x_out.y.strides = {B * C * D * E * F, ZERO, D * E * F, E * F, F, ONE};
  auto x_out_node = graph.FindNode("x_out_abs_after_reduce");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatAbsBroadcastAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  auto ZERO = Symbol(0);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");
  const Expression F = graph.CreateSizeVar("F");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  auto f = graph.CreateAxis("F", F);

  ge::ascir_op::Data x1("x1_abs_after_reduce", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1.y.repeats = {A, B, C, D, E, ONE};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE, ZERO};

  ge::ascir_op::Load x1Local("x1Local_abs_after_reduce");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x1Local.y.repeats = {A, B, C, D, E, F};
  *x1Local.y.strides = {B * C * D * E * F, C * D * E, D * E * F, E * F, F, ONE};

  ge::ascir_op::Abs abs("abs_abs_after_reduce");
  abs.x = x1Local.y;
  abs.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *abs.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *abs.y.repeats = {A, B, C, D, E, F};
  *abs.y.strides = {B * C * D * E * F, C * D * E, D * E * F, E * F, F, ONE};

  ge::ascir_op::Store x_store("x_store_abs_after_reduce");
  x_store.x = abs.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_store.y.repeats = {A, B, C, D, E, F};
  *x_store.y.strides = {B * C * D * E * F, C * D * E, D * E * F, E * F, F, ONE};

  ge::ascir_op::Output x_out("x_out_abs_after_reduce");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_out.y.repeats = {A, B, C, D, E, F};
  *x_out.y.strides = {B * C * D * E * F, C * D * E, D * E * F, E * F, F, ONE};

  auto x_out_node = graph.FindNode("x_out_abs_after_reduce");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatStridedSliceAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");
  const Expression F = graph.CreateSizeVar("F");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);
  auto f = graph.CreateAxis("F", F);

  ge::ascir_op::Data x("data_stridedSlice", graph);
  x.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x.attr.sched.loop_axis = c.id;
  *x.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x.y.repeats = {A + ONE, B, C, D, E, F};
  *x.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Load xLocal("xLocal_stridedSlice");
  xLocal.x = x.y;
  xLocal.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *xLocal.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *xLocal.y.repeats = {A, B, C, D, E, F};
  *xLocal.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Store x_store("x_store_stridedSlice");
  x_store.x = xLocal.y;
  x_store.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_store.attr.sched.loop_axis = c.id;
  *x_store.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_store.y.repeats = {A, B, C, D, E, F};
  *x_store.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  ge::ascir_op::Output x_out("x_out_stridedSlice");
  x_out.x = x_store.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id, f.id};
  *x_out.y.repeats = {A, B, C, D, E, F};
  *x_out.y.strides = {B * C * D * E * F, C * D * E * F, D * E * F, E * F, F, ONE};

  auto x_out_node = graph.FindNode("x_out_stridedSlice");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}
}  // namespace

class MockFusedAscBackendFusionDecider : public AscBackendFusionDecider {
 public:
  NodePtr Fuse(const NodePtr &node1, const NodePtr &node2) {
    ComputeGraphPtr graph1;
    ComputeGraphPtr graph2;
    NodeFuseInfo node_fuse_info;
    GE_ASSERT_SUCCESS(node_fuse_info.UpdateNodeFuseInfo(node1, node2));
    GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, graph1));
    GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node2, graph2));
    ComputeGraphPtr merged_graph;
    const auto &orgin_graph = node1->GetOwnerComputeGraph();
    GELOGI("AscBackendGraphFuse: before fuse origin graph: %s, fuse node: %s(%s) and %s(%s).",
           orgin_graph->GetName().c_str(), node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
           node2->GetType().c_str());
    ge::GraphUtils::DumpGEGraphToOnnx(*orgin_graph, orgin_graph->GetName() + "_" + node1->GetName() + "_and_" +
                                                        node2->GetName() + "_origin_fuse_before");
    orgin_graph->Dump();
    GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph1, node1));
    GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph2, node2));
    // 真正的轴映射，刷新两个子图的轴为一套轴
    AscGraphAxisMapping graph_axis_map;
    GE_ASSERT_SUCCESS(UnifySubgraphAxis(node1, node2, node_fuse_info, graph_axis_map));

    const auto new_node = FuseNode(node1, node2, merged_graph, node_fuse_info);
    GE_ASSERT_NOTNULL(new_node);
    // 如果不能循环合并，创建一个FusedAscBackend node子图
    if (merged_graph == nullptr) {
      merged_graph = MergeGraphToFusedAscBackendNode(graph1, graph2, node1, node2, new_node, node_fuse_info);
      GE_ASSERT_NOTNULL(merged_graph, "Failed to merge graph for node %s and node %s", node1->GetNamePtr(),
                        node2->GetNamePtr());
      GELOGI("node %s(%s) and node %s(%s) fuse to fused ascbackend node (%s) subgraph.", node1->GetNamePtr(),
             node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(), new_node->GetNamePtr());
      auto attr = BackendUtils::GetNodeAutoFuseAttr(new_node);
      GE_ASSERT_NOTNULL(attr);
      attr->SetFuseComputeGraph(merged_graph);
    } else {
      GELOGI("AscBackendGraphFuse: merged asc graph: %s, parent node: %s(%s).", merged_graph->GetName().c_str(),
             new_node->GetNamePtr(), new_node->GetType().c_str());
      ge::GraphUtils::DumpGEGraphToOnnx(*merged_graph, new_node->GetName() + "_Asc_subgraph_merged");
      merged_graph->Dump();
    }
    GELOGI("AscBackendGraphFuse: after fuse origin graph: %s, fuse node: %s(%s) and %s(%s) to %s(%s).",
           orgin_graph->GetName().c_str(), node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
           node2->GetType().c_str(), new_node->GetNamePtr(), new_node->GetType().c_str());
    ge::GraphUtils::DumpGEGraphToOnnx(*orgin_graph, orgin_graph->GetName() + "_" + node1->GetName() + "_" +
                                                        node2->GetName() + "_to_" + new_node->GetName() +
                                                        "_origin_fuse_after");
    orgin_graph->Dump();
    GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(merged_graph, new_node));
    GE_ASSERT_SUCCESS(UpdateSubgraphAxisAttr(new_node, node1, node2));
    GE_ASSERT_SUCCESS(UpdateAxisGroupInfo(node1, node2, new_node, graph_axis_map));
    GELOGD("dump merged node:%s(%s) asc subgraph info:", new_node->GetNamePtr(), new_node->GetType().c_str());
    BackendUtils::DumpAscGraph(new_node);
    return new_node;
  }

 protected:
  Status UpdateAxisGroupInfo(const NodePtr &node1, const NodePtr &node2, const NodePtr &new_node,
                             const AscGraphAxisMapping &graph_axis_map) {
    return SUCCESS;
  }
};

// elementwise和elementwise可以融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_CanFuse1_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  // elementwise和elementwise可以融合
  ge::AscGraph add_graph("add");
  ge::AscGraph sub_graph("sub");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph));
  attr2->SetAscGraph(CreatSubAscGraph(sub_graph));
  ASSERT_EQ(decider.CanFuseVertical(addn1, shape1), true);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

// elementwise和reduce可以融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_CanFuse2_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph add_graph("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph));
  ge::AscGraph reduce_graph("reduce");
  attr2->SetAscGraph(CreatReduceAscGraph(reduce_graph), loop::FuseType::kReduction);
  ASSERT_EQ(decider.CanFuseVertical(addn1, shape1), true);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

// reduce+element可以融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_CanFuse3_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph reduce_graph1("reduce");
  ge::AscGraph abs_graph2("abs");
  attr1->SetAscGraph(CreatReduceAscGraph(reduce_graph1), loop::FuseType::kReduction);
  attr2->SetAscGraph(CreatAbsAfterReduceAscGraph(abs_graph2));
  ASSERT_EQ(decider.CanFuseVertical(addn1, shape1), true);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

/**
 *
 *          netoutput1
 *        /   \      \.
 *     add1  assign1   \.
 *    /   \  /     \     \.
 * var1  var2    const1  var3
 *******************
 *          netoutput1
 *        /   \      \.
 *       AscBc_1      \.
 *     /   \    \      \.
 * var1  var2  const1   var3
 */
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseNoLoopMerge1_Ok) {
  MockFusedAscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph2("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto assign1 = compute_graph->FindNode("assign1");
  ASSERT_NE(assign1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = assign1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph add_graph2("add1");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph2));
  auto fused_node = decider.Fuse(add1, assign1);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(fused_attr->GetFuseComputeGraph(), nullptr);
  EXPECT_EQ(fused_attr->GetFuseComputeGraph()->GetAllNodesSize(), 6);
  FusionStrategySolver fusion_strategy_solver;
  auto default_value = AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds;
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds = 0U;
  EXPECT_EQ(fusion_strategy_solver.Fuse(compute_graph), SUCCESS);
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds = default_value;

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

/**
 *         netoutput1
 *          /       \.
 *    shapeNo1     add1
 *         \      /   |
 *      huberLoss1    |
 *    /      |    \   |
 *  /       |      \  |
 * const1  const2  const3
 *
 *******************
 *         netoutput1
 *          /    |
 *    shapeNo1   |
 *         \     |
 *        AscBc_1
 *       /    |  \
 *     /      |   \
 * const1  const2  const3
 *
 */
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseNoLoopMerge2_Ok) {
  MockFusedAscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph3("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto huber_loss1 = compute_graph->FindNode("huberLoss1");
  ASSERT_NE(huber_loss1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = huber_loss1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph rstd_graph2("rstd");
  attr2->SetAscGraph(CreatCalcRstdAscGraph(rstd_graph2));
  auto fused_node = decider.Fuse(huber_loss1, add1);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(fused_attr->GetFuseComputeGraph(), nullptr);
  EXPECT_EQ(fused_attr->GetFuseComputeGraph()->GetAllNodesSize(), 6);
  FusionStrategySolver fusion_strategy_solver;
  auto default_value = AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds;
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds = 0U;
  EXPECT_EQ(fusion_strategy_solver.Fuse(compute_graph), SUCCESS);
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds = default_value;

  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol(Symbol("load_offset"))), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol(Symbol("load_offset"))), SUCCESS);
    }
  }
  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

/**
 *
 *          netoutput1
 *        /   \      \.
 *     add1  assign1   \.
 *    /   \  /     \     \.
 * var1  var2    const1  var3
 *******************
 *          netoutput1
 *        /   \      \.
 *       AscBc_1      \.
 *     /   \    \      \.
 * var1  var2  const1   var3
 */
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge1_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph2("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto assign1 = compute_graph->FindNode("assign1");
  ASSERT_NE(assign1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = assign1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph1("add1");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph add_graph2("add2");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph2));
  auto fused_node = decider.Fuse(add1, assign1);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph())), nullptr);

  EXPECT_EQ(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph()))->GetAllNodesSize(), 13);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 6);
  fused_node = nullptr;
  for (auto &node : compute_graph->GetAllNodes()) {
    auto op_desc = node->GetOpDescBarePtr();
    ASSERT_NE(op_desc, nullptr);
    auto attr = op_desc->GetAttrsGroup<AutoFuseAttrs>();
    if (attr != nullptr) {
      fused_node = node;
      break;
    }
  }
  ASSERT_NE(fused_node, nullptr);

  ASSERT_EQ(fused_node->GetInDataNodes().size(), 3);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 2);
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol(Symbol("load_offset"))), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol(Symbol("load_offset"))), SUCCESS);
    }
  }
  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);

  int64_t index = -1;
  int64_t res_index = -1;
  auto output_nodes = GetInterAttrs(fused_attr).fused_subgraph_outputs;
  EXPECT_EQ(output_nodes.size(), 2);
  for (const auto &output_node : output_nodes) {
    const auto attr = output_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    ASSERT_NE(attr, nullptr);
    attr->ir_attr->GetAttrValue("index", res_index);
    ASSERT_EQ(res_index, ++index);
  }
}

/**
 *         netoutput1
 *          /       \.
 *    shapeNo1     add1
 *         \      /   |
 *      huberLoss1    |
 *    /      |    \   |
 *  /       |      \  |
 * const1  const2  const3
 *
 *******************
 *         netoutput1
 *          /    |
 *    shapeNo1   |
 *         \     |
 *        AscBc_1
 *       /    |  \
 *     /      |   \
 * const1  const2  const3
 *
 */
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge2_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph3("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto huber_loss1 = compute_graph->FindNode("huberLoss1");
  ASSERT_NE(huber_loss1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = huber_loss1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph calcRstd_graph2("calcRstd");
  attr2->SetAscGraph(CreatCalcRstdAscGraph(calcRstd_graph2));
  auto fused_node = decider.Fuse(huber_loss1, add1);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph())), nullptr);

  EXPECT_EQ(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph()))->GetAllNodesSize(), 13);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 6);
  fused_node = nullptr;
  for (auto &node : compute_graph->GetAllNodes()) {
    auto op_desc = node->GetOpDescBarePtr();
    ASSERT_NE(op_desc, nullptr);
    auto attr = op_desc->GetAttrsGroup<AutoFuseAttrs>();
    if (attr != nullptr) {
      fused_node = node;
      break;
    }
  }
  ASSERT_NE(fused_node, nullptr);

  ASSERT_EQ(fused_node->GetInDataNodes().size(), 3);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 2);
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol(Symbol("load_offset"))), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol(Symbol("load_offset"))), SUCCESS);
    }
  }
  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

/**
 *    const0  const1
 *       \    /
 *        add0
 * const2   |    const3
 *   \    /   \   /
 *    add1    add2
 *     |       |
 *     netoutput
 *
 *******************
 *    const0  const1
 *       \    /
 *        AscBc1
 * const2   |    const3
 *      \   |   /
 *        AscBc2
 *          |
 *      netoutput
 *
 */
// elementwise + broadcast水平融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge3_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph4("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  auto add0 = compute_graph->FindNode("add0");
  ASSERT_NE(add0, nullptr);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto add2 = compute_graph->FindNode("add2");
  ASSERT_NE(add2, nullptr);

  auto op_desc0 = add0->GetOpDescBarePtr();
  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = add2->GetOpDescBarePtr();
  ASSERT_NE(op_desc0, nullptr);
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr0 = GetOrCreateAutoFuseAttrs(op_desc0);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr0, nullptr);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph0("add0");
  attr0->SetAscGraph(CreatAddAscGraph(add_graph0));
  ge::AscGraph add_graph1("add1");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph add_graph2("add2");
  attr2->SetAscGraph(CreatBroadcastAddAscGraph(add_graph2));

  auto fused_node = decider.Fuse(add1, add2);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph())), nullptr);

  EXPECT_EQ(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph()))->GetAllNodesSize(), 13);
  auto output = AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph()))->FindNode("add_broadcast_add");
  ASSERT_NE(output, nullptr);

  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  fused_node = nullptr;
  for (auto &node : compute_graph->GetAllNodes()) {
    if (node->GetName() == "add0") {
      continue;
    }
    auto op_desc = node->GetOpDescBarePtr();
    ASSERT_NE(op_desc, nullptr);
    auto attr = op_desc->GetAttrsGroup<AutoFuseAttrs>();
    if (attr != nullptr) {
      fused_node = node;
      break;
    }
  }
  ASSERT_NE(fused_node, nullptr);

  ASSERT_EQ(fused_node->GetInDataNodes().size(), 3);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 2);
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}
/**
 *    const0  const1
 *       \    /
 *        add0
 * const2   |    const3
 *   \    /   \   /
 *    add1    add2
 *     |       |
 *     netoutput
 *
 *******************
 *    const0  const1
 *       \    /
 *        AscBc1
 * const2   |    const3
 *      \   |   /
 *        AscBc2
 *          |
 *      netoutput
 *
 */
// broadcast + elementwise 水平融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge3_2_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph4("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  auto add0 = compute_graph->FindNode("add0");
  ASSERT_NE(add0, nullptr);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto add2 = compute_graph->FindNode("add2");
  ASSERT_NE(add2, nullptr);

  auto op_desc0 = add0->GetOpDescBarePtr();
  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = add2->GetOpDescBarePtr();
  ASSERT_NE(op_desc0, nullptr);
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr0 = GetOrCreateAutoFuseAttrs(op_desc0);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr0, nullptr);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph0("add0");
  attr0->SetAscGraph(CreatAddAscGraph(add_graph0));
  ge::AscGraph add_graph1("add1");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph add_graph2("add2");
  attr2->SetAscGraph(CreatBroadcastAddAscGraph(add_graph2));

  auto fused_node = decider.Fuse(add2, add1);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph())), nullptr);

  EXPECT_EQ(AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph()))->GetAllNodesSize(), 13);
  auto output = AscGraphUtils::GetComputeGraph(*(fused_attr->GetAscGraph()))->FindNode("add_broadcast_add");
  ASSERT_NE(output, nullptr);

  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  fused_node = nullptr;
  for (auto &node : compute_graph->GetAllNodes()) {
    if (node->GetName() == "add0") {
      continue;
    }
    auto op_desc = node->GetOpDescBarePtr();
    ASSERT_NE(op_desc, nullptr);
    auto attr = op_desc->GetAttrsGroup<AutoFuseAttrs>();
    if (attr != nullptr) {
      fused_node = node;
      break;
    }
  }
  ASSERT_NE(fused_node, nullptr);

  ASSERT_EQ(fused_node->GetInDataNodes().size(), 3);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 2);
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

// element + broadcast可以垂直融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge4_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph abs_graph2("abs");
  attr2->SetAscGraph(CreatBroadcastAbsAscGraph(abs_graph2));
  auto fused_node = decider.Fuse(addn1, shape1);
  ASSERT_NE(fused_node, nullptr);
  ASSERT_EQ(fused_node->GetInDataNodes().size(), 2);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 1);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

// reduce+element可以垂直融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge5_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph reduce_graph1("reduce");
  ge::AscGraph abs_graph2("abs");
  attr1->SetAscGraph(CreatReduceAscGraph(reduce_graph1), loop::FuseType::kReduction);
  attr2->SetAscGraph(CreatAbsAfterReduceAscGraph(abs_graph2));
  auto fused_node = decider.Fuse(addn1, shape1);
  ASSERT_NE(fused_node, nullptr);
  ASSERT_EQ(fused_node->GetInDataNodes().size(), 2);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 1);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

// reduce+broadcast可以垂直融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge6_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph reduce_graph1("reduce");
  ge::AscGraph abs_graph2("abs");
  attr1->SetAscGraph(CreatReduceAscGraph(reduce_graph1), loop::FuseType::kReduction);
  attr2->SetAscGraph(CreatAbsBroadcastAfterReduceAscGraph(abs_graph2));
  auto fused_node = decider.Fuse(addn1, shape1);
  ASSERT_NE(fused_node, nullptr);
  ASSERT_EQ(fused_node->GetInDataNodes().size(), 2);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 1);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

// broadcast + broadcast可以垂直融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseLoopMerge7_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatBroadcastAddAscGraph(add_graph1));
  ge::AscGraph abs_graph2("abs");
  attr2->SetAscGraph(CreatBroadcastAbsAfterBroadcastAscGraph(abs_graph2));
  auto fused_node = decider.Fuse(addn1, shape1);
  ASSERT_NE(fused_node, nullptr);
  ASSERT_EQ(fused_node->GetInDataNodes().size(), 2);
  ASSERT_EQ(fused_node->GetOutDataNodes().size(), 1);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

/**
 *         netoutput1
 *          /       \.
 *    shapeNo1     add1
 *         \      /   |
 *      huberLoss1    |
 *    /      |    \   |
 *  /       |      \  |
 * const1  const2  const3
 *
 *******************
 *         netoutput1
 *          /    |
 *    shapeNo1   |
 *         \     |
 *        AscBc_1
 *       /    |  \
 *     /      |   \
 * const1  const2  const3
 *
 */
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseNoLoopMergeAndFuseAgain3_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph3("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto huber_loss1 = compute_graph->FindNode("huberLoss1");
  ASSERT_NE(huber_loss1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = huber_loss1->GetOpDescBarePtr();
  auto op_desc3 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  ASSERT_NE(op_desc3, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  auto attr3 = GetOrCreateAutoFuseAttrs(op_desc3);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ASSERT_NE(attr3, nullptr);

  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph calcRstd_graph2("calcRstd");
  attr2->SetAscGraph(CreatCalcRstdAscGraph(calcRstd_graph2));
  ge::AscGraph abs_graph2("abs");
  attr3->SetAscGraph(CreatReduceAscGraph(abs_graph2));

  ASSERT_EQ(decider.CanFuseVertical(huber_loss1, add1), true);
  auto fused_node = decider.Fuse(huber_loss1, add1);
  fused_node = decider.Fuse(fused_node, shape1);
  ASSERT_NE(fused_node, nullptr);
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

/**
 *         netoutput1
 *          /       \.
 *    shapeNo1     add1
 *         \      /   |
 *      huberLoss1    |
 *    /      |    \   |
 *  /       |      \  |
 * const1  const2  const3
 *
 *******************
 *         netoutput1
 *          /    |
 *    shapeNo1   |
 *         \     |
 *        AscBc_1
 *       /    |  \
 *     /      |   \
 * const1  const2  const3
 *
 */
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FuseNoLoopMergeAndFuseAgain4_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph3("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto huber_loss1 = compute_graph->FindNode("huberLoss1");
  ASSERT_NE(huber_loss1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = huber_loss1->GetOpDescBarePtr();
  auto op_desc3 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  ASSERT_NE(op_desc3, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  auto attr3 = GetOrCreateAutoFuseAttrs(op_desc3);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ASSERT_NE(attr3, nullptr);

  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph calcRstd_graph2("calcRstd");
  attr2->SetAscGraph(CreatCalcRstdAscGraph(calcRstd_graph2));
  ge::AscGraph abs_graph2("abs");
  attr3->SetAscGraph(CreatAbsBroadcastAscGraph(abs_graph2));

  ASSERT_EQ(decider.CanFuseVertical(huber_loss1, add1), true);
  auto fused_node = decider.Fuse(huber_loss1, add1);
  fused_node = decider.Fuse(fused_node, shape1);
  ASSERT_NE(fused_node, nullptr);
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_ApplyViewOp_Ok) {
  ge::AscGraph add_graph1("add");
  auto asc_graph = *CreatAddAscGraph(add_graph1, false);
  auto data_node = asc_graph.FindNode("x1_add");
  ASSERT_NE(data_node, nullptr);
  auto load_node = asc_graph.FindNode("x1Local_add");
  ASSERT_NE(load_node, nullptr);

  ViewOpAttrInfo attr_info;
  attr_info.broadcast_info = {1};
  attr_info.transpose_info = {{0, 2}};
  ASSERT_EQ(BackendUtils::ApplyViewOp(data_node, load_node, attr_info), SUCCESS);
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_TryRemoveNodesCtrEdges_Ok) {
  auto builder = GraphBuilder("test", "test");
  auto const1 = builder.AddNode("const1", "CONSTANT", 0, 1);
  auto const2 = builder.AddNode("const2", "CONSTANT", 0, 1);
  auto addn1 = builder.AddNode("addn1", "AddNYes", 2, 1);
  auto shape1 = builder.AddNode("shape1", "ShapeNo", 1, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NETOUTPUT", 1, 0);

  builder.AddControlEdge(addn1, shape1);
  ASSERT_NE(builder.GetGraph(), nullptr);
  ASSERT_EQ(BackendUtils::TryRemoveNodesCtrEdges(addn1, shape1), SUCCESS);
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_GetAscGraphAxisGroup_Ok) {
  ComputeGraphPtr compute_graph = BuildGraph3("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  ASSERT_NE(attr1, nullptr);
  optimize::autoschedule::AxisGroup axes_group;
  GetInterAttrs(attr1).axis_group.y_group = {0};
  GetInterAttrs(attr1).axis_group.x_group = {1};
  AxisPairSet axis_map = {{0, 1}};
  ASSERT_NE(BackendUtils::GetAscGraphAxisGroup(add1, axes_group, axis_map), SUCCESS);

  GetInterAttrs(attr1).axis_group.x_group = {1};
  ASSERT_NE(BackendUtils::GetAscGraphAxisGroup(add1, axes_group, axis_map), SUCCESS);

  GetInterAttrs(attr1).axis_group.x_group = {0};
  GetInterAttrs(attr1).axis_group.y_group = {1};
  ASSERT_NE(BackendUtils::GetAscGraphAxisGroup(add1, axes_group, axis_map), SUCCESS);

  GetInterAttrs(attr1).axis_group.y_group = {0};
  GetInterAttrs(attr1).axis_group.r_group = {1};
  ASSERT_NE(BackendUtils::GetAscGraphAxisGroup(add1, axes_group, axis_map), SUCCESS);

  GetInterAttrs(attr1).axis_group.r_group = {0};
  GetInterAttrs(attr1).axis_group.n_group = {1};
  ASSERT_NE(BackendUtils::GetAscGraphAxisGroup(add1, axes_group, axis_map), SUCCESS);

  compute_graph = BuildGraph3();
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  op_desc1 = add1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(BackendUtils::GetAscGraphAxisGroup(add1, axes_group, axis_map), SUCCESS);
  int64_t axis_id = 0;
  ASSERT_EQ(BackendUtils::ConvertAxis({}, axis_id, true), SUCCESS);
  std::vector<int64_t> base_line_axis = {2};
  ASSERT_NE(BackendUtils::ConvertAxis({{1, 0}}, base_line_axis, true), SUCCESS);

  optimize::autoschedule::AxisGroup group1;
  group1.y_group = {1, 2, 3};
  optimize::autoschedule::AxisGroup group2;
  group2.y_group = {1, 2, 3, 4};
  optimize::autoschedule::AxisGroup merged_axes_group;
  EXPECT_TRUE(BackendUtils::IsCanMergeAxisGroup(group1, group2, merged_axes_group));
  group1.y_group = {1, 2, 3, 4};
  group2.y_group = {1, 2, 3};
  EXPECT_TRUE(BackendUtils::IsCanMergeAxisGroup(group1, group2, merged_axes_group));
  group1.y_group = {2, 1, 3, 4};
  group2.y_group = {1, 2, 3, 5};
  EXPECT_FALSE(BackendUtils::IsCanMergeAxisGroup(group1, group2, merged_axes_group));

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_GetAscGraphAxisGroupOrder_Ok) {
  optimize::autoschedule::AxisGroup group1;
  optimize::autoschedule::AxisGroup group2;
  group1.axes_order = {1, 2, 3};
  group2.axes_order = {1, 2, 3, 4};
  BackendUtils::MergeAxesOrder(group1, group2);
  EXPECT_TRUE(group1.axes_order.size() == 4);
  EXPECT_TRUE(group1.axes_order.at(3) == 4);

  group1.axes_order = {1, 2, 3, 4};
  group2.axes_order = {1, 2, 3};
  BackendUtils::MergeAxesOrder(group1, group2);
  EXPECT_TRUE(group2.axes_order.size() == 4);
  EXPECT_TRUE(group2.axes_order.at(3) == 4);

  group1.axes_order = {1, 2, 3, 4};
  group2.axes_order = {2, 3, 4, 5};
  BackendUtils::MergeAxesOrder(group1, group2);
  EXPECT_TRUE(group1.axes_order.size() == 4);
  EXPECT_TRUE(group1.axes_order.at(3) == 4);
  EXPECT_TRUE(group2.axes_order.at(3) == 5);
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_CheckAxisSubsetRelation_Ok) {
  std::vector<int64_t> axis1 = {2, 4};
  std::vector<int64_t> axis2 = {1, 2, 3, 4, 5};
  bool result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);  // axis1 是 axis2 的循序子集

  axis1 = {1, 2, 3, 4, 5};
  axis2 = {2, 4};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);  // axis2 是 axis1 的循序子集

  axis1 = {1, 2, 3};
  axis2 = {1, 2, 3};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);  // axis1 和 axis2 完全相等

  axis1 = {1, 3, 5};
  axis2 = {2, 4, 6};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_FALSE(result);  // axis1 和 axis2 没有子集关系

  axis1 = {1, 3, 5};
  axis2 = {1, 2, 3, 4, 5};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);  // axis1 是 axis2 的循序子集

  axis1 = {1, 3, 5};
  axis2 = {2, 3, 4, 5, 6};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_FALSE(result);  // axis1 和 axis2 部分重叠，但不是子集

  axis1 = {1, 2, 3};
  axis2 = {1, 2, 3, 4};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);  // axis1 是 axis2 的循序子集

  axis1 = {};
  axis2 = {1, 2, 3};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);  // 空集是任何集合的子集

  axis1 = {1, 2, 3};
  axis2 = {};
  result = BackendUtils::CheckAxisSubsetRelation(axis1, axis2);
  EXPECT_TRUE(result);
}

// 水平融合场景下两节点融合后输入个数超过阈值不融合
TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_FusedNodeInputNumsExceedThresholdCanFuse_fail) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph2("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 7);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto assign1 = compute_graph->FindNode("assign1");
  ASSERT_NE(assign1, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = assign1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph1("add1");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph add_graph2("add2");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph2));

  // 配置融合后节点的输入个数阈值是2，add1和assign1融合后输入个数是3
  const auto default_value = AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_input_nums_after_fuse;
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_input_nums_after_fuse = 2;
  EXPECT_EQ(decider.CanFuseHorizontal(add1, assign1), false);
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_input_nums_after_fuse = default_value;
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_UpdateDataAndOutputIndex_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);

  auto op_desc1 = addn1->GetOpDescBarePtr();
  auto op_desc2 = shape1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph reduce_graph1("reduce");
  ge::AscGraph abs_graph2("abs");
  attr1->SetAscGraph(CreatReduceAscGraph(reduce_graph1), loop::FuseType::kReduction);
  attr2->SetAscGraph(CreatAbsAfterReduceAscGraph(abs_graph2));
  ASSERT_EQ(decider.CanFuseVertical(addn1, shape1), true);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);

  // 校验index节点加上
  int64_t index = -1;
  int64_t res_index = -1;
  for (const auto &input_node : attr1->GetAscGraph()->GetInputNodes()) {
    const auto attr = input_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    ASSERT_NE(attr, nullptr);
    attr->ir_attr->GetAttrValue("index", res_index);
    ASSERT_EQ(res_index, ++index);
  }
  index = -1;
  res_index = -1;
  auto output_nodes = GetInterAttrs(attr1).fused_subgraph_outputs;
  for (const auto &output_node : output_nodes) {
    const auto attr = output_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    ASSERT_NE(attr, nullptr);
    attr->ir_attr->GetAttrValue("index", res_index);
    ASSERT_EQ(res_index, ++index);
  }
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_UpdateDataAndOutputIndexMulRefs_Ok) {
  AscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph4("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  auto add0 = compute_graph->FindNode("add0");
  ASSERT_NE(add0, nullptr);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto add2 = compute_graph->FindNode("add2");
  ASSERT_NE(add2, nullptr);
  auto op_desc0 = add0->GetOpDescBarePtr();
  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = add2->GetOpDescBarePtr();
  ASSERT_NE(op_desc0, nullptr);
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr0 = GetOrCreateAutoFuseAttrs(op_desc0);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr0, nullptr);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph add_graph0("add0");
  attr0->SetAscGraph(CreatAddAscGraph(add_graph0));
  ge::AscGraph add_graph1("add1");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph add_graph2("add2");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph2));

  ASSERT_EQ(decider.CanFuseVertical(add0, add1), true);
  ASSERT_EQ(decider.CanFuseVertical(add0, add2), true);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);

  // 校验index节点加上
  int64_t index = -1;
  int64_t res_index = -1;
  for (const auto &input_node : attr0->GetAscGraph()->GetInputNodes()) {
    const auto attr = input_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    ASSERT_NE(attr, nullptr);
    attr->ir_attr->GetAttrValue("index", res_index);
    ASSERT_EQ(res_index, ++index);
  }
  // 去重后指向1个Output节点
  index = 0;
  res_index = -1;
  auto output_nodes = GetInterAttrs(attr0).fused_subgraph_outputs;
  ASSERT_EQ(output_nodes.size(), 2);
  for (const auto &output_node : output_nodes) {
    const auto attr = output_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    ASSERT_NE(attr, nullptr);
    attr->ir_attr->GetAttrValue("index", res_index);
    ASSERT_EQ(res_index, index);
  }
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_UpdateNetoutputMulRefsFusedComputeGraph_Ok) {
  MockFusedAscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraph5("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  auto add1 = compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  auto huber_loss1 = compute_graph->FindNode("huberLoss1");
  ASSERT_NE(huber_loss1, nullptr);
  auto shape1 = compute_graph->FindNode("shape1");
  ASSERT_NE(shape1, nullptr);
  auto shape2 = compute_graph->FindNode("shape2");
  ASSERT_NE(shape2, nullptr);

  auto op_desc1 = add1->GetOpDescBarePtr();
  auto op_desc2 = huber_loss1->GetOpDescBarePtr();
  auto op_desc3 = shape1->GetOpDescBarePtr();
  auto op_desc4 = shape2->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  ASSERT_NE(op_desc3, nullptr);
  ASSERT_NE(op_desc4, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  auto attr3 = GetOrCreateAutoFuseAttrs(op_desc3);
  auto attr4 = GetOrCreateAutoFuseAttrs(op_desc4);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ASSERT_NE(attr3, nullptr);
  ASSERT_NE(attr4, nullptr);

  ge::AscGraph add_graph1("add");
  attr1->SetAscGraph(CreatAddAscGraph(add_graph1));
  ge::AscGraph calcRstd_graph2("calcRstd");
  attr2->SetAscGraph(CreatCalcRstdAscGraph(calcRstd_graph2));
  ge::AscGraph abs_graph1("abs");
  attr3->SetAscGraph(CreatAbsBroadcastAscGraph(abs_graph1));
  ge::AscGraph abs_graph2("abs");
  attr4->SetAscGraph(CreatAbsBroadcastAscGraph(abs_graph2));

  ASSERT_EQ(decider.CanFuseVertical(huber_loss1, add1), true);
  auto fused_node = decider.Fuse(huber_loss1, add1);
  ASSERT_NE(fused_node, nullptr);
  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);

  AscBackendPostProcessor post_processor;
  EXPECT_EQ(post_processor.Do(compute_graph), SUCCESS);

  auto &fused_compute_graph = fused_attr->GetFuseComputeGraph();
  ASSERT_NE(fused_compute_graph, nullptr);
  auto output_size = fused_node->GetAllOutDataAnchorsSize();
  const auto netoutput = fused_compute_graph->GetOrUpdateNetOutputNode();
  ASSERT_NE(netoutput, nullptr);
  auto netoutput_in_anchor_size = netoutput->GetAllInDataAnchorsSize();
  EXPECT_EQ(output_size, netoutput_in_anchor_size);
}

TEST_F(AscBackendFusionDeciderTest, AscBackendFusionDecider_StridedSliceAndStridedSlice_Ok) {
  MockFusedAscBackendFusionDecider decider;
  ComputeGraphPtr compute_graph = BuildGraphSlice("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 4);
  auto stridedSlice1 = compute_graph->FindNode("stridedSlice1");
  ASSERT_NE(stridedSlice1, nullptr);
  auto stridedSlice2 = compute_graph->FindNode("stridedSlice2");
  ASSERT_NE(stridedSlice2, nullptr);

  auto op_desc1 = stridedSlice1->GetOpDescBarePtr();
  auto op_desc2 = stridedSlice2->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);

  ge::AscGraph stridedSlice_graph1("stridedSlice");
  attr1->SetAscGraph(CreatStridedSliceAscGraph(stridedSlice_graph1));
  ge::AscGraph stridedSlice_graph2("stridedSlice");
  attr2->SetAscGraph(CreatStridedSliceAscGraph(stridedSlice_graph2));

  ASSERT_EQ(decider.CanFuseVertical(stridedSlice1, stridedSlice2), true);
  auto fused_node = decider.Fuse(stridedSlice1, stridedSlice2);
  ASSERT_NE(fused_node, nullptr);

  auto fused_desc = fused_node->GetOpDescBarePtr();
  ASSERT_NE(fused_desc, nullptr);
  auto fused_attr = fused_desc->GetAttrsGroup<AutoFuseAttrs>();
  ASSERT_NE(fused_attr, nullptr);
  ASSERT_NE(fused_attr->GetFuseComputeGraph(), nullptr);

  for (auto node : AscGraphUtils::GetComputeGraph(*(attr1->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  for (auto node : AscGraphUtils::GetComputeGraph(*(attr2->GetAscGraph()))->GetDirectNode()) {
    if (node->GetType() == kLoadType) {
      ASSERT_NE(node->GetOpDesc(), nullptr);
      const auto &attr = node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
      ASSERT_NE(attr, nullptr);
      auto load_attr = dynamic_cast<ascir_op::Load::AscLoadIrAttrDef *>(attr->ir_attr.get());
      ASSERT_NE(load_attr, nullptr);
      ASSERT_EQ(load_attr->SetOffset(Symbol("load_offset")), SUCCESS);
    }
  }
  FusionStrategySolver fusion_strategy_solver;
  auto default_value = AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds;
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds = 0U;
  EXPECT_EQ(fusion_strategy_solver.Fuse(compute_graph), SUCCESS);
  AutoFuseConfig::MutableConfig().GetMutableFusionStrategySolver().max_fuse_rounds = default_value;
}
}  // namespace ge
