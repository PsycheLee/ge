/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "share_graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_op_types.h"
#include "ascendc_ir.h"
#include "ascendc_ir_def.h"
#include "ascendc_ir/utils/asc_graph_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"

using namespace ge;

namespace {
class GraphBuilder {
 public:
  explicit GraphBuilder(const std::string &name) {
    graph_ = std::make_shared<ComputeGraph>(name);
  }

  GraphBuilder(const std::string &name, const std::string &node_type) {
    graph_ = std::make_shared<ComputeGraph>(name);
    node_type_ = node_type;
  }

  NodePtr AddNode(const std::string &name, const std::string &type, const int in_cnt, const int out_cnt,
                  const std::vector<int64_t> shape = {1, 1, 1, 1}) {
    auto tensor_desc = std::make_shared<GeTensorDesc>();
    tensor_desc->SetShape(GeShape(std::move(shape)));
    tensor_desc->SetFormat(FORMAT_NCHW);
    tensor_desc->SetDataType(DT_FLOAT);

    auto op_desc = std::make_shared<OpDesc>(name, (node_type_ == "") ? type : "AscGraph");
    for (std::int32_t i = 0; i < in_cnt; ++i) {
      op_desc->AddInputDesc(tensor_desc->Clone());
    }
    for (std::int32_t i = 0; i < out_cnt; ++i) {
      op_desc->AddOutputDesc(tensor_desc->Clone());
    }
    op_desc->AddInferFunc([](Operator &op) { return GRAPH_SUCCESS; });
    return graph_->AddNode(op_desc);
  }

  void AddDataEdge(const NodePtr &src_node, const std::int32_t src_idx, const NodePtr &dst_node,
                   const std::int32_t dst_idx) {
    GraphUtils::AddEdge(src_node->GetOutDataAnchor(src_idx), dst_node->GetInDataAnchor(dst_idx));
  }

  ComputeGraphPtr GetGraph() {
    graph_->TopologicalSorting();
    return graph_;
  }

 private:
  ComputeGraphPtr graph_;
  std::string node_type_;
};

static void ConstructVVAscGraphAxisInfo(ge::AscGraph &graph, size_t dims_size) {
  std::vector<int64_t> axis;
  std::vector<ge::Expression> repeats;
  std::vector<ge::Expression> strides;
  auto ONE = Symbol(1);

  // 构造符号、轴信息
  for (size_t i = 0; i < dims_size; i++) {
    std::string sym_str = "s" + std::to_string(i);
    std::string axis_str = "z" + std::to_string(i);
    const auto sym_s = Symbol(sym_str.c_str());
    auto aixs_z = graph.CreateAxis(axis_str.c_str(), sym_s);
    axis.push_back(aixs_z.id);
    repeats.push_back(sym_s);
    strides.push_back(ONE);
  }
  // 计算每个轴的stride
  for (int i = dims_size - 2; i >= 0; i--) {
    strides[i] = ge::sym::Mul(repeats[i + 1], strides[i + 1]);
  }
  // 将原始轴信息设置到图中所有节点上
  for (auto node : graph.GetAllNodes()) {
    if (ge::ops::IsOps<ge::ascir_op::Scalar>(node)) {
      continue;
    }
    node->attr.sched.axis = axis;
    for (auto output_attr : node->outputs()) {
      output_attr->attr.axis = axis;
      output_attr->attr.repeats = repeats;
      output_attr->attr.strides = strides;
    }
  }
}
}

namespace ascir {
/**
 *      output
 *         |
 *       store
 *         |
 *        abs
 *         |
 *        add
 *       /   \
 *   load0   load1
 *     |       |
 *   data0   data1
 */
static void CreateAddAbsAscGraph(ge::AscGraph &graph, size_t dims_size) {
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);
  ge::ascir_op::Data x2("data1", graph);
  x2.ir_attr.SetIndex(1);

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;

  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;

  ge::ascir_op::Add add("add");
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;

  ge::ascir_op::Abs abs("abs");
  abs.x = add.y;

  ge::ascir_op::Store x_out("store");
  x_out.x = abs.y;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

/**
 *         data0
 *           |
 *         load0
 *         |    \
 *       store  abs
 *         |     |
 *        ouput0 output1
 */
static void CreateLoadToStoreAndAbsAscGraph(ge::AscGraph &graph, size_t dims_size) {
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;

  ge::ascir_op::Abs abs("abs");
  abs.x = x1Local.y;

  ge::ascir_op::Store abs_store("store");
  abs_store.x = abs.y;

  ge::ascir_op::Store load_2_store("store2");
  load_2_store.x = x1Local.y;

  ge::ascir_op::Output y1("output");
  y1.x = abs_store.y;
  y1.ir_attr.SetIndex(0);

  ge::ascir_op::Output y2("output2");
  y2.x = load_2_store.y;
  y2.ir_attr.SetIndex(1);

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

/**
 *      NetOutput
 *         |
 *       AscBc
 *      /     \
 *   data0  data1
 */
ge::ComputeGraphPtr ShareGraph::AddAbsFusedGraph(size_t dims_size) {
  auto builder = GraphBuilder("add_abs_test");
  auto data0 = builder.AddNode("data0", "Data", 0, 1);
  ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);
  auto data1 = builder.AddNode("data1", "Data", 0, 1);
  ge::AttrUtils::SetInt(data1->GetOpDescBarePtr(), "_parent_node_index", 1);

  auto ascbc = builder.AddNode("ascbc", "AscGraph", 2, 1);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 1, 0);

  builder.AddDataEdge(data0, 0, ascbc, 0);
  builder.AddDataEdge(data1, 0, ascbc, 1);
  builder.AddDataEdge(ascbc, 0, netoutput, 0);
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  auto ascbc_node = compute_graph->FindNode("ascbc");
  ge::AscGraph sub_graph("add_abs");
  CreateAddAbsAscGraph(sub_graph, dims_size);

  std::string sub_graph_str;
  ge::AscGraphUtils::SerializeToReadable(sub_graph, sub_graph_str);
  ge::AttrUtils::SetStr(ascbc_node->GetOpDescBarePtr(), "ascgraph", sub_graph_str);
  return compute_graph;
}

/**
 *      data
 *         |
 *      AscBc
 *         /     
 *      netoutput
 */
ge::ComputeGraphPtr ShareGraph::LoadToStoreAndAbsFusedGraph(size_t dims_size) {
  auto builder = GraphBuilder("load_to_store_and_abs_test");
  auto data0 = builder.AddNode("data0", "Data", 0, 1);
  ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);

  auto ascbc = builder.AddNode("ascbc", "AscGraph", 1, 2);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 2, 0);

  builder.AddDataEdge(data0, 0, ascbc, 0);
  builder.AddDataEdge(ascbc, 0, netoutput, 0);
  builder.AddDataEdge(ascbc, 1, netoutput, 1);
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  auto ascbc_node = compute_graph->FindNode("ascbc");
  ge::AscGraph sub_graph("add_abs");
  CreateLoadToStoreAndAbsAscGraph(sub_graph, dims_size);

  std::string sub_graph_str;
  ge::AscGraphUtils::SerializeToReadable(sub_graph, sub_graph_str);
  ge::AttrUtils::SetStr(ascbc_node->GetOpDescBarePtr(), "ascgraph", sub_graph_str);
  return compute_graph;
}

/**
 *      output
 *         |
 *       store
 *         |
 *        abs
 *         |
 *        add
 *       /   \
 *   load0   Scalar
 *     |     
 *   data0   
 */
static void CreateScalarInfAddAscGraph(ge::AscGraph &graph, size_t dims_size) {
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);

  ge::ascir_op::Scalar scalar0("scalar0", graph);
  scalar0.ir_attr.SetValue("inf");

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;

  ge::ascir_op::Add add("add");
  add.x1 = x1Local.y;
  add.x2 = scalar0.y;

  ge::ascir_op::Store x_out("store");
  x_out.x = add.y;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

ge::ComputeGraphPtr ShareGraph::ScalarInfAddFusedGraph(size_t dims_size) {
  auto builder = GraphBuilder("scalar_inf_add_test");
  auto data0 = builder.AddNode("data0", "Data", 0, 1);
  ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);

  auto ascbc = builder.AddNode("ascbc", "AscGraph", 1, 1);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 1, 0);

  builder.AddDataEdge(data0, 0, ascbc, 0);
  builder.AddDataEdge(ascbc, 0, netoutput, 0);
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  auto ascbc_node = compute_graph->FindNode("ascbc");
  ge::AscGraph sub_graph("scalar_inf_add");
  CreateScalarInfAddAscGraph(sub_graph, dims_size);

  std::string sub_graph_str;
  ge::AscGraphUtils::SerializeToReadable(sub_graph, sub_graph_str);
  ge::AttrUtils::SetStr(ascbc_node->GetOpDescBarePtr(), "ascgraph", sub_graph_str);
  return compute_graph;
}

/**
 *      output
 *         |
 *       store
 *         |
 *        gelu
 *         |
 *        add
 *       /   \
 *   load0   load1
 *     |       |
 *   data0   data1
 */
static void CreateAddGeluAscGraph(ge::AscGraph &graph, size_t dims_size) {
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);
  ge::ascir_op::Data x2("data1", graph);
  x2.ir_attr.SetIndex(1);

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;

  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;

  ge::ascir_op::Add add("add");
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;

  ge::ascir_op::Gelu gelu("gelu");
  gelu.x = add.y;

  ge::ascir_op::Store x_out("store");
  x_out.x = gelu.y;
  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

/**
 *      NetOutput
 *         |
 *       AscBc
 *      /     \
 *   data0  data1
 */
ge::ComputeGraphPtr ShareGraph::AddGeluFusedGraph(size_t dims_size) {
  auto builder = GraphBuilder("add_gelu_test");
  auto data0 = builder.AddNode("data0", "Data", 0, 1);
  ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);
  auto data1 = builder.AddNode("data1", "Data", 0, 1);
  ge::AttrUtils::SetInt(data1->GetOpDescBarePtr(), "_parent_node_index", 1);

  auto ascbc = builder.AddNode("ascbc", "AscGraph", 2, 1);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 1, 0);

  builder.AddDataEdge(data0, 0, ascbc, 0);
  builder.AddDataEdge(data1, 0, ascbc, 1);
  builder.AddDataEdge(ascbc, 0, netoutput, 0);
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  auto ascbc_node = compute_graph->FindNode("ascbc");
  ge::AscGraph sub_graph("add_gelu");
  CreateAddGeluAscGraph(sub_graph, dims_size);

  std::string sub_graph_str;
  ge::AscGraphUtils::SerializeToReadable(sub_graph, sub_graph_str);
  ge::AttrUtils::SetStr(ascbc_node->GetOpDescBarePtr(), "ascgraph", sub_graph_str);
  return compute_graph;
}

/**
 *               output
 *                 |
 *               store
 *                 |
 *              compare   
 *              /       \
 *         load0      scalar0/data1->load1
 *           |          
 *         data0      
 */
static void CreateCompareEqAscGraph(ge::AscGraph &graph, size_t dims_size, bool is_second_input_tensor, ge::DataType dtype) {
  ge::ascir_op::Data x1("compare_data0", graph);
  x1.ir_attr.SetIndex(0);
  x1.y.dtype = dtype;

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;
  x1Local.y.dtype = dtype;

  ge::ascir_op::Eq eq("eq");
  eq.x1 = x1Local.y;
  if (is_second_input_tensor) {
    ge::ascir_op::Data x2("compare_data1", graph);
    x2.ir_attr.SetIndex(1);
    x2.y.dtype = dtype;
    ge::ascir_op::Load x2Local("load2");
    x2Local.x = x2.y;
    x2Local.y.dtype = dtype;
    eq.x2 = x2Local.y;
  } else {
    ge::ascir_op::Scalar scalar0("scalar0", graph);
    scalar0.ir_attr.SetValue("1");
    eq.x2 = scalar0.y;
  }
  
  eq.y.dtype =  ge::DT_UINT8;

  ge::ascir_op::Store x_out("store");
  x_out.x = eq.y;
  x_out.y.dtype = ge::DT_UINT8;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = ge::DT_UINT8;

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

static void CreateCompareGtAscGraph(ge::AscGraph &graph, size_t dims_size, bool is_second_input_tensor, ge::DataType dtype) {
  ge::ascir_op::Data x1("compare_data0", graph);
  x1.ir_attr.SetIndex(0);
  x1.y.dtype = dtype;

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;
  x1Local.y.dtype = dtype;

  ge::ascir_op::Gt gt("gt");
  gt.x1 = x1Local.y;
  if (is_second_input_tensor) {
    ge::ascir_op::Data x2("compare_data1", graph);
    x2.ir_attr.SetIndex(1);
    x2.y.dtype = dtype;
    ge::ascir_op::Load x2Local("load2");
    x2Local.x = x2.y;
    x2Local.y.dtype = dtype;
    gt.x2 = x2Local.y;
  } else {
    ge::ascir_op::Scalar scalar0("scalar0", graph);
    scalar0.ir_attr.SetValue("1");
    gt.x2 = scalar0.y;
  }
  
  gt.y.dtype =  ge::DT_UINT8;

  ge::ascir_op::Store x_out("store");
  x_out.x = gt.y;
  x_out.y.dtype = ge::DT_UINT8;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = ge::DT_UINT8;

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

/**
 *               output
 *                 |
 *               store
 *                 |
 *              concat 
 *               /   \
 *           load0  load1
 *             |      |
 *           data0   data1
 */
static void CreateConcatAscGraph(ge::AscGraph &graph, size_t dims_size) {
  ge::ascir_op::Data x1("concat_data0", graph);
  x1.ir_attr.SetIndex(0);
  x1.y.dtype = ge::DT_UINT8;

  ge::ascir_op::Data x2("concat_data1", graph);
  x2.ir_attr.SetIndex(1);
  x2.y.dtype = ge::DT_UINT8;

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;
  x1Local.y.dtype =  ge::DT_UINT8;

  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;
  x2Local.y.dtype =  ge::DT_UINT8;

  ge::ascir_op::Concat concat("concat");
  concat.x = {x1Local.y, x2Local.y};
  concat.y.dtype = ge::DT_UINT8;

  ge::ascir_op::Store x_out("store");
  x_out.x = concat.y;
  x_out.y.dtype = ge::DT_UINT8;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = ge::DT_UINT8;

  ConstructVVAscGraphAxisInfo(graph, dims_size);
  auto concat_node = graph.FindNode("concat");
  auto size = concat_node->attr.sched.axis.size();
  auto repeats = concat_node->outputs()[0]->attr.repeats;
  repeats[size - 1] = repeats[size - 1] + repeats[size - 1];
  auto strides = concat_node->outputs()[0]->attr.strides;
  for (int i = dims_size - 2; i >= 0; i--) {
    strides[i] = ge::sym::Mul(repeats[i + 1], strides[i + 1]);
  }
  concat_node->outputs()[0]->attr.strides = strides;
  concat_node->outputs()[0]->attr.repeats = repeats;
  auto store_node = graph.FindNode("store");
  store_node->outputs()[0]->attr.strides = strides;
  store_node->outputs()[0]->attr.repeats = repeats;
}

/**
 *       NetOutput
 *           |
 *         asbc1  
 *         /   \ 
 *     asbc0   data1
 *        |
 *      data0
 */
ge::ComputeGraphPtr ShareGraph::CompareFusedGraph(size_t dims_size, bool is_second_input_tensor, ge::DataType dtype,
                                                  std::string mode) {
  auto builder = GraphBuilder("compare_test");
  auto data0 = builder.AddNode("data0", "Data", 0, 1);
  ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);
  auto data1 = builder.AddNode("data1", "Data", 0, 1);
  ge::AttrUtils::SetInt(data1->GetOpDescBarePtr(), "_parent_node_index", 1);
  NodePtr data2;
  if (is_second_input_tensor) {
    data2 = builder.AddNode("data2", "Data", 0, 1);
    ge::AttrUtils::SetInt(data2->GetOpDescBarePtr(), "_parent_node_index", 2);
  }
  
  int input_num = 1;
  if (is_second_input_tensor) {
    input_num = 2;
  }
  auto ascbc0 = builder.AddNode("ascbc0", "AscGraph", input_num, 1);
  auto ascbc1 = builder.AddNode("ascbc1", "AscGraph", 2, 1);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 1, 0);

  builder.AddDataEdge(data0, 0, ascbc0, 0);
  if (is_second_input_tensor) {
    builder.AddDataEdge(data2, 0, ascbc0, 1);
  }
  builder.AddDataEdge(ascbc0, 0, ascbc1, 0);
  builder.AddDataEdge(data1, 0, ascbc1, 1);
  builder.AddDataEdge(ascbc1, 0, netoutput, 0);
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  auto ascbc_node0 = compute_graph->FindNode("ascbc0");
  ge::AscGraph sub_graph0("compare");
  if (mode == "eq") {
    CreateCompareEqAscGraph(sub_graph0, dims_size, is_second_input_tensor, dtype);
  } else if (mode == "gt") {
    CreateCompareGtAscGraph(sub_graph0, dims_size, is_second_input_tensor, dtype);
  }

  std::string sub_graph_str0;
  ge::AscGraphUtils::SerializeToReadable(sub_graph0, sub_graph_str0);
  ge::AttrUtils::SetStr(ascbc_node0->GetOpDescBarePtr(), "ascgraph", sub_graph_str0);

  auto ascbc_node1 = compute_graph->FindNode("ascbc1");
  ge::AscGraph sub_graph1("concat");
  CreateConcatAscGraph(sub_graph1, dims_size);

  std::string sub_graph_str1;
  ge::AscGraphUtils::SerializeToReadable(sub_graph1, sub_graph_str1);
  ge::AttrUtils::SetStr(ascbc_node1->GetOpDescBarePtr(), "ascgraph", sub_graph_str1);
  return compute_graph;
}

/**
 *      output
 *         |
 *       store
 *         |
 *        neg
 *         |
 *        add
 *       /   \
 *   load0   load1
 *     |       |
 *   data0   data1
 */
static void CreateAddNegAscGraph(ge::AscGraph &graph, size_t dims_size) {
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);
  ge::ascir_op::Data x2("data1", graph);
  x2.ir_attr.SetIndex(1);

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;

  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;

  ge::ascir_op::Add add("add");
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;

  ge::ascir_op::Neg neg("neg");
  neg.x = add.y;

  ge::ascir_op::Store x_out("store");
  x_out.x = neg.y;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}

/**
 *      NetOutput
 *         |
 *       AscBc
 *      /     \
 *   data0  data1
 */
ge::ComputeGraphPtr ShareGraph::AddNegFusedGraph(size_t dims_size) {
  auto builder = GraphBuilder("add_neg_test");
  auto data0 = builder.AddNode("data0", "Data", 0, 1);
  ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);
  auto data1 = builder.AddNode("data1", "Data", 0, 1);
  ge::AttrUtils::SetInt(data1->GetOpDescBarePtr(), "_parent_node_index", 1);

  auto ascbc = builder.AddNode("ascbc", "AscGraph", 2, 1);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 1, 0);

  builder.AddDataEdge(data0, 0, ascbc, 0);
  builder.AddDataEdge(data1, 0, ascbc, 1);
  builder.AddDataEdge(ascbc, 0, netoutput, 0);
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  auto ascbc_node = compute_graph->FindNode("ascbc");
  ge::AscGraph sub_graph("add_neg");
  CreateAddAbsAscGraph(sub_graph, dims_size);

  std::string sub_graph_str;
  ge::AscGraphUtils::SerializeToReadable(sub_graph, sub_graph_str);
  ge::AttrUtils::SetStr(ascbc_node->GetOpDescBarePtr(), "ascgraph", sub_graph_str);
  return compute_graph;
}
}
