/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/checker.h"
#include "graph/debug/ge_util.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_op_types.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/ir_definitions_recover.h"
#include "utils/autofuse_attrs.h"
#include "utils/autofuse_utils.h"
#include "utils/auto_fuse_config.h"
#include "asc_overrides.h"
#include "loop_common.h"
#include "stridedslice.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "autofuser.h"
#include "lowerings.h"

namespace ge {
namespace {
constexpr int gather_mode_two = 2;
constexpr int gather_data_num_two = 2;
constexpr int gather_data_num_three = 3;

constexpr int transpose_two_perms = 2;
constexpr int transpose_three_perms = 3;
constexpr int transpose_four_perms = 4;
using Permutation = std::vector<int64_t>;
const std::set<Permutation> SUPPORTED_TWO_PERMS = {
    {1,0}
};
const std::set<Permutation> SUPPORTED_THREE_PERMS = {
    {0,2,1},
    {1,0,2},
    {1,2,0},
    {2,0,1},
    {2,1,0}
};
const std::set<Permutation> SUPPORTED_FOUR_PERMS = {
    {0,1,3,2},
    {0,2,1,3},
    {0,2,3,1},
    {0,3,1,2},
    {0,3,2,1},
    {1,0,2,3},
    {1,2,0,3},
    {1,2,3,0},
    {2,0,1,3},
    {2,1,0,3},
    {2,3,0,1},
    {2,3,1,0},
    {3,0,1,2},
    {3,1,2,0},
    {3,2,0,1}
};

graphStatus FallbackLowering(const NodePtr &node) {
  for (auto &anchor : node->GetAllInDataAnchors()) {
    if (anchor == nullptr || anchor->GetPeerOutAnchor() == nullptr) {
      continue;
    }
    loop::GetKernelBox(anchor->GetPeerOutAnchor()).Realize();
  }
  for (auto &anchor : node->GetAllOutDataAnchors()) {
    if (anchor == nullptr) {
      continue;
    }
    loop::StoreExtern(anchor);
  }
  return GRAPH_SUCCESS;
}

graphStatus RealizeInputsAndLowering(const NodePtr &node) {
  for (auto &anchor : node->GetAllInDataAnchors()) {
    if (anchor != nullptr && anchor->GetPeerOutAnchor() != nullptr) {
      loop::GetKernelBox(anchor->GetPeerOutAnchor()).Realize();
    }
  }
  return LoweringManager::Lowering(node);
}

bool IsNodeHasControlEdges(const NodePtr &node) {
  return !node->GetOutControlNodes().empty() || !node->GetInControlNodes().empty();
}

std::string WhyRealizeByNodeCategory(const ge::NodePtr &node) {
  if (IsNodeHasControlEdges(node)) {
    return "has control edges";
  }
  const static std::set<std::string> kHeavyOps = {"Exp"};
  if (kHeavyOps.count(node->GetType()) > 0U) {
    return "is heavy op";
  }
  return "";
}

std::string WhyRealizeByKernelBoxCategory(loop::KernelBox &kernel_box, const LoweringConfig &config) {
  if (kernel_box.NumOps() == config.max_loop_ops) {
    return "num loop ops reach limited " + std::to_string(config.max_loop_ops);
  }
  if (kernel_box.NumLoads() >= config.max_loop_loads) {
    return "num loads " + std::to_string(kernel_box.NumLoads()) + " reach limited " +
           std::to_string(config.max_loop_loads);
  }
  if (kernel_box.TargetBuffer()->GetPeerInDataNodesSize() > config.max_buffer_readers) {
    return "num readers " + std::to_string(kernel_box.TargetBuffer()->GetPeerInDataNodesSize()) + " exceed limited " +
           std::to_string(config.max_buffer_readers);
  }
  if (kernel_box.StreamLabel().empty()) {
    return "";
  }
  for (auto &anchor : kernel_box.TargetBuffer()->GetPeerInDataAnchors()) {
    std::string stream_label;
    if (AttrUtils::GetStr(anchor->GetOwnerNode()->GetOpDesc(), public_attr::USER_STREAM_LABEL, stream_label) &&
        !stream_label.empty() && stream_label != kernel_box.StreamLabel()) {
      return "stream label " + kernel_box.StreamLabel() + " != " + stream_label + " of user node " +
             anchor->GetOwnerNode()->GetName();
    }
  }
  return "";
}

static std::vector<std::string> view_type = {"ExpandDims", "Reshape", "Squeeze", "Unsqueeze"};
std::vector<const ge::Node *> GetComputeOps(const std::vector<const ge::Node *> &nodes) {
  std::vector<const ge::Node *> compute_ops;
  for (auto &node : nodes) {
    if (find(view_type.begin(), view_type.end(), node->GetType()) == view_type.end()) {
      compute_ops.emplace_back(node);
    }
  }
  return compute_ops;
}

bool IsInputAnchorEmptyTensor(const ge::InDataAnchorPtr& in_anchor) {
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(in_anchor, dims) == GRAPH_SUCCESS);
  const auto zero = ge::Symbol(0);
  return std::any_of(dims.begin(), dims.end(), [&](const Expression &dim) {
    return dim.Simplify() == zero;
  });
}

bool IsOutputAnchorEmptyTensor(const ge::OutDataAnchor* out_anchor) {
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(out_anchor, dims) == GRAPH_SUCCESS);
  const auto zero = ge::Symbol(0);
  return std::any_of(dims.begin(), dims.end(), [&](const Expression &dim) {
    return dim.Simplify() == zero;
  });
}

std::vector<loop::KernelBox> GetRealizedKernelBoxes(const ge::NodePtr &node, const AscBackendFuseConfig &config) {
  std::vector<loop::KernelBox> realized_kernel_boxes;
  if (node->GetAllOutDataAnchorsSize() == 0) {
    GELOGI("Node %s has no kernel box.", node->GetName().c_str());
    return {};
  }
  for (auto &anchor : node->GetAllOutDataAnchors()) {
    GE_ASSERT_NOTNULL(anchor);
    auto kernel_box = loop::GetKernelBox(anchor);
    if (kernel_box.IsExternKernel()) {
      GELOGI("Kernel box %s is external.", node->GetName().c_str(), kernel_box.Name().c_str());
      return {};
    }
    auto nodes = kernel_box.GetAscendIrNodes();
    vector<const ge::Node *> compute_ops = GetComputeOps(nodes);
    if (kernel_box.IsRealized() && !compute_ops.empty()) {
      realized_kernel_boxes.emplace_back(kernel_box);
    }
  }
  if (realized_kernel_boxes.empty()) {
    GELOGI("Node %s has no realized kernel box.", node->GetName().c_str());
    return {};
  }
  if (realized_kernel_boxes.size() != node->GetAllOutDataAnchorsSize()) {
    if (IsNodeHasControlEdges(node)) {
      GELOGI("Node %s has control edge but has non-realized kernel box.", node->GetName().c_str());
      return {};
    }
    return realized_kernel_boxes;
  }

  for (auto &kernel_box : realized_kernel_boxes) {
    if (kernel_box.GetAscendIrNodes().size() >= config.min_ascend_ir_nodes) {
      return realized_kernel_boxes;
    }
  }

  GELOGI("All kernel box of node %s is too small:", node->GetName().c_str());
  for (auto &kernel_box : realized_kernel_boxes) {
    GELOGI("  kernel box %s num ascend ir nodes %zu < %zu", kernel_box.Name().c_str(),
           kernel_box.GetAscendIrNodes().size(), config.min_ascend_ir_nodes);
  }
  return {};
}

graphStatus MoveControlEdges(const NodePtr &src, const NodePtr &dst) {
  for (auto &n : src->GetInControlNodes()) {
    // never change any control or data input edge of src node
    GELOGD("Add new control edge %s->%s", loop::BufferName(n->GetOutControlAnchor()).c_str(),
           loop::BufferName(dst->GetInControlAnchor()).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(n->GetOutControlAnchor(), dst->GetInControlAnchor()));
  }
  for (auto &n : src->GetOutControlNodes()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(src->GetOutControlAnchor()).c_str(),
           loop::BufferName(n->GetInControlAnchor()).c_str(), loop::BufferName(dst->GetOutControlAnchor()).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(dst->GetOutControlAnchor(), n->GetInControlAnchor()));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(src->GetOutControlAnchor(), n->GetInControlAnchor()));
  }
  return GRAPH_SUCCESS;
}

graphStatus GetUnusedInNodes(loop::KernelBox &kernel_box, const std::set<const ge::Node *> &used_in_nodes,
                             std::set<NodePtr> &unused_in_nodes) {
  GELOGD("Start get unused in nodes for kernel box %s", kernel_box.Name().c_str());
  const std::vector<const ge::Node *> fused_nodes = kernel_box.GetAscendIrNodes();
  std::stack<NodePtr> stack;
  stack.push(kernel_box.TargetBuffer()->GetOwnerNode());
  while (!stack.empty()) {
    GELOGD("Start find unused in nodes of node %s", stack.top()->GetName().c_str());
    const auto current = stack.top();
    stack.pop();
    for (auto &in_node : current->GetInDataNodes()) {
      if (std::find(fused_nodes.begin(), fused_nodes.end(), in_node.get()) != fused_nodes.end()) {
        stack.push(in_node);
        continue;
      }
      if (used_in_nodes.find(in_node.get()) != used_in_nodes.end()) {
        continue;
      }
      GELOGD("Found unused in node %s", in_node->GetName().c_str());
      unused_in_nodes.insert(in_node);
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus LiftingAscBackendOp(const NodePtr &node) {
  const auto asc_output = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(asc_output);
  const auto fuse_attr = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
  GE_WARN_ASSERT(fuse_attr != nullptr, "Node %s has no AutoFuseAttrs", node->GetName().c_str());

  const std::map<size_t, std::set<const ge::InDataAnchor *>> &concrete_edges = fuse_attr->GetConcreteEdges();
  for (auto &edges : concrete_edges) {
    auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(edges.first));
    GE_ASSERT_NOTNULL(in_anchor, "Node %s has no input anchor %zu", node->GetName().c_str(), edges.first);
    auto src = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(src, "Node %s input %zu has no peer out anchor", node->GetName().c_str(), edges.first);
    for (auto &dst : edges.second) {
      GE_ASSERT_NOTNULL(dst);
      if (!dst->IsLinkedWith(src)) {
        GELOGI("Lifting recover edge %s->%s", loop::BufferName(src).c_str(), loop::BufferName(dst).c_str());
        GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(src, const_cast<ge::InDataAnchor *>(dst)->shared_from_this()));
      }
    }
  }

  const auto origin_output = fuse_attr->GetOriginOutputBuffers()[0];
  for (auto &peer : asc_output->GetPeerAnchors()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(asc_output).c_str(), loop::BufferName(peer).c_str(),
           loop::BufferName(origin_output).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(asc_output, peer->shared_from_this()));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(origin_output->shared_from_this(), peer));
  }

  auto origin_control = origin_output->GetOwnerNode()->GetOutControlAnchor();
  auto asc_control = asc_output->GetOwnerNode()->GetOutControlAnchor();
  for (auto &peer : asc_control->GetPeerAnchors()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(asc_control).c_str(), loop::BufferName(peer).c_str(),
           loop::BufferName(origin_control).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(asc_control, peer));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(origin_control, peer));
  }
  return GRAPH_SUCCESS;
}

graphStatus LiftingAscBackendOps(const std::vector<NodePtr> &nodes) {
  for (auto &node : nodes) {
    GE_ASSERT_GRAPH_SUCCESS(LiftingAscBackendOp(node));
  }
  return GRAPH_SUCCESS;
}

std::string GetAscTensorDescStr(const OutDataAnchorPtr &anchor) {
  GE_WARN_ASSERT(anchor != nullptr);
  GE_WARN_ASSERT(anchor->GetOwnerNode() != nullptr);
  GE_WARN_ASSERT(anchor->GetOwnerNode()->GetOpDesc() != nullptr);
  const auto desc = anchor->GetOwnerNode()->GetOpDesc()->MutableOutputDesc(anchor->GetIdx());
  GE_WARN_ASSERT(desc != nullptr);
  const auto attr = desc->GetAttrsGroup<AscTensorAttr>();
  if (attr == nullptr || (attr->axis.empty() && attr->repeats.empty() && attr->strides.empty())) {
    return "";
  }
  std::stringstream ss;
  const static auto kExpressionStr = [](const Expression &e) { return std::string(e.Str().get()); };
  ge::DataType dtype = attr->dtype;
  ss << "dtype = " << ge::TypeUtils::DataTypeToSerialString(dtype);
  ss << ", axis = " << loop::StrJoin(attr->axis, [](const int64_t &e) { return std::to_string(e); });
  ss << ", repeats = " << loop::StrJoin(attr->repeats, kExpressionStr);
  ss << ", strides = " << loop::StrJoin(attr->strides, kExpressionStr);
  return ss.str();
}

void PrintReadableAscGraph(const AscGraph &asc_graph) {
  if (!IsLogEnable(GE_MODULE_NAME, DLOG_INFO)) {
    return;
  }
  std::map<OutDataAnchorPtr, std::string> anchor_name;
  const static auto kAxisStr = [](const vector<AxisPtr> &asc_axis) {
    return loop::StrJoin(asc_axis, [](const AxisPtr &axis) {
      const auto axis_size = axis->size.Str();
      return std::to_string(axis->id) + ":" + (axis_size == nullptr ? "nullptr" : axis_size.get());
    });
  };
  GELOGI("AscGraph(%s, axis=%s)", asc_graph.GetName().c_str(), kAxisStr(asc_graph.GetAllAxis()).c_str());
  for (const auto &node : asc_graph.GetAllNodes()) {
    std::vector<std::string> input_names;
    for (const auto &anchor : node->GetAllInDataAnchors()) {
      const auto peer = anchor->GetPeerOutAnchor();
      if (peer != nullptr) {
        input_names.emplace_back(anchor_name[peer]);
      }
    }
    std::vector<std::string> output_names;
    std::map<std::string, std::string> output_loop;
    for (auto &anchor : node->GetAllOutDataAnchors()) {
      output_names.emplace_back("tmp" + std::to_string(anchor_name.size()));
      anchor_name[anchor] = output_names.back();
      const auto loop = GetAscTensorDescStr(anchor);
      if (!loop.empty()) {
        output_loop[output_names.back()] = loop;
      }
    }
    std::string output_name;
    if (output_names.size() > 1U) {
      output_name = loop::StrJoin(output_names) + " = ";
    } else if (!output_names.empty()) {
      output_name = output_names[0] + " = ";
    }
    GELOGI("%sascir.%s(%s, %s)", output_name.c_str(), node->GetType().c_str(), node->GetName().c_str(),
           loop::StrJoin(input_names).c_str());
    for (auto &loop : output_loop) {
      GELOGI("%s.attr = {%s}", loop.first.c_str(), loop.second.c_str());
    }
  }
}

graphStatus AssembleConcreteEdges(loop::KernelBox &kernel_box, AutoFuseAttrs &fuse_attrs,
                                  const std::vector<const ge::OutDataAnchor *> &origin_inputs) {
  const auto &concrete_edges = kernel_box.GetConcreteEdges();
  std::map<const ge::OutDataAnchor *, size_t> input_index;
  for (size_t i = 0U; i < origin_inputs.size(); ++i) {
    input_index[origin_inputs[i]] = i;
  }
  for (const auto &edge : concrete_edges) {
    auto iter = input_index.find(edge.first);
    GE_WARN_ASSERT(iter != input_index.end(), "Edge %s->%s consumed by kernel box %s is not input",
                   loop::BufferName(edge.first).c_str(), loop::BufferName(edge.second).c_str(),
                   kernel_box.Name().c_str());
    fuse_attrs.AddConcreteEdges(iter->second, edge.second);
  }
  return GRAPH_SUCCESS;
}

string CreateAscbackendName(loop::KernelBox &kernel_box, CounterPtr counter) {
  auto nodes = kernel_box.GetAscendIrNodes();
  string ascbackend_name = "autofuse_" + FuseTypeToString(kernel_box.Type()) + "_";
  GE_ASSERT_NOTNULL(counter);
  ascbackend_name += std::to_string(counter->NextId());
  for (const auto node : nodes) {
    GE_ASSERT_NOTNULL(node);
    ascbackend_name += "_" + node->GetType();
  }
  if (ascbackend_name.size() > AutoFuseConfig::FusionStrategySolverConfig().max_op_name_len) {
    ascbackend_name = ascbackend_name.substr(0, AutoFuseConfig::FusionStrategySolverConfig().max_op_name_len);
  }
  return ascbackend_name;
}

graphStatus BuildOpForKernelBox(loop::KernelBox &kernel_box, CounterPtr counter, shared_ptr<loop::AscOverrides> asc_graph, Operator &asc_op) {
  std::string asc_op_name = CreateAscbackendName(kernel_box, counter);
  GE_WARN_ASSERT(!asc_op_name.empty(), "CreateAscbackendName failed, asc_op_name is empty.");
  GE_ASSERT_NOTNULL(asc_graph->GetOutput());
  if (IsOutputAnchorEmptyTensor(asc_graph->GetOutput())) {
    asc_op = OperatorFactory::CreateOperator(asc_op_name.c_str(), kAscBackendNoKernelOp.c_str());
  } else {
    asc_op = OperatorFactory::CreateOperator(asc_op_name.c_str(), kAscBackend.c_str());
  }
  asc_op.BreakConnect();
  asc_op.DynamicInputRegister("inputs", asc_graph->GetInputs().size());
  asc_op.DynamicOutputRegister("outputs", 1);
  GELOGI("Create fused asc backend op %s for kernel box %s", asc_op_name.c_str(), kernel_box.Name().c_str());
  return GRAPH_SUCCESS;
}

OpDescPtr BuildOpDescForKernelBox(loop::KernelBox &kernel_box, std::vector<const ge::OutDataAnchor *> &origin_inputs,
                                  CounterPtr counter) {
  auto *anchor = const_cast<ge::OutDataAnchor *>(kernel_box.TargetBuffer());
  GE_ASSERT_NOTNULL(anchor);
  std::string graph_name = loop::BufferName(anchor) + "_graph";
  GELOGI("Realize AscendC IR graph %s for kernel box %s, loop graph:\n%s", graph_name.c_str(),
         kernel_box.DebugString().c_str(), kernel_box.Readable().c_str());
  auto asc_graph = kernel_box.Realize<loop::AscOverrides>(graph_name, true /*do cse*/);
  GE_WARN_ASSERT(asc_graph != nullptr, "Realize AscendC IR graph for kernel box %s failed", kernel_box.Name().c_str());
  GE_WARN_ASSERT(!asc_graph->IsScalarGraph(), "Unsupported scalar AscendC IR graph for kernel box %s",
                 kernel_box.Name().c_str());
  PrintReadableAscGraph(*asc_graph->SharedGraph());
  origin_inputs = asc_graph->GetInputs();
  Operator asc_op;
  GE_WARN_ASSERT_GRAPH_SUCCESS(BuildOpForKernelBox(kernel_box, counter, asc_graph, asc_op));
  auto asc_desc = OpDescUtils::GetOpDescFromOperator(asc_op);
  GE_ASSERT_NOTNULL(asc_desc);
  GE_ASSERT_SUCCESS(AutofuseUtils::AddOperatorPrototypeAttrs(asc_desc));
  if (!kernel_box.StreamLabel().empty()) {
    GELOGI("Set stream label %s and priority %s for kernel box %s", kernel_box.StreamLabel().c_str(),
           kernel_box.StreamPriority().c_str(), kernel_box.Name().c_str());
    GE_WARN_ASSERT(AttrUtils::SetStr(asc_desc, public_attr::USER_STREAM_LABEL, kernel_box.StreamLabel()));
    GE_WARN_ASSERT(AttrUtils::SetStr(asc_desc, public_attr::USER_STREAM_PRIORITY, kernel_box.StreamPriority()));
  }
  auto fuse_attrs = asc_desc->GetOrCreateAttrsGroup<AutoFuseAttrs>();
  GE_ASSERT_NOTNULL(fuse_attrs);
  GE_ASSERT_NOTNULL(asc_graph->SharedGraph());
  fuse_attrs->SetAscGraph(asc_graph->SharedGraph(), kernel_box.Type());
  fuse_attrs->SetOriginOutputBuffers({anchor});
  fuse_attrs->SetOriginNodes(kernel_box.GetAscendIrNodes());
  fuse_attrs->SetOptimizedInputBuffers(kernel_box.GetOptimizedInputAscendBuffers());
  fuse_attrs->SetAndPrintOriginNames(graph_name, origin_inputs, anchor);
  auto buffer_desc = loop::GetBufferDesc(anchor);
  GE_ASSERT_NOTNULL(buffer_desc);
  GE_ASSERT_GRAPH_SUCCESS(asc_desc->UpdateOutputDesc(0, *buffer_desc));
  for (size_t i = 0U; i < origin_inputs.size(); ++i) {
    buffer_desc = loop::GetBufferDesc(origin_inputs[i]);
    GE_ASSERT_NOTNULL(buffer_desc);
    GE_ASSERT_GRAPH_SUCCESS(asc_desc->UpdateInputDesc(i, *buffer_desc));
  }
  GE_ASSERT_NOTNULL(asc_desc->MutableOutputDesc(0));
  const auto sym_attr = asc_desc->MutableOutputDesc(0)->GetOrCreateAttrsGroup<SymbolicDescAttr>();
  GE_ASSERT_NOTNULL(sym_attr);
  GE_ASSERT_GRAPH_SUCCESS(
      loop::GetBufferShape(anchor, sym_attr->symbolic_tensor.MutableOriginSymbolShape().MutableDims()));

  GE_WARN_ASSERT_GRAPH_SUCCESS(AssembleConcreteEdges(kernel_box, *fuse_attrs, origin_inputs));

  return asc_desc;
}

void RealizeUnusedBuffers(loop::KernelBox &kernel_box) {
  auto &optimized_buffers = kernel_box.GetOptimizedInputAscendBuffers();
  for (auto &buffer : optimized_buffers) {
    GELOGI("Realize unused buffer %s after lowering %s", loop::BufferName(buffer).c_str(),
           loop::BufferName(kernel_box.TargetBuffer()).c_str());
    loop::GetKernelBox(
        Anchor::DynamicAnchorCast<OutDataAnchor>(const_cast<OutDataAnchor *>(buffer)->shared_from_this()))
        .Realize();
  }
}

std::vector<loop::KernelBox> GetNodeKernelBoxes(const NodePtr &node) {
  std::vector<loop::KernelBox> kernel_boxes;
  for (auto &anchor : node->GetAllOutDataAnchors()) {
    kernel_boxes.push_back(loop::GetKernelBox(anchor));
  }
  return kernel_boxes;
}

std::set<std::string> ReadListStrEnv(const char *env_name, const char sep = ',') {
  std::set<std::string> result;
  const char *env_value = std::getenv(env_name);

  if (env_value == nullptr || env_value[0] == '\0') {
    return result;
  }

  std::string env_str(env_value);
  std::istringstream iss(env_str);
  std::string token;

  while (std::getline(iss, token, sep)) {
    if (!token.empty()) {
      result.insert(token);
    }
  }

  return result;
}

bool IsNodeShouldLowering(const NodePtr &node) {
  std::string super_kernel_scope;
  if (AttrUtils::GetStr(node->GetOpDesc(), "_super_kernel_scope", super_kernel_scope)) {
    GELOGI("Skip lowering node %s because it is in super kernel scope %s", node->GetName().c_str(),
           super_kernel_scope.c_str());
    return false;
  }
  bool disable_autofuse_scope;
  if ((AttrUtils::GetBool(node->GetOpDesc(), "_disable_autofuse_scope", disable_autofuse_scope))
      && disable_autofuse_scope) {
    GELOGI("Skip lowering node %s because it is in disable autofuse scope", node->GetName().c_str());
    return false;
  }

  const static std::set<std::string> kManulSkipLoweringNodes = ReadListStrEnv("EXPERIMENTAL_SKIP_LOWERING_NODES");
  if (kManulSkipLoweringNodes.count(node->GetName()) > 0U) {
    GELOGI("Skip lowering node %s because it is in skip lowering nodes list", node->GetName().c_str());
    return false;
  }

  auto in_anchors = node->GetAllInDataAnchors();
  auto out_anchors = node->GetAllOutDataAnchors();
  bool is_indata_empty = std::any_of(in_anchors.begin(), in_anchors.end(), [](const InDataAnchorPtr& in_anchor) -> bool {
    return (in_anchor != nullptr && IsInputAnchorEmptyTensor(in_anchor));
  });
  bool is_outdata_empty = std::any_of(out_anchors.begin(), out_anchors.end(), [](const OutDataAnchorPtr& out_anchor) -> bool {
    return (out_anchor != nullptr && IsOutputAnchorEmptyTensor(out_anchor.get()));
  });
  // 空 -> 非空 不lowering
  if (is_indata_empty && !is_outdata_empty) {
    GELOGD("Skip lowering node %s, because it is in empty tensor to nonempty tensor", node->GetName().c_str());
    return false;
  }
  if (!CheckIrSpec(node->GetOpDesc())) {
    GELOGW("Node %s check IR compatibility fail, should skip lowering", node->GetName().c_str());
    return false;
  }
  return true;
}

bool IsAnyKernelBoxIsExtern(const std::vector<loop::KernelBox> &kernel_boxes) {
  return std::any_of(kernel_boxes.begin(), kernel_boxes.end(),
                     [](const loop::KernelBox &box) { return box.IsExternKernel(); });
}

bool IsAllKernelBoxIsSupport(const std::vector<loop::KernelBox> &kernel_boxes) {
  return std::all_of(kernel_boxes.begin(), kernel_boxes.end(),
                     [](const loop::KernelBox &box) { return box.IsSupport(); });
}

bool IsAnyKernelBoxOversize(std::vector<loop::KernelBox> &kernel_boxes, const LoweringConfig &config) {
  for (auto &kernel_box : kernel_boxes) {
    if (kernel_box.NumOps() > config.max_loop_ops) {
      GELOGI("Kernel box %s num loop ops %zu > %zu", kernel_box.Name().c_str(), kernel_box.NumOps(),
             config.max_loop_ops);
      return true;
    }
    if (kernel_box.NumAscendNodes() > 1U && kernel_box.NumLoads() > config.max_loop_loads) {
      GELOGI("Kernel box %s num loads %zu > %zu", kernel_box.Name().c_str(), kernel_box.NumLoads(),
             config.max_loop_loads);
      return true;
    }
  }
  return false;
}

void RealizeKernelBoxesByCategory(const NodePtr &node, std::vector<loop::KernelBox> &kernel_boxes,
                                  const LoweringConfig &config) {
  auto node_realize_reason = WhyRealizeByNodeCategory(node);
  if (!node_realize_reason.empty()) {
    for (auto &kernel_box : kernel_boxes) {
      GELOGI("Realize persistent kernel box %s because node %s %s.", kernel_box.Name().c_str(), node->GetName().c_str(),
             node_realize_reason.c_str());
      kernel_box.Realize();
    }
    return;
  }
  for (auto &kernel_box : kernel_boxes) {
    if (kernel_box.IsRealizedPersistent()) {
      continue;
    }
    auto realize_reason = WhyRealizeByKernelBoxCategory(kernel_box, config);
    if (!realize_reason.empty()) {
      GELOGI("Realize persistent kernel box %s because %s.", kernel_box.Name().c_str(), realize_reason.c_str());
      kernel_box.Realize();
    }
  }
}

graphStatus AddDataEdgesForAscNode(const NodePtr &asc_node, const std::vector<const OutDataAnchor *> &inputs,
                                   ge::OutDataAnchor *origin_output, std::set<const ge::Node *> &used_in_nodes) {
  const auto asc_out_anchor = asc_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(asc_out_anchor);
  for (const auto &dst_anchor : origin_output->GetPeerInDataAnchors()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(origin_output).c_str(),
           loop::BufferName(dst_anchor).c_str(), loop::BufferName(asc_out_anchor).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(origin_output->shared_from_this(), dst_anchor));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(asc_out_anchor, dst_anchor));
  }

  for (size_t i = 0U; i < inputs.size(); i++) {
    const auto ascend_out = const_cast<ge::OutDataAnchor *>(inputs[i]);
    GE_ASSERT_NOTNULL(ascend_out);
    used_in_nodes.insert(ascend_out->GetOwnerNode().get());
    auto asc_input_anchor = asc_node->GetInDataAnchor(static_cast<int32_t>(i));
    GELOGD("Add new data edge %s->%s", loop::BufferName(ascend_out).c_str(),
           loop::BufferName(asc_input_anchor).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(ascend_out->shared_from_this(), asc_input_anchor));
  }
  return GRAPH_SUCCESS;
}

graphStatus LowerConcat(const NodePtr &node) {
  constexpr size_t kMaxFreeSymbols = 16;
  int64_t concat_dim = 0;
  int64_t concat_dim_tensor_index = -1L;
  if (!AttrUtils::GetInt(node->GetOpDesc(), "concat_dim", concat_dim)) {
    concat_dim_tensor_index = node->GetOpDesc()->GetInputIndexByName("concat_dim");
    GE_WARN_ASSERT(concat_dim_tensor_index >= 0, "Failed to get concat dim from tensor and attr");
    const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
    ge::Tensor concat_dim_tensor;
    GE_WARN_ASSERT(op.GetInputConstData("concat_dim", concat_dim_tensor) == ge::SUCCESS,
                   "Skip lowering node %s %s as failed to get concat dim", node->GetNamePtr(), node->GetTypePtr());

    const std::vector<int64_t> dims = concat_dim_tensor.GetTensorDesc().GetShape().GetDims();
    GE_WARN_ASSERT(dims.empty() || (dims.size() == 1U && dims[0] == 1U), "Concat dim must be a scalar or [1]");
    GE_WARN_ASSERT(concat_dim_tensor.GetData() != nullptr);

    const ge::DataType tensor_dtype = concat_dim_tensor.GetTensorDesc().GetDataType();
    if (tensor_dtype == ge::DT_INT32) {
      concat_dim = *reinterpret_cast<const int32_t *>(concat_dim_tensor.GetData());
    } else {
      GE_WARN_ASSERT(tensor_dtype == ge::DT_INT64, "Concat dim tensor type must be int32 or int64");
      concat_dim = *reinterpret_cast<const int64_t *>(concat_dim_tensor.GetData());
    }
  }
  std::vector<Expression> output_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(node->GetOutDataAnchor(0), output_dims));
  concat_dim = concat_dim < 0 ? concat_dim + static_cast<int64_t>(output_dims.size()) : concat_dim;
  GE_WARN_ASSERT(concat_dim >= 0 && concat_dim < static_cast<int64_t>(output_dims.size()),
                 "Concat dim %ld must in dim range [0, %zu)", concat_dim, output_dims.size());
  GE_WARN_ASSERT(output_dims[concat_dim].FreeSymbols().size() <= kMaxFreeSymbols,
                 "Output concat dim has too many free symbols: %zu", output_dims[concat_dim].FreeSymbols().size());

  std::vector<InDataAnchorPtr> inputs;
  int64_t input_index = 0;
  for (const auto &in_anchor : node->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(in_anchor);
    if ((concat_dim_tensor_index != -1L) && (input_index++ == concat_dim_tensor_index)) {
      continue;
    }
    inputs.emplace_back(in_anchor);
  }
  loop::StoreConcat(node->GetOutDataAnchor(0), inputs, static_cast<size_t>(concat_dim));
  return GRAPH_SUCCESS;
}

/**
 *  Tile/TileD算子Lowering函数，只支持可以等效成Broadcast的场景，判断逻辑如下：
 *  1. 获取复制次数 -> multiples
 *  2. 获取输入Shape，若长度 ＜ multiples长度，则从0位置开始补1 -> in_dims
 *  3.
 * 统计每根轴是否需要广播：若in_dims长度小，则标记为补轴，其余轴判断是否需要广播。支持的场景是：in_dims[i]或multiples[i]至少有1个为1。
 *  4. 将 Tile/TileD 算子 Lowering成Broadcast算子
 */
graphStatus LowerTile(const NodePtr &node) {
  // 1. 获取 multiples
  std::vector<int64_t> multiples;
  if (!AttrUtils::GetListInt(node->GetOpDesc(), "multiples", multiples)) {
    const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
    ge::Tensor multiples_tensor;
    GE_WARN_ASSERT(op.GetInputConstData("multiples", multiples_tensor) == ge::SUCCESS,
                   "Skip lowering node %s %s as failed to get multiples dim", node->GetNamePtr(), node->GetTypePtr());

    const std::vector<int64_t> dims = multiples_tensor.GetTensorDesc().GetShape().GetDims();
    GE_WARN_ASSERT(dims.size() == 1U, "Node %s multiples dims(%u) is not 1.", node->GetNamePtr(), dims.size());
    GE_WARN_ASSERT(multiples_tensor.GetData() != nullptr);

    const ge::DataType tensor_dtype = multiples_tensor.GetTensorDesc().GetDataType();
    for (int64_t i = 0L; i < dims[0]; ++i) {
      if (tensor_dtype == ge::DT_INT32) {
        int32_t axis = *reinterpret_cast<const int32_t *>(multiples_tensor.GetData() + i * sizeof(int32_t));
        multiples.emplace_back(axis);
      } else if (tensor_dtype == ge::DT_INT64) {
        int64_t axis = *reinterpret_cast<const int64_t *>(multiples_tensor.GetData() + i * sizeof(int64_t));
        multiples.emplace_back(axis);
      } else {
        GE_WARN_ASSERT(false, "%s multiples must be int32 or int64", node->GetNamePtr());
      }
    }
  }

  // 2. 获取输入Shape
  loop::Index in_dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto input_src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(input_src);
  GE_WARN_ASSERT(loop::GetBufferShape(input_src, in_dims) == GRAPH_SUCCESS);

  // 3. 如果in_dims长度小，则需要从前往后补轴
  GE_WARN_ASSERT(multiples.size() >= in_dims.size(), "Not support multiples.size=%zu < in_dims.size=%zu",
                 multiples.size(), in_dims.size());
  auto new_axis_count = multiples.size() - in_dims.size();
  std::vector<loop::BroadcastOp::DimKind> brc_status{new_axis_count, loop::BroadcastOp::DimKind::NEW_AXIS};

  // 4. 然后比较剩余的轴是否需要广播
  for (auto i = 0U; i < in_dims.size(); i++) {
    auto m_index = i + new_axis_count;
    GE_WARN_ASSERT((in_dims[i] == Symbol(1) or multiples[m_index] == 1L),
                   "Not support in_dims[%zu]=%s and multiples_dims[%zu]=%ld.", i, in_dims[i].Str().get(), m_index,
                   multiples[m_index]);
    brc_status.emplace_back(multiples[m_index] == 1L ? loop::BroadcastOp::DimKind::NORMAL
                                                     : loop::BroadcastOp::DimKind::BROADCAST);
  }

  // 5. 获取输出Shape, Lowering成broadcast
  auto output_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(output_anchor);
  auto brc = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), brc_status);
  (void)loop::Store(output_anchor, brc);
  return GRAPH_SUCCESS;
}

graphStatus GetListIntFromInput(const NodePtr &node, std::vector<int64_t> &value_vec, const std::string &input = "") {
  const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
  ge::Tensor val_tensor;
  if (op.GetInputConstData(input.c_str(), val_tensor) != ge::SUCCESS) {
    GELOGI("Force skip lowering node %s %s as failed to get tensor", node->GetNamePtr(), node->GetTypePtr());
    return GRAPH_FAILED;
  }
  const auto dims = val_tensor.GetTensorDesc().GetShape().GetDims();
  GE_WARN_ASSERT(dims.size() <= 1, "Input tensor must be a scalar or vector");
  const auto num_dim = dims.empty() ? 1 : dims[0];
  GE_WARN_ASSERT(num_dim >= 0, "Input tensor must be positive");
  GE_WARN_ASSERT(val_tensor.GetData() != nullptr);
  const ge::DataType dtype = val_tensor.GetTensorDesc().GetDataType();
  for (int64_t idx = 0; idx < num_dim; ++idx) {
    if (dtype == ge::DT_INT32) {
      int32_t tensor_val = *reinterpret_cast<const int32_t *>(val_tensor.GetData() + idx * sizeof(int32_t));
      value_vec.emplace_back(tensor_val);
    } else if (dtype == ge::DT_INT64) {
      int64_t tensor_val = *reinterpret_cast<const int64_t *>(val_tensor.GetData() + idx * sizeof(int64_t));
      value_vec.emplace_back(tensor_val);
    } else {
      GE_WARN_ASSERT(false, "Input tensor must be int32 or int64");
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus GetListIntFromAttr(const NodePtr &node, std::vector<int64_t> &value_vec,
                               const std::string &attr_name = "") {
  int64_t attr_val = 0;
  if (AttrUtils::GetInt(node->GetOpDesc(), attr_name, attr_val)) {
    value_vec.emplace_back(attr_val);
    return GRAPH_SUCCESS;
  }
  if (AttrUtils::GetListInt(node->GetOpDesc(), attr_name, value_vec)) {
    return GRAPH_SUCCESS;
  }
  return GRAPH_FAILED;
}

graphStatus GetListIntByInputOrAttr(const NodePtr &node, std::vector<int64_t> &value_vec, const std::string &input = "",
                                    const std::string &attr = "") {
  if (GetListIntFromAttr(node, value_vec, attr) == GRAPH_SUCCESS) {
    return GRAPH_SUCCESS;
  }
  GE_WARN_ASSERT(GetListIntFromInput(node, value_vec, input) == GRAPH_SUCCESS);
  return GRAPH_SUCCESS;
}

graphStatus BroadCastByInDataAnchors(const vector<InDataAnchorPtr> &indata_anchors, std::vector<loop::Index> &indices, loop::Index &broadcasted) {
  for (auto &in_anchor : indata_anchors) {
    GE_ASSERT_NOTNULL(in_anchor);
    auto src = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(src);
    auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    auto sym_attr = desc->GetAttrsGroup<SymbolicDescAttr>();
    GE_WARN_ASSERT(sym_attr != nullptr, "No symbolic desc attr for node %s", in_anchor->GetOwnerNode()->GetName().c_str());
    indices.emplace_back(sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims());
  }
  GE_WARN_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));
  return GRAPH_SUCCESS;
}

loop::LoopVar ScalarBroadcast2Size(const std::string &face, ge::DataType dtype, size_t new_size) {
  auto rst = loop::Scalar(face, dtype);
  std::vector<loop::BroadcastOp::DimKind> status(new_size, loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(new_size, loop::BroadcastOp::DimKind::NEW_AXIS);
  rst = loop::Broadcast(rst, status);
  return rst;
}

using TensorValue = std::variant<float, int8_t, int32_t, uint8_t, int16_t, uint16_t, uint32_t>;
template <typename Func>
string ProcessScalarTensor(const vector<ge::Tensor> &tensors, Func&& func) {
  GE_ASSERT(!tensors.empty());
  vector<TensorValue> scalar_tensors;
  const ge::DataType dtype = tensors[0].GetDataType();
  for (auto &tensor : tensors) {
    GE_ASSERT(tensor.GetDataType() == dtype);
    const void* data = tensor.GetData();
    switch (dtype) {
      case ge::DT_FLOAT:   scalar_tensors.emplace_back(*reinterpret_cast<const float*>(data)); break;
      case ge::DT_INT8:    scalar_tensors.emplace_back(*reinterpret_cast<const int8_t*>(data)); break;
      case ge::DT_INT32:   scalar_tensors.emplace_back(*reinterpret_cast<const int32_t*>(data)); break;
      case ge::DT_UINT8:   scalar_tensors.emplace_back(*reinterpret_cast<const uint8_t*>(data)); break;
      case ge::DT_INT16:   scalar_tensors.emplace_back(*reinterpret_cast<const int16_t*>(data)); break;
      case ge::DT_UINT16:  scalar_tensors.emplace_back(*reinterpret_cast<const uint16_t*>(data)); break;
      case ge::DT_UINT32:  scalar_tensors.emplace_back(*reinterpret_cast<const uint32_t*>(data)); break;
      default: return "";
    }
  }
  return func(scalar_tensors);
}
}  // namespace

graphStatus LoweringManager::Lowering(const NodePtr &node) {
  GE_ASSERT_NOTNULL(node);
  GELOGD("Start lowering node %s(%s)", node->GetTypePtr(), node->GetNamePtr());
  return Instance().LowerImpl(node);
}

graphStatus GetOriginToReplaced(const string &name, const Node *const &node, const ComputeGraphPtr &graph,
                                std::map<const OutDataAnchor *, OutDataAnchorPtr> &origin_to_replaced) {
  GE_ASSERT_NOTNULL(node);
  GELOGD("Copy node %s to graph %s", node->GetName().c_str(), name.c_str());
  for (uint32_t i = 0U; i < node->GetAllInDataAnchorsSize(); i++) {
    auto origin_input = node->GetInDataAnchor(static_cast<int32_t>(i));
    GE_ASSERT_NOTNULL(origin_input);
    auto peer_out = origin_input->GetPeerOutAnchor().get();
    if (peer_out == nullptr) {
      continue;
    }
    auto iter = origin_to_replaced.find(origin_input->GetPeerOutAnchor().get());
    if (iter == origin_to_replaced.end()) {
      GE_ASSERT_NOTNULL(peer_out->GetOwnerNode());
      GE_ASSERT_NOTNULL(peer_out->GetOwnerNode()->GetOpDesc());
      GELOGD("Graph %s add data for source %s", name.c_str(), peer_out->GetOwnerNode()->GetName().c_str());
      const auto op_desc = std::make_shared<OpDesc>(loop::BufferName(peer_out), DATA);
      op_desc->AddOutputDesc(peer_out->GetOwnerNode()->GetOpDesc()->GetOutputDesc(peer_out->GetIdx()));
      NodePtr data = graph->AddNode(op_desc);
      GE_ASSERT_NOTNULL(data);
      GE_ASSERT_NOTNULL(data->GetOutDataAnchor(0));
      origin_to_replaced[peer_out] = data->GetOutDataAnchor(0);
    }
  }
  const auto copied = graph->AddNode(GraphUtils::CopyOpDesc(node->GetOpDesc()));
  GE_ASSERT_NOTNULL(copied);
  for (uint32_t i = 0U; i < node->GetAllInDataAnchorsSize(); i++) {
    auto copied_input = copied->GetInDataAnchor(static_cast<int32_t>(i));
    auto origin_input = node->GetInDataAnchor(static_cast<int32_t>(i));
    auto peer_out = origin_input->GetPeerOutAnchor().get();
    if (peer_out != nullptr) {
      GELOGD("Graph %s add edge from %s to %s", name.c_str(), loop::BufferName(peer_out).c_str(),
             loop::BufferName(copied_input).c_str());
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(origin_to_replaced[peer_out], copied_input));
    }
  }
  for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); i++) {
    origin_to_replaced[node->GetOutDataAnchor(static_cast<int32_t>(i)).get()] =
        copied->GetOutDataAnchor(static_cast<int32_t>(i));
  }
  return GRAPH_SUCCESS;
}

ComputeGraphPtr LoweringManager::GetFusedOriginComputeGraph(const AutoFuseAttrs &attrs) {
  GE_ASSERT_NOTNULL(attrs.GetAscGraph());
  std::string name = attrs.GetAscGraph()->GetName() + "_origin";
  GELOGI("Cut origin compute graph %s for asc graph %s", name.c_str(), attrs.GetAscGraph()->GetName().c_str());
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>(name);
  GE_ASSERT_NOTNULL(graph);
  std::map<const OutDataAnchor *, OutDataAnchorPtr> origin_to_replaced;
  std::set<const ge::Node *> origin_ge_node;
  for (auto &node : attrs.GetOriginNodes()) {
    origin_ge_node.insert(node);
  }
  for (auto &node : origin_ge_node) {
    GE_ASSERT(GetOriginToReplaced(name, node, graph, origin_to_replaced) == GRAPH_SUCCESS);
  }
  for (auto target_buffer : attrs.GetOriginOutputBuffers()) {
    auto iter = origin_to_replaced.find(target_buffer);
    GE_ASSERT(iter != origin_to_replaced.end());
    auto desc = std::make_shared<OpDesc>(loop::BufferName(target_buffer), NETOUTPUT);
    desc->AddInputDesc(GeTensorDesc());
    const auto net_output = graph->AddNode(desc);
    GE_ASSERT_NOTNULL(net_output);
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(iter->second, net_output->GetInDataAnchor(0)));
  }
  GE_DUMP(graph, "After_reconstruct_graph");
  return graph;
}

graphStatus FusedSubgraphLoopToAscBackendOp(
    const ComputeGraphPtr &graph, const AscBackendFuseConfig &config,
    std::map<const ge::OutDataAnchor *, ge::OutDataAnchor *> &ascend_out_to_asc_out, CounterPtr counter) {
  for (auto &node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    std::vector<loop::KernelBox> kernel_boxes = GetRealizedKernelBoxes(node, config);
    NodePtr expect_position = node;  // Start position for Asc op
    for (auto &kernel_box : kernel_boxes) {
      auto *target_buffer = const_cast<ge::OutDataAnchor *>(kernel_box.TargetBuffer());
      GE_ASSERT_NOTNULL(target_buffer);
      std::vector<const OutDataAnchor *> inputs;
      auto op_desc = BuildOpDescForKernelBox(kernel_box, inputs, counter);
      if (op_desc == nullptr) {  // Maybe trigger by unsupported asc dtype, we never failed lowering
        GELOGW("Drop kernel box %s for buffer %s as failed to build AscendC IR node", kernel_box.Name().c_str(),
               loop::BufferName(target_buffer).c_str());
        continue;
      }
      auto asc_node = graph->InsertNode(expect_position, op_desc);
      GE_ASSERT_NOTNULL(asc_node);
      expect_position = asc_node;
      ascend_out_to_asc_out[target_buffer] = asc_node->GetOutDataAnchor(0).get();
      for (auto &input : inputs) {
        auto iter = ascend_out_to_asc_out.find(input);
        if (iter != ascend_out_to_asc_out.end()) {
          input = iter->second;
        }
      }
      std::set<const ge::Node *> used_in_nodes;
      GE_ASSERT_GRAPH_SUCCESS(AddDataEdgesForAscNode(asc_node, inputs, target_buffer, used_in_nodes));

      std::set<NodePtr> unused_in_nodes;
      GE_ASSERT_GRAPH_SUCCESS(GetUnusedInNodes(kernel_box, used_in_nodes, unused_in_nodes));
      for (auto &ctl_node : unused_in_nodes) {
        GELOGI("Unused input %s(\"%s\") after lowering %s, add control edge to asc node %s", ctl_node->GetTypePtr(),
               ctl_node->GetNamePtr(), kernel_box.Name().c_str(), asc_node->GetName().c_str());
        GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(ctl_node->GetOutControlAnchor(), asc_node->GetInControlAnchor()));
      }
      GE_ASSERT_GRAPH_SUCCESS(MoveControlEdges(node, asc_node));
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus LoweringManager::FusedLoopToAscBackendOp(const ComputeGraphPtr &graph, const AscBackendFuseConfig &config, CounterPtr counter) {
  GE_ASSERT_NOTNULL(graph);
  GELOGI("Start fuse lowered graph %s to AscendC IR", graph->GetName().c_str());
  std::map<const ge::OutDataAnchor *, ge::OutDataAnchor *> ascend_out_to_asc_out;
  auto graphs = graph->GetAllSubgraphs();
  if (std::find(graphs.begin(), graphs.end(), graph) == graphs.end()) {
    graphs.insert(graphs.begin(), graph);
  }
  auto default_counter = std::make_unique<DefaultCounter>();
  for (const auto &subgraph : graphs) {
    if (counter != nullptr) {
      GE_ASSERT_SUCCESS(FusedSubgraphLoopToAscBackendOp(subgraph, config, ascend_out_to_asc_out, counter));
    } else {
      GELOGD("Used default counter.");
      GE_ASSERT_SUCCESS(FusedSubgraphLoopToAscBackendOp(subgraph, config, ascend_out_to_asc_out, default_counter.get()));
    }
  }
  return GRAPH_SUCCESS;
}

bool IsSkipLifting(const NodePtr &node, size_t min_compute_nodes) {
  auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
  GE_ASSERT_NOTNULL(fuse_attrs);
  auto nodes = fuse_attrs->GetOriginNodes();
  vector<const Node*> compute_ops =GetComputeOps(nodes);
  if (compute_ops.size() >= min_compute_nodes) {
    GELOGD("Skip lifting node %s as num fused nodes num %zu >= %zu", node->GetName().c_str(),
           compute_ops.size(), min_compute_nodes);
    return true;
  }
  if (fuse_attrs->GetOriginOutputBuffers().size() > 1U) {
    GELOGD("Skip lifting node %s as num origin output anchors %zu > 1", node->GetName().c_str(),
           fuse_attrs->GetOriginOutputBuffers().size());
    return true;
  }

  if (!fuse_attrs->GetOptimizedInputBuffers().empty()) {
    auto optimized_input_buffers = fuse_attrs->GetOptimizedInputBuffers();
    for (auto optimized_input_buffer : optimized_input_buffers) {
      GE_ASSERT_NOTNULL(optimized_input_buffer);
      GE_ASSERT_NOTNULL(optimized_input_buffer->GetOwnerNode());
      if (optimized_input_buffer->GetOwnerNode()->GetType() != "Const" &&
          optimized_input_buffer->GetOwnerNode()->GetType() != "Constant") {
        GELOGD("Skip lifting node %s as it optimize buffer loads %s", node->GetName().c_str(),
               loop::BufferName(*fuse_attrs->GetOptimizedInputBuffers().begin()).c_str());
        return true;
          }
    }
  }

  static constexpr size_t kMinOneNodeInData = 64U;
  if (fuse_attrs->GetOriginNodes().size() == 1U && fuse_attrs->GetOriginNodes().at(0) != nullptr &&
      fuse_attrs->GetOriginNodes().at(0)->GetAllInDataAnchorsSize() >= kMinOneNodeInData) {
    GELOGI("Skip lifting node %s as it Only one node But Origin Input Size %u", node->GetName().c_str(),
           fuse_attrs->GetOriginNodes().at(0)->GetAllInDataAnchorsSize());
    return true;
  }

  return false;
}

graphStatus LoweringManager::LiftingOneNodeAscBackendOp(const ComputeGraphPtr &graph) {
  GE_ASSERT_NOTNULL(graph);
  std::map<NodePtr, std::vector<NodePtr>> node_maybe_lifting_outputs;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetType() != kAscBackend && node->GetType() != kAscBackendNoKernelOp) {
      continue;
    }
    auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
    if (fuse_attrs == nullptr) {
      GELOGD("Skip lifting node %s as no autofuse attrs", node->GetName().c_str());
      continue;
    }
    static constexpr size_t kMinComputeNodes = 2U;
    if (IsSkipLifting(node, kMinComputeNodes)) {
      continue;
    }
    auto &origin_output = fuse_attrs->GetOriginOutputBuffers()[0];
    GE_ASSERT_NOTNULL(origin_output);

    if (origin_output->GetOwnerNode()->GetAllOutDataAnchorsSize() > 1U) {
      auto &maybe_lifting = node_maybe_lifting_outputs[origin_output->GetOwnerNode()];
      maybe_lifting.push_back(node);
      GELOGD("Maybe lifting %s of node %s", node->GetName().c_str(), origin_output->GetOwnerNode()->GetName().c_str());
      if (maybe_lifting.size() == origin_output->GetOwnerNode()->GetAllOutDataAnchorsSize()) {
        GELOGI("Lift AscBackend nodes %s as num fused nodes %zu < %zu [%s]",
               loop::StrJoin(maybe_lifting, [](const NodePtr &n) { return n->GetName(); }).c_str(),
               fuse_attrs->GetOriginNodes().size(), kMinComputeNodes,
               loop::StrJoin(fuse_attrs->GetOriginNodes(), [](const Node *n) {
                 return n->GetType() + "(" + n->GetName() + ")";
               }).c_str());
        GE_ASSERT_GRAPH_SUCCESS(LiftingAscBackendOps(maybe_lifting));
        maybe_lifting.clear();
      }
      continue;
    }

    GELOGI("Lift AscBackend node %s as num fused nodes %zu < %zu [%s]", node->GetName().c_str(),
           fuse_attrs->GetOriginNodes().size(), kMinComputeNodes,
           loop::StrJoin(fuse_attrs->GetOriginNodes(), [](const Node *n) {
             return n->GetType() + "(" + n->GetName() + ")";
           }).c_str());
    GE_ASSERT_GRAPH_SUCCESS(LiftingAscBackendOp(node));
  }
  return GRAPH_SUCCESS;
}

bool LoweringManager::IsLoweringRegistered(const std::string &op_type) const {
  return lowerings_.find(op_type) != lowerings_.end();
}

void LoweringManager::Register(const std::string &op_type, const std::function<graphStatus(const NodePtr &)> &lower) {
  Instance().RegisterImpl(op_type, lower);
}

LoweringManager &LoweringManager::Instance() {
  static LoweringManager instance;
  return instance;
}

void LoweringManager::RegisterImpl(const std::string &op_type,
                                   const std::function<graphStatus(const NodePtr &)> &lower) {
  lowerings_[op_type] = lower;
}

graphStatus LoweringManager::LowerImpl(const NodePtr &node) {
  auto op_type = node->GetType();
  auto iter = lowerings_.find(op_type);
  if (iter == lowerings_.end()) {
    GELOGD("No lowering registered for op %s", op_type.c_str());
    return FallbackLowering(node);
  }
  return iter->second(node);
}

graphStatus LoweringManager::LoweringGraph(const ComputeGraphPtr &graph, const LoweringConfig &config) {
  GE_ASSERT_NOTNULL(graph);
  GELOGI("Start lowering graph %s", graph->GetName().c_str());
  for (auto &node : graph->GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    GE_ASSERT_NOTNULL(node->GetOpDesc());
    if (!IsNodeShouldLowering(node) || Lowering(node) != GRAPH_SUCCESS) {
      GELOGI("Fallback lowering for node %s, type %s", node->GetName().c_str(), node->GetType().c_str());
      (void)FallbackLowering(node);
      continue;
    }
    std::vector<loop::KernelBox> kernel_boxes = GetNodeKernelBoxes(node);
    // Fallback just like realize all output kernel box persistent if any kernel box is invalid
    if (IsAnyKernelBoxIsExtern(kernel_boxes)) {
      GELOGI("Fallback lowering for node %s, type %s as has external kernel box", node->GetName().c_str(),
             node->GetType().c_str());
      FallbackLowering(node);  // Run origin ascend ir kernel
      continue;
    }

    if (!IsAllKernelBoxIsSupport(kernel_boxes)) {
      GELOGI("Fallback lowering for node %s, type %s as has dtype unsupported kernel box", node->GetName().c_str(),
             node->GetType().c_str());
      FallbackLowering(node);
      continue;
    }
    if (IsAnyKernelBoxOversize(kernel_boxes, config)) {
      GELOGI("Try re-lowering for node %s, type %s after realize inputs as kernel box is oversize",
             node->GetName().c_str(), node->GetType().c_str());
      if (RealizeInputsAndLowering(node) != GRAPH_SUCCESS) {
        GELOGI("Fallback lowering for node %s, type %s as lowered failed after realize inputs", node->GetName().c_str(),
               node->GetType().c_str());
        (void)FallbackLowering(node);
        continue;
      }
      kernel_boxes = GetNodeKernelBoxes(node);
      if (IsAnyKernelBoxOversize(kernel_boxes, config)) {
        GELOGI("Fallback lowering for node %s, type %s as kernel box oversize after realize inputs",
               node->GetName().c_str(), node->GetType().c_str());
        (void)FallbackLowering(node);
        continue;
      }
    }

    for (auto &kernel_box : kernel_boxes) {
      RealizeUnusedBuffers(kernel_box);  // Realize unused buffers, such as input buffer of zero_like
    }

    RealizeKernelBoxesByCategory(node, kernel_boxes, config);
  }
  return GRAPH_SUCCESS;
}

graphStatus LoweringManager::LoweringGraphToAscBackend(const ComputeGraphPtr &graph, const LoweringConfig &config,
                                                       const AscBackendFuseConfig &fuse_config) {
  GE_ASSERT_GRAPH_SUCCESS(LoweringGraph(graph, config));
  GE_ASSERT_GRAPH_SUCCESS(FusedLoopToAscBackendOp(graph, fuse_config));
  return GRAPH_SUCCESS;
}

graphStatus Broadcast(const std::vector<loop::Index> &indices, loop::Index &broadcasted) {
  GE_ASSERT(!indices.empty());
  size_t max_rank = indices[0].size();
  for (size_t i = 1U; i < indices.size(); ++i) {
    max_rank = std::max(max_rank, indices[i].size());
  }
  broadcasted.clear();
  broadcasted.resize(max_rank, Symbol(1));
  for (size_t current_dim = max_rank; current_dim > 0U; --current_dim) {
    size_t idx = current_dim - 1U;
    for (const auto &index : indices) {
      if (idx + index.size() < max_rank) {
        continue;
      }
      size_t current = idx - (max_rank - index.size());
      if (index.size() <= current || index[current] == broadcasted[idx]) {
        continue;
      }
      broadcasted[idx] = index[current];
      break;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus LowerPointwise(const NodePtr &node,
                           const std::function<loop::LoopVar(const std::vector<loop::LoopVar> &)> &kernel) {
  std::vector<loop::Index> indices;
  std::vector<ge::DataType> dtypes;
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    auto src = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(src);
    auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    auto sym_attr = desc->GetAttrsGroup<SymbolicDescAttr>();
    GE_WARN_ASSERT(sym_attr != nullptr, "No symbolic desc attr for node %s", node->GetName().c_str());
    indices.emplace_back(sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims());
    dtypes.emplace_back(desc->GetDataType());
  }

  std::vector<loop::LoopVar> vars;
  if (dtypes.size() > 1U) {
    loop::Index broadcasted;
    GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));
    for (int32_t i = 0; i < static_cast<int32_t>(dtypes.size()); ++i) {
      vars.emplace_back(loop::Broadcast(loop::Load(node->GetInDataAnchor(i)), indices[i], broadcasted));
    }
  } else if (dtypes.size() == 1U) {
    vars.emplace_back(loop::Load(node->GetInDataAnchor(0)));
  }

  auto out_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_anchor);

  (void)loop::Store(out_anchor, kernel(vars));

  return GRAPH_SUCCESS;
}

graphStatus GetReduceDims(const NodePtr &node, std::vector<int64_t> &reduce_axes, const std::string &input = "axes",
                          const std::string &attr = "axes") {
  size_t num_inputs = node->GetAllInDataAnchorsSize();
  if (num_inputs == 1U) {
    GE_WARN_ASSERT(AttrUtils::GetListInt(node->GetOpDesc(), attr, reduce_axes));
    return GRAPH_SUCCESS;
  }
  GE_ASSERT(num_inputs == 2U);
  const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
  ge::Tensor axes_tensor;
  if (op.GetInputConstData(input.c_str(), axes_tensor) != ge::SUCCESS) {
    GELOGI("Force skip lowering node %s %s as dynamic axes", node->GetNamePtr(), node->GetTypePtr());
    return GRAPH_FAILED;
  }

  const std::vector<int64_t> dims = axes_tensor.GetTensorDesc().GetShape().GetDims();
  GE_WARN_ASSERT(dims.size() <= 1U, "Reduce axis must be a scalar or vector");
  const int64_t num_axes = dims.empty() ? 1 : dims[0];
  GE_WARN_ASSERT(num_axes >= 0, "Reduce axis must be positive");
  GE_WARN_ASSERT(axes_tensor.GetData() != nullptr);

  ge::DataType tensor_dtype = axes_tensor.GetTensorDesc().GetDataType();
  for (int64_t i = 0; i < num_axes; ++i) {
    if (tensor_dtype == ge::DT_INT32) {
      int32_t axis = *reinterpret_cast<const int32_t *>(axes_tensor.GetData() + i * sizeof(int32_t));
      reduce_axes.emplace_back(axis);
    } else if (tensor_dtype == ge::DT_INT64) {
      int64_t axis = *reinterpret_cast<const int64_t *>(axes_tensor.GetData() + i * sizeof(int64_t));
      reduce_axes.emplace_back(axis);
    } else {
      GE_WARN_ASSERT(false, "Reduce axis must be int32 or int64");
    }
  }

  return GRAPH_SUCCESS;
}

graphStatus LowerReduction(const NodePtr &node, loop::ReduceType reduce_type) {
  std::vector<int64_t> reduce_axes;
  string input = "axes";
  if (node->GetAllInDataAnchorsSize() == 2U) {
    auto op_desc = node->GetOpDesc();
    GE_ASSERT(op_desc != nullptr);
    input = op_desc->GetInputNameByIndex(1U);
  }
  GE_WARN_ASSERT(GetReduceDims(node, reduce_axes, input) == GRAPH_SUCCESS);
  const auto reduce_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(reduce_anchor);
  std::vector<Expression> src_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(reduce_anchor, src_dims),
                               "Skip lowering %s as input %s has no sym shape", node->GetName().c_str(),
                               loop::BufferName(reduce_anchor).c_str());
  const auto out_anchor = node->GetOutDataAnchor(0);
  std::vector<Expression> dst_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(out_anchor, dst_dims), "Skip lowering %s as output %s no sym shape",
                               node->GetName().c_str(), loop::BufferName(out_anchor).c_str());
  vector<size_t> reduce_axes_u;
  for (auto reduce_dim : reduce_axes) {
    if (reduce_dim < 0) {
      GE_WARN_ASSERT(reduce_dim + static_cast<int64_t>(src_dims.size()) >= 0, "Reduce axis %ld over rank %zu", reduce_dim,
                     src_dims.size());
      reduce_dim += static_cast<int64_t>(src_dims.size());
    }
    GE_WARN_ASSERT(reduce_dim >= 0 && static_cast<size_t>(reduce_dim) < src_dims.size(),
      "Reduce axis %ld must >=0 and within rank %zu", reduce_dim, src_dims.size());
    reduce_axes_u.emplace_back(static_cast<size_t>(reduce_dim));
  }
  (void)loop::StoreReduction(reduce_type, out_anchor, loop::Load(reduce_anchor), src_dims, reduce_axes_u);
  return GRAPH_SUCCESS;
}

graphStatus LowerSlice(const NodePtr &node) {
  const auto x_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x_anchor);
  std::vector<ge::Expression> x_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(x_anchor, x_dims));
  GE_ASSERT(!x_dims.empty());
  vector<int64_t> offsets = {};
  GE_WARN_ASSERT(GetListIntByInputOrAttr(node, offsets, "offsets", "offsets") == GRAPH_SUCCESS);
  GE_ASSERT(!offsets.empty());
  vector<Expression> start;
  vector<Expression> stride;
  for (const auto &offset : offsets) {
    start.push_back(Symbol(offset));
    stride.push_back(Symbol(1));
  }

  bool not_lowering = false;
  auto slice = loop::StoreStridedSlice(node->GetOutDataAnchor(0), x_anchor, start, stride, x_dims, not_lowering);
  if (not_lowering) {
    loop::StoreExtern(node->GetOutDataAnchor(0));
    return GRAPH_SUCCESS;
  }
  loop::Store(node->GetOutDataAnchor(0), slice);
  return GRAPH_SUCCESS;
}

graphStatus LowerStridedSlice(const NodePtr &node) {
  const auto x_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x_anchor);
  std::vector<ge::Expression> x_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(x_anchor, x_dims));
  GE_ASSERT(!x_dims.empty());
  vector<int64_t> begin_list = {};
  vector<int64_t> stride_list = {};
  GE_WARN_ASSERT(GetListIntByInputOrAttr(node, begin_list, "begin", "begin") == GRAPH_SUCCESS);
  GE_ASSERT(!begin_list.empty());
  GE_WARN_ASSERT(GetListIntByInputOrAttr(node, stride_list, "strides", "strides") == GRAPH_SUCCESS);
  GE_ASSERT(!stride_list.empty());
  vector<Expression> start;
  vector<Expression> stride;
  StridedSliceMaskAttr mask_attr;
  StrdedSliceIndexInputs index_input;
  GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), "begin_mask", mask_attr.begin_mask));
  GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), "end_mask", mask_attr.end_mask));
  GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), "ellipsis_mask", mask_attr.ellipsis_mask));
  GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), "new_axis_mask", mask_attr.new_axis_mask));
  GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), "shrink_axis_mask", mask_attr.shrink_axis_mask));

  auto stride_list_end_index = stride_list.size() - 1;
  GE_WARN_ASSERT(stride_list[stride_list_end_index] == 1, "The end stride of %s is %ld, it must be equal to one.",
                 node->GetName().c_str(), stride_list[stride_list_end_index]);

  for (size_t i = 0; i < begin_list.size(); ++i) {
    GE_WARN_ASSERT(stride_list[i] >= 0, "The value stride of %s is %ld, it must be greater than or equal to zero.",
                   node->GetName().c_str(), stride_list[i]);
    index_input.start_indexes.push_back(begin_list[i] >= 0 ? Symbol(begin_list[i]) : Symbol(begin_list[i]) + x_dims[i]);
    index_input.strides_indexes.push_back(Symbol(stride_list[i]));
  }
  GE_WARN_ASSERT_GRAPH_SUCCESS(InferShapeStridedSlice(x_dims, mask_attr, index_input));
  bool not_lowering = false;
  auto stride_slice = loop::StoreStridedSlice(node->GetOutDataAnchor(0), x_anchor, index_input.start_indexes,
                                              index_input.strides_indexes, x_dims, not_lowering);
  if (not_lowering) {
    loop::StoreExtern(node->GetOutDataAnchor(0));
    return GRAPH_SUCCESS;
  }
  loop::Store(node->GetOutDataAnchor(0), stride_slice);
  return GRAPH_SUCCESS;
}

bool CheckEndDimHasOne(const NodePtr &node){
  for (const auto &out_anchor : node->GetAllOutDataAnchors()) {
    std::vector<Expression> output_dims;
    GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(out_anchor, output_dims));
    if (!output_dims.empty()) {
      auto index = output_dims.size() - 1;
      if (output_dims[index] == Symbol(1)) {
        GELOGI("output end dim has 1, not lowering.");
        return true;
      }
    }
  }
  return false;
}

graphStatus ComputeSplitSplits(const NodePtr &node, Expression &x_dim, vector<Expression> &size_splits) {
  vector<int64_t> num_split_list = {};
  GE_WARN_ASSERT(GetListIntByInputOrAttr(node, num_split_list, "num_split", "num_split") == GRAPH_SUCCESS);
  GE_ASSERT(!num_split_list.empty());

  vector<int64_t> size_splits_list = {};
  if (node->GetType() == "SplitVD" || node->GetType() == "SplitV") {
    GE_WARN_ASSERT(GetListIntByInputOrAttr(node, size_splits_list, "size_splits", "size_splits") == GRAPH_SUCCESS);
    GE_ASSERT(!size_splits_list.empty());
    for (size_t i = 0; i < size_splits_list.size(); ++i) {
      size_splits.push_back(Symbol(size_splits_list[i]));
    }
  } else {
    size_splits.assign(num_split_list[0], x_dim / Symbol(num_split_list[0]));
  }
  return GRAPH_SUCCESS;
}

graphStatus LowerSplit(const NodePtr &node) {
  const int32_t input_idx = node->GetType() == "Split" ? 1 : 0;
  const auto x_anchor = node->GetInDataAnchor(input_idx);
  GE_ASSERT_NOTNULL(x_anchor);
  vector<ge::Expression> x_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(x_anchor, x_dims));
  GE_ASSERT(!x_dims.empty());
  vector<int64_t> split_dim_list = {};
  GE_WARN_ASSERT(GetListIntByInputOrAttr(node, split_dim_list, "split_dim", "split_dim") == GRAPH_SUCCESS);
  GE_ASSERT(!split_dim_list.empty());
  auto split_dim = split_dim_list[0];
  GE_ASSERT_TRUE(split_dim < static_cast<int64_t>(x_dims.size()) && split_dim >= -static_cast<int64_t>(x_dims.size()),
    "Split dim %ld must in rank range[-%zu, %zu).", split_dim, x_dims.size(), x_dims.size());

  vector<Expression> start;
  vector<Expression> stride;
  vector<Expression> size_splits;
  for (size_t i = 0; i < x_dims.size(); ++i) {
    stride.push_back(Symbol(1));
    start.push_back(Symbol(0));
  }
  if (split_dim < 0) {
    split_dim += static_cast<int64_t>(x_dims.size());
  }
  GE_WARN_ASSERT_GRAPH_SUCCESS(ComputeSplitSplits(node, x_dims[split_dim], size_splits));

  if (CheckEndDimHasOne(node)) {
    return GRAPH_FAILED;
  }
  Expression offset = Symbol(0);
  int32_t index = 0;
  for (const auto &out_anchor : node->GetAllOutDataAnchors()) {
    start[split_dim] = offset;
    bool not_lowering = false;
    auto split_lowering = loop::StoreStridedSlice(out_anchor, x_anchor, start, stride, x_dims, not_lowering);
    if (not_lowering) {
      loop::StoreExtern(out_anchor);
      continue;
    }
    loop::Store(out_anchor, split_lowering);
    offset = offset + size_splits[index++];
  }
  return GRAPH_SUCCESS;
}

graphStatus LowerGather(const NodePtr &node) {
  const ge::OpDescPtr gather_op_desc = node->GetOpDesc();
  int64_t op_impl_mode = -1L;
  int64_t batch_dims = -1L;
  int64_t input_nums = 0L;
  ge::AttrUtils::GetInt(gather_op_desc, "_op_impl_mode_enum", op_impl_mode);
  ge::AttrUtils::GetInt(gather_op_desc, "batch_dims", batch_dims);
  GE_WARN_ASSERT(op_impl_mode != gather_mode_two,
                  "Skip lowering node %s %s as Gather is in high_performance mode", node->GetNamePtr(), node->GetTypePtr());
  GE_WARN_ASSERT(batch_dims == 0,
                  "Skip lowering node %s %s as batch dims is not 0", node->GetNamePtr(), node->GetTypePtr());
  std::vector<Expression> dims;
  auto indices = node->GetInDataAnchor(1)->GetPeerOutAnchor().get();
  GE_WARN_ASSERT((loop::GetBufferShape(indices, dims) == GRAPH_SUCCESS && !dims.empty()),
                 "Skip lowering node %s %s as indices is scalar", node->GetNamePtr(), node->GetTypePtr());
  for (auto &anchor : node->GetAllInDataAnchors()) {
    if (anchor == nullptr || anchor->GetPeerOutAnchor() == nullptr) {
      continue;
    }
    input_nums ++ ;
    loop::GetKernelBox(anchor->GetPeerOutAnchor()).Realize();
  }

  if (input_nums == gather_data_num_two) { // lowering for Gather
    auto loop_var = loop::GatherLoad(node->GetOutDataAnchor(0), node->GetInDataAnchor(0), node->GetInDataAnchor(1), 0);
    (void)loop::Store(node->GetOutDataAnchor(0), loop_var).Realize();
  } else if (input_nums == gather_data_num_three) { // lowering for GatherV2
    auto node_axis = node->GetInDataAnchor(2)->GetPeerOutAnchor();
    auto node_type = node_axis->GetOwnerNode()->GetOpDesc()->GetType();
    GE_WARN_ASSERT(((node_axis != nullptr) && ((node_type == CONSTANT))),
                    "Skip lowering node %s %s as axis is not a CONSTANT input", node->GetNamePtr(), node->GetTypePtr());

    vector<int64_t> axis = {};
    GE_WARN_ASSERT(GetListIntByInputOrAttr(node, axis, "axis", "axis") == GRAPH_SUCCESS);
    GE_ASSERT(!axis.empty());

    std::vector<Expression> params_dims;
    GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(node->GetInDataAnchor(0), params_dims));
    axis[0] = axis[0] < 0 ? axis[0] + static_cast<int64_t>(params_dims.size()) : axis[0];
    GE_WARN_ASSERT(axis[0] >= 0 && axis[0] < static_cast<int64_t>(params_dims.size()),
                  "Axis %ld must in dim range [0, %zu)", axis[0], params_dims.size());
    GE_WARN_ASSERT(axis[0] + 1 == static_cast<int64_t>(params_dims.size()),
                   "Skip lowering node %s %s as is not last dim gather", node->GetNamePtr(), node->GetTypePtr());
    auto loop_var = loop::GatherLoad(node->GetOutDataAnchor(0), node->GetInDataAnchor(0), node->GetInDataAnchor(1), axis[0]);
    (void)loop::Store(node->GetOutDataAnchor(0), loop_var).Realize();
  }

  return GRAPH_SUCCESS;
}

bool IsPermSupported(const Permutation& perm) {
  switch(perm.size()) {
    case transpose_two_perms: return SUPPORTED_TWO_PERMS.find(perm) != SUPPORTED_TWO_PERMS.end();
    case transpose_three_perms: return SUPPORTED_THREE_PERMS.find(perm) != SUPPORTED_THREE_PERMS.end();
    case transpose_four_perms: return SUPPORTED_FOUR_PERMS.find(perm) != SUPPORTED_FOUR_PERMS.end();
    default: return false;
  }
}

graphStatus GetTransposePerms(const NodePtr &node, std::vector<int64_t> &perm) {
  if (!AttrUtils::GetListInt(node->GetOpDesc(), "perm", perm)) {
    const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
    ge::Tensor perm_tensor;
    GE_WARN_ASSERT(op.GetInputConstData("perm", perm_tensor) == ge::SUCCESS,
                   "Skip lowering node %s %s as failed to get perm dim", node->GetNamePtr(), node->GetTypePtr());

    const std::vector<int64_t> dims = perm_tensor.GetTensorDesc().GetShape().GetDims();
    GE_WARN_ASSERT(dims.size() == 1U, "Node %s perm dims(%u) is not 1.", node->GetNamePtr(), dims.size());
    GE_WARN_ASSERT(perm_tensor.GetData() != nullptr);

    const ge::DataType tensor_dtype = perm_tensor.GetTensorDesc().GetDataType();
    for (int64_t i = 0L; i < dims[0]; ++i) {
      if (tensor_dtype == ge::DT_INT32) {
        int32_t axis = *reinterpret_cast<const int32_t *>(perm_tensor.GetData() + i * sizeof(int32_t));
        perm.emplace_back(axis);
      } else if (tensor_dtype == ge::DT_INT64) {
        int64_t axis = *reinterpret_cast<const int64_t *>(perm_tensor.GetData() + i * sizeof(int64_t));
        perm.emplace_back(axis);
      } else {
        GE_WARN_ASSERT(false, "%s multiples must be int32 or int64", node->GetNamePtr());
      }
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus LowerTranspose(const NodePtr &node) {
  //暂时添加环境变量控制是否启用
  if (!ge::AutoFuseConfig::LoweringConfig().experimental_lowering_transpose &&
      !std::getenv("ENABLE_LOWER_TRANSPOSE")) {
    return GRAPH_FAILED;
  }

  const auto x_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x_anchor);
  auto src = x_anchor->GetPeerOutAnchor();
  if (src != nullptr) {
    loop::GetKernelBox(src).Realize();
  }
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  const ge::DataType input_dtype = desc->GetDataType();
  if (input_dtype != DT_FLOAT16 && input_dtype != DT_FLOAT) {
    GELOGI("input dtype is not float32 or float16 , not lowering.");
    return GRAPH_FAILED;
  }

  auto x = loop::Load(node->GetInDataAnchor(0));
  std::vector<int64_t> perm;
  auto ret = GetTransposePerms(node, perm);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }
  auto transpose_can_lower = IsPermSupported(perm);
  if (transpose_can_lower != true) {
    GELOGI("dims or perm is not supported, not lowering.");
    return GRAPH_FAILED;
  }
  std::vector<size_t> perm_tmp;
  for (int64_t i : perm) {
    perm_tmp.emplace_back(static_cast<size_t>(i));
  }
  x = loop::Permute(x, perm_tmp);
  loop::Store(node->GetOutDataAnchor(0), x).Realize();
  return GRAPH_SUCCESS;
}

REGISTER_POINTWISE_LOWER(Abs, loop::Abs);
REGISTER_POINTWISE_LOWER(Add, loop::Add);
REGISTER_POINTWISE_LOWER(AddV2, loop::Add);
REGISTER_POINTWISE_LOWER(BitwiseAnd, loop::BitwiseAnd);
REGISTER_POINTWISE_LOWER(ClipByValue, loop::ClipByValue);
REGISTER_POINTWISE_LOWER(Div, loop::Div);
REGISTER_POINTWISE_LOWER(Equal, loop::Eq);
REGISTER_POINTWISE_LOWER(Erf, loop::Erf);
REGISTER_POINTWISE_LOWER(Exp, loop::Exp);
REGISTER_POINTWISE_LOWER(GreaterEqual, loop::Ge);
REGISTER_POINTWISE_LOWER(Greater, loop::Gt);
REGISTER_POINTWISE_LOWER(Less, loop::Lt);
REGISTER_POINTWISE_LOWER(IsNan, loop::IsNan);
REGISTER_POINTWISE_LOWER(LessEqual, loop::Le);
REGISTER_POINTWISE_LOWER(Ln, loop::Ln);
REGISTER_POINTWISE_LOWER(LogicalAnd, loop::LogicalAnd);
REGISTER_POINTWISE_LOWER(LogicalOr, loop::LogicalOr);
REGISTER_POINTWISE_LOWER(LogicalNot, loop::LogicalNot);
REGISTER_POINTWISE_LOWER(Maximum, loop::Maximum);
REGISTER_POINTWISE_LOWER(Minimum, loop::Minimum);
REGISTER_POINTWISE_LOWER(Mul, loop::Mul);
REGISTER_POINTWISE_LOWER(NotEqual, loop::Ne);
REGISTER_POINTWISE_LOWER(Neg, loop::Neg);
REGISTER_POINTWISE_LOWER(Pow, loop::Pow);
REGISTER_POINTWISE_LOWER(RealDiv, loop::TrueDiv);
REGISTER_POINTWISE_LOWER(Reciprocal, loop::Reciprocal);
REGISTER_POINTWISE_LOWER(Relu, loop::Relu);
REGISTER_POINTWISE_LOWER(Rsqrt, loop::Rsqrt);
REGISTER_POINTWISE_LOWER(Sigmoid, loop::Sigmoid);
REGISTER_POINTWISE_LOWER(Sign, loop::Sign);
REGISTER_POINTWISE_LOWER(Sqrt, loop::Sqrt);
REGISTER_POINTWISE_LOWER(Sub, loop::Sub);
REGISTER_POINTWISE_LOWER(Tanh, loop::Tanh);
REGISTER_POINTWISE_LOWER(SelectV2, loop::Where);
REGISTER_POINTWISE_LOWER(FloorDiv, loop::FloorDiv);
REGISTER_POINTWISE_LOWER(Gelu, loop::Gelu);

REGISTER_REDUCTION_LOWER(ReduceSum, loop::ReduceType::SUM);
REGISTER_REDUCTION_LOWER(ReduceSumD, loop::ReduceType::SUM);
REGISTER_REDUCTION_LOWER(ReduceMean, loop::ReduceType::MEAN);
REGISTER_REDUCTION_LOWER(ReduceMeanD, loop::ReduceType::MEAN);
REGISTER_REDUCTION_LOWER(ReduceMax, loop::ReduceType::MAX);
REGISTER_REDUCTION_LOWER(ReduceMaxD, loop::ReduceType::MAX);
REGISTER_REDUCTION_LOWER(ReduceMin, loop::ReduceType::MIN);
REGISTER_REDUCTION_LOWER(ReduceMinD, loop::ReduceType::MIN);
REGISTER_REDUCTION_LOWER(ReduceProd, loop::ReduceType::PROD);
REGISTER_REDUCTION_LOWER(ReduceProdD, loop::ReduceType::PROD);

REGISTER_LOWERING_WITH_EXISTED(Concat, LowerConcat);
REGISTER_LOWERING_WITH_EXISTED(ConcatD, LowerConcat);
REGISTER_LOWERING_WITH_EXISTED(ConcatV2, LowerConcat);
REGISTER_LOWERING_WITH_EXISTED(ConcatV2D, LowerConcat);

REGISTER_LOWERING_WITH_EXISTED(GatherV2, LowerGather);
REGISTER_LOWERING_WITH_EXISTED(Gather, LowerGather);

REGISTER_LOWERING_WITH_EXISTED(Tile, LowerTile);
REGISTER_LOWERING_WITH_EXISTED(TileD, LowerTile);

REGISTER_LOWERING_WITH_EXISTED(Slice, LowerSlice);
REGISTER_LOWERING_WITH_EXISTED(SliceD, LowerSlice);
REGISTER_LOWERING_WITH_EXISTED(StridedSlice, LowerStridedSlice);
REGISTER_LOWERING_WITH_EXISTED(StridedSliceD, LowerStridedSlice);
REGISTER_LOWERING_WITH_EXISTED(Split, LowerSplit);
REGISTER_LOWERING_WITH_EXISTED(SplitD, LowerSplit);
REGISTER_LOWERING_WITH_EXISTED(Transpose, LowerTranspose);
REGISTER_LOWERING_WITH_EXISTED(TransposeD, LowerTranspose);

REGISTER_LOWERING(BiasAdd) {
  std::vector<Expression> dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  std::string data_format;
  GE_ASSERT(AttrUtils::GetStr(node->GetOpDesc(), "data_format", data_format));

  int32_t offset = -1;
  if (data_format == "NHWC") {
    offset = dims.size() - 1;
  } else if (data_format == "NCHW") {
    offset = dims.size() - 3;
  } else {
    GELOGI("biasAdd data format can only be NHWC or NCHW.");
    return GRAPH_FAILED;
  }

  std::vector<loop::BroadcastOp::DimKind> status;
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status[offset] = loop::BroadcastOp::DimKind::NORMAL;
  std::vector<loop::LoopVar> vars = {loop::Load(node->GetInDataAnchor(0)),
                                     loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), status)};
  auto out_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_anchor);
  (void)loop::Store(out_anchor, loop::Add(vars));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ZerosLike) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);

  loop::LoopVar scalar_var = loop::Scalar("0", dtype);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  (void)loop::Store(node->GetOutDataAnchor(0), loop::Broadcast(scalar_var, status));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(SigmoidGrad) {
  auto x = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(x);
  auto y = node->GetInDataAnchor(1);
  GE_ASSERT_NOTNULL(y);
  auto mul_x = loop::Mul(loop::Load(x), loop::Load(x));
  auto sub_x = loop::Sub(loop::Load(x), mul_x);
  loop::Store(node->GetOutDataAnchor(0), loop::Mul(sub_x, loop::Load(y)));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Fill) {
  std::vector<loop::Index> indices;
  std::vector<Expression> src_dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto src = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_WARN_ASSERT(loop::GetBufferShape(src, src_dims) == GRAPH_SUCCESS);
  indices.emplace_back(src_dims);

  std::vector<Expression> dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(node->GetOutDataAnchor(0), dims));
  indices.emplace_back(dims);
  loop::Index broadcast;
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcast));
  (void)loop::Store(node->GetOutDataAnchor(0),
                    loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), src_dims, broadcast));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(AddN) {
  loop::Index broadcasted;
  std::vector<loop::Index> indices;
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    auto src = in_anchor->GetPeerOutAnchor();
    GE_WARN_ASSERT(src != nullptr);
    auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    auto sym_attr = desc->GetAttrsGroup<SymbolicDescAttr>();
    GE_WARN_ASSERT(sym_attr != nullptr, "No symbolic desc attr for node %s", node->GetName().c_str());
    indices.emplace_back(sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims());
  }
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));

  auto sum = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices[0], broadcasted);
  for (size_t i = 1U; i < node->GetAllInDataAnchorsSize(); i++) {
    sum = loop::Add(
        sum, loop::Broadcast(loop::Load(node->GetInDataAnchor(static_cast<int32_t>(i))), indices[i], broadcasted));
  }
  loop::Store(node->GetOutDataAnchor(0), sum);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Square) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  loop::Store(node->GetOutDataAnchor(0), loop::Mul(x, x));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(SquaredDifference) {
  auto kernel = [](const std::vector<loop::LoopVar> &vars) -> loop::LoopVar {
    auto sub = loop::Sub(vars[0], vars[1]);
    return loop::Mul(sub, sub);
  };
  return LowerPointwise(node, kernel);
}

REGISTER_LOWERING(Cast) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  int32_t data_type = 0;
  GE_ASSERT_TRUE(ge::AttrUtils::GetInt(node->GetOpDesc(), "dst_type", data_type));
  GE_WARN_ASSERT(static_cast<ge::DataType>(data_type) != ge::DT_BOOL,
                 "Skip lowering node %s %s as dst type no support bool.", node->GetName().c_str(), node->GetNamePtr());
  loop::Store(node->GetOutDataAnchor(0), loop::Cast(x, static_cast<ge::DataType>(data_type)));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(BatchMatMulV2) {
  const auto x_anchor = node->GetInDataAnchor(0);
  const auto y_anchor = node->GetInDataAnchor(1);
  GE_ASSERT_NOTNULL(x_anchor);
  GE_ASSERT_NOTNULL(y_anchor);
  std::vector<ge::Expression> x_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(x_anchor, x_dims));
  GE_WARN_ASSERT(x_dims.size() == 3, "BatchMatMulV2 input x must be 3D");
  std::vector<ge::Expression> y_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(y_anchor, y_dims));
  GE_WARN_ASSERT(y_dims.size() == 3, "BatchMatMulV2 input y must be 3D");
  GE_WARN_ASSERT(node->GetInDataNodesAndAnchors().size() == 2U, "Skip vectorize BatchMatMulV2 as has optional inputs");

  bool transpose_a = false;
  bool transpose_b = false;
  (void)AttrUtils::GetBool(node->GetOpDesc(), "adj_x1", transpose_a);
  (void)AttrUtils::GetBool(node->GetOpDesc(), "adj_x2", transpose_b);
  GE_WARN_ASSERT(!transpose_a, "Skip vectorize BatchMatMulV2 as input x1 transposed");
  int32_t offset = 0;
  (void)AttrUtils::GetInt(node->GetOpDesc(), "offset_x", offset);
  GE_WARN_ASSERT(offset == 0, "Skip vectorize BatchMatMulV2 as offset %d not 0", offset);
  y_dims = transpose_b ? std::vector<ge::Expression>{y_dims[0], y_dims[2], y_dims[1]} : y_dims;
  const auto &batch_size = x_dims[0];
  const auto &m_size = x_dims[1];
  const auto &k_size = y_dims[1];
  const auto &n_size = y_dims[2];
  GE_WARN_ASSERT(n_size == Symbol(1), "Skip vectorize BatchMatMulV2 as n %s is not 1", n_size.Str().get());
  int64_t const_k = 0U;
  GE_WARN_ASSERT(k_size.GetConstValue(const_k), "Skip vectorize BatchMatMulV2 as k %s not const", k_size.Str().get());
  const int64_t max_k = AutoFuseConfig::LoweringConfig().max_k_for_vectorize_mm;
  GE_WARN_ASSERT(const_k <= max_k, "Skip vectorize BatchMatMulV2 as k %ld > %ld", const_k, max_k);

  // [BS, M, K] * [BS, K, 1] -> [BS, M, 1]
  auto x = loop::Load(x_anchor);
  auto y = loop::Load(y_anchor);
  y = transpose_b ? y : loop::Permute(y, {0, 2, 1});  // [BS, K, 1] -> [BS, 1, K]
  // [BS, 1, K] -> [BS, M, K]
  y = loop::Broadcast(y, {batch_size, Symbol(1), k_size}, {batch_size, m_size, k_size});
  const auto z = loop::Mul(x, y);  // [BS, M, K] * [BS, M, K] -> [BS, M, K]
  if (k_size == Symbol(1)) {
    loop::Store(node->GetOutDataAnchor(0), z);
    return GRAPH_SUCCESS;
  }
  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), z, {batch_size, m_size, k_size},
                       {2});  // [BS, M, K] -> [BS, M, 1]
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(BiasAddGrad) {
  std::vector<Expression> dims;
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  std::string data_format;
  GE_ASSERT(AttrUtils::GetStr(node->GetOpDesc(), "data_format", data_format));
  size_t offset = 0U;
  if (data_format == "NCHW") {
    GE_ASSERT(dims.size() >= 3U);
    offset = dims.size() - 3U;
  } else if (data_format == "NHWC") {
    GE_ASSERT(!dims.empty());
    offset = dims.size() - 1U;
  } else {
    GELOGI("BiasAddGrad data format can only be NHWC or NCHW.");
    return GRAPH_FAILED;
  }
  std::vector<size_t> reduced_axis;
  for (size_t i = 0U; i < dims.size(); i++) {
    if (i != offset) {
      reduced_axis.emplace_back(i);
    }
  }
  auto x = loop::Load(node->GetInDataAnchor(0));
  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), x, dims, reduced_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(BroadcastTo) {
  std::vector<loop::Index> indices;
  const auto x_anchor = node->GetInDataAnchor(0);
  const auto shape_anchor = node->GetInDataAnchor(1);
  GE_ASSERT_NOTNULL(x_anchor);
  GE_ASSERT_NOTNULL(shape_anchor);
  auto x = loop::Load(x_anchor);
  auto shape = loop::Load(shape_anchor);
  std::vector<ge::Expression> x_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(node->GetInDataAnchor(0), x_dims));
  indices.emplace_back(x_dims);

  std::vector<Expression> output_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(node->GetOutDataAnchor(0), output_dims));
  indices.emplace_back(output_dims);

  loop::Index broadcast;
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcast));
  loop::Store(node->GetOutDataAnchor(0), loop::Broadcast(x, x_dims, broadcast));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ConfusionSoftmaxGrad) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto grad = loop::Load(node->GetInDataAnchor(0));
  auto x = loop::Load(node->GetInDataAnchor(1));

  // 计算Softmax输出
  auto exp_x = loop::Exp(x);
  std::vector<ge::Expression> x_dims;
  auto x_src = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(x_src);
  GE_ASSERT_NOTNULL(x_src->GetOwnerNode());
  GE_ASSERT_NOTNULL(x_src->GetOwnerNode()->GetOpDesc());
  auto x_desc = x_src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(x_src->GetIdx());
  GE_ASSERT_NOTNULL(x_desc);
  GE_WARN_ASSERT(loop::GetBufferShape(x_src, x_dims) == GRAPH_SUCCESS);
  int64_t offset = static_cast<int64_t>(x_dims.size()) - 1;
  auto sum_exp_x = loop::ReduceThenBroadcast(loop::ReduceType::SUM, exp_x, offset);
  auto y = loop::Div(exp_x, sum_exp_x);

  // 计算Softmax梯度
  auto y_square = loop::Mul(y, y);
  auto softmax_grad = loop::Mul(grad, loop::Sub(y, y_square));

  loop::Store(node->GetOutDataAnchor(0), softmax_grad);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(LayerNormBetaGammaBackpropV2) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto dy = loop::Load(node->GetInDataAnchor(0));
  auto res_for_gamma = loop::Load(node->GetInDataAnchor(1));
  auto mul = loop::Mul(dy, res_for_gamma);
  std::vector<loop::Index> indices;
  std::vector<ge::Expression> dy_dims;
  std::vector<ge::Expression> res_for_gamma_dims;
  auto src_dy = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_dy);
  GE_WARN_ASSERT(loop::GetBufferShape(src_dy, dy_dims) == GRAPH_SUCCESS);
  auto src_res_for_gamma = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_res_for_gamma);
  GE_WARN_ASSERT(loop::GetBufferShape(src_res_for_gamma, res_for_gamma_dims) == GRAPH_SUCCESS);
  indices.emplace_back(dy_dims);
  indices.emplace_back(res_for_gamma_dims);
  loop::Index mul_shape;
  Broadcast(indices, mul_shape);

  // dy_shape compare with output_shape for get the reduce_axis. dy_shape [s0, s1, s2]  output_shape[s0, s1]
  // reduce_axis[2]
  std::vector<size_t> reduce_axis;
  std::vector<Expression> output_dims;
  vector<int64_t> shape_gamma;
  AttrUtils::GetListInt(node->GetOpDesc(), "shape_gamma", shape_gamma);
  auto it = find(shape_gamma.begin(), shape_gamma.end(), -1);
  if (it == shape_gamma.end()) {
    for (size_t i = 0; i < shape_gamma.size(); i++) {
      reduce_axis.emplace_back(i);
    }
  } else {
    for (size_t i = 0; i < shape_gamma.size(); i++) {
      if (shape_gamma[i] == -1) {
        reduce_axis.emplace_back(i);
      }
    }
  }

  auto pd_gamma = loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), mul, mul_shape, reduce_axis);
  auto pd_beta = loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(1), dy, dy_dims, reduce_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ReluGrad) {
  auto gradients = loop::Load(node->GetInDataAnchor(0));
  auto features = loop::Load(node->GetInDataAnchor(1));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  auto zero = loop::Scalar("0", dtype);
  zero = loop::Broadcast(zero, status);
  auto one = loop::Scalar("1", dtype);
  one = loop::Broadcast(one, status);
  auto features_gt = loop::Gt(features, zero);
  auto mask = loop::Where(features_gt, one, zero);
  loop::Store(node->GetOutDataAnchor(0), loop::Mul(gradients, mask));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(RsqrtGrad) {
  auto y = loop::Load(node->GetInDataAnchor(0));
  auto dy = loop::Load(node->GetInDataAnchor(1));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);

  auto scalar_num = loop::Scalar("-0.5", DT_FLOAT);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  scalar_num = loop::Broadcast(scalar_num, status);
  auto z = loop::Mul(scalar_num, loop::Mul(dy, loop::Mul(y, loop::Mul(y, y))));
  loop::Store(node->GetOutDataAnchor(0), z);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Muls) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_WARN_ASSERT(desc != nullptr);
  auto dtype = desc->GetDataType();

  float32_t value = 0;
  GE_WARN_ASSERT(AttrUtils::GetFloat(node->GetOpDesc(), "value", value));

  std::ostringstream oss;
  oss.precision(7);            // 设置小数点后位数
  oss << std::fixed << value;  // 固定小数格式
  std::string slope_str = oss.str();
  auto scalar_value = loop::Scalar(slope_str, dtype);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  scalar_value = loop::Broadcast(scalar_value, status);

  loop::Store(node->GetOutDataAnchor(0), loop::Mul(x, scalar_value));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(IsFinite) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  loop::Store(node->GetOutDataAnchor(0), loop::IsFinite(x));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(SquareSumV1) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto x_anchor = loop::Load(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  std::vector<int64_t> axis;
  GE_ASSERT(AttrUtils::GetListInt(node->GetOpDesc(), "axis", axis));

  auto pow = loop::Mul(x_anchor, x_anchor);
  std::vector<ge::Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  int32_t dim_num = dims.size();
  std::vector<size_t> reduce_axis;

  for (size_t i = 0; i < axis.size(); i++) {
    int64_t dim = axis[i] < 0 ? static_cast<int64_t>(dim_num) + axis[i] : axis[i];
    reduce_axis.emplace_back(static_cast<size_t>(dim));
  }

  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), pow, dims, reduce_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Unsqueeze) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  std::vector<int64_t> vec_axes;
  GE_ASSERT_TRUE(AttrUtils::GetListInt(node->GetOpDesc(), "axes", vec_axes));
  for (const auto vec_axe : vec_axes) {
    x = loop::Unsqueeze(x, vec_axe);
  }
  loop::Store(node->GetOutDataAnchor(0), x);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Squeeze) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  std::vector<int64_t> vec_axes;
  GE_ASSERT_TRUE(AttrUtils::GetListInt(node->GetOpDesc(), "axis", vec_axes));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  std::vector<ge::Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  if (vec_axes.empty()) {
    for (size_t i = 0UL; i < dims.size(); i++) {
      if (Symbol(1) == dims[i]) {
        vec_axes.emplace_back(i);
      }
    }
  }
  for (auto &vec_axe : vec_axes) {
    if (vec_axe < 0) {
      vec_axe += static_cast<int64_t>(dims.size());
      GE_WARN_ASSERT(vec_axe >= 0 && static_cast<size_t>(vec_axe) < dims.size(),
                     "Squeeze axis %ld must >= 0 and within rank %zu", vec_axe, dims.size());
    }
  }
  sort(vec_axes.begin(), vec_axes.end());
  for (size_t i = 0; i < vec_axes.size(); i++) {
    x = loop::Squeeze(x, vec_axes[i] - static_cast<int64_t>(i));
  }
  loop::Store(node->GetOutDataAnchor(0), x);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(DivNoNan) {
  auto x1 = loop::Load(node->GetInDataAnchor(0));
  auto x2 = loop::Load(node->GetInDataAnchor(1));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto src = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  loop::LoopVar scalar_var = loop::Scalar("0", dtype);
  vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  auto scalar_zero = loop::Broadcast(scalar_var, status);
  auto is_zero = loop::Eq(x2, scalar_zero);
  auto div_result = loop::Div(x1, x2);
  auto result = loop::Where(is_zero, scalar_zero, div_result);
  loop::Store(node->GetOutDataAnchor(0), result);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(LeakyRelu) {
  float32_t negative_slope = 0.0;
  GE_ASSERT_TRUE(ge::AttrUtils::GetFloat(node->GetOpDesc(), "negative_slope", negative_slope));
  auto x = loop::Load(node->GetInDataAnchor(0));
  auto leakyrelu = loop::LeakyRelu(x, negative_slope);
  loop::Store(node->GetOutDataAnchor(0), leakyrelu);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(LeakyReluGrad) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto gradients = loop::Load(node->GetInDataAnchor(0));
  auto features = loop::Load(node->GetInDataAnchor(1));

  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);

  float32_t negative_slope = 0.0;
  GE_ASSERT_TRUE(ge::AttrUtils::GetFloat(node->GetOpDesc(), "negative_slope", negative_slope));

  std::ostringstream oss;
  oss.precision(7);                     // 设置小数点后位数
  oss << std::fixed << negative_slope;  // 固定小数格式
  std::string slope_str = oss.str();

  loop::LoopVar scalar_slopevar = loop::Scalar(slope_str, dtype);
  loop::LoopVar scalar_zerovar = loop::Scalar("0", dtype);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  auto scalar_broslope = loop::Broadcast(scalar_slopevar, status);

  auto mask_pos = loop::Gt(features, scalar_zerovar);
  auto mask_neg = loop::Le(features, scalar_zerovar);
  auto mask_pos_float = loop::Cast(mask_pos, dtype);
  auto mask_neg_float = loop::Cast(mask_neg, dtype);
  auto grad_pos = loop::Mul(gradients, mask_pos_float);
  auto grad_neg = loop::Mul(loop::Mul(gradients, mask_neg_float), scalar_broslope);
  auto result = loop::Add(grad_pos, grad_neg);
  loop::Store(node->GetOutDataAnchor(0), result);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Log) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  float base = -1.0f;
  float scale = 1.0f;
  float shift = 0.0f;
  constexpr double epsilon = 1e-8;
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "base", base);
  GE_ASSERT(base > 0 || std::abs(base - (-1.0)) < epsilon, "Log base should be greater than 0");
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "scale", scale);
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "shift", shift);
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);

  std::ostringstream oss1;
  oss1.precision(7);
  oss1 << std::fixed << scale;
  std::string scale_str = oss1.str();
  std::ostringstream oss2;
  oss2.precision(7);
  oss2 << std::fixed << shift;
  std::string shift_str = oss2.str();
  auto scalar_scale = loop::Scalar(scale_str, dtype);
  auto scalar_shift = loop::Scalar(shift_str, dtype);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);

  scalar_scale = loop::Broadcast(scalar_scale, status);
  scalar_shift = loop::Broadcast(scalar_shift, status);
  auto log = loop::Ln(loop::Add(loop::Mul(scalar_scale, x), scalar_shift));
  if (std::abs(base - (-1.0)) > epsilon) {
    std::ostringstream oss3;
    oss3.precision(7);
    oss3 << std::fixed << base;
    std::string base_str = oss3.str();
    auto scalar_base = loop::Broadcast(loop::Scalar(base_str, dtype), status);
    log = loop::Div(log, loop::Ln(scalar_base));
  }
  loop::Store(node->GetOutDataAnchor(0), log);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Log1p) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  loop::LoopVar scalar_var = loop::Scalar("1", dtype);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);

  auto x = loop::Load(node->GetInDataAnchor(0));
  auto one = loop::Broadcast(scalar_var, status);
  auto x1p = loop::Add(x, one);
  loop::Store(node->GetOutDataAnchor(0), loop::Ln(x1p));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Pack) {
  constexpr uint32_t kMaxInputForPackTailDim = 16;
  const auto &op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  int64_t axis = 0;
  GE_ASSERT_TRUE(AttrUtils::GetInt(op_desc, "axis", axis), "Failed to get attr axis");
  vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(node->GetInDataAnchor(0), dims) == GRAPH_SUCCESS);
  const auto dim_num = static_cast<int64_t>(dims.size());
  // 1. dim_num = 0, 实际为首轴concat，支持
  // 2. 非尾轴concat，支持
  // 3. 尾轴concat，输入个数<=kMaxInputForPackTailDim可以走优化后的kernel，支持，大于则不支持
  GE_WARN_ASSERT((dim_num == 0) ||
      ((axis != -1) && (axis < dim_num)) ||
      (node->GetAllInDataAnchorsSize() <= kMaxInputForPackTailDim),
                 "%s pack on the last axis and num_inputs(%u) > %u is not supported yet, input_shape = %s, axis = %ld",
                 node->GetNamePtr(), node->GetAllInDataAnchorsSize(), kMaxInputForPackTailDim,
                 op_desc->GetInputDesc(0U).GetShape().ToString().c_str(), axis);
  std::vector<InDataAnchorPtr> inputs;
  for (const auto &in_anchor : node->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(in_anchor);
    inputs.emplace_back(in_anchor);
  }
  loop::StorePack(node->GetOutDataAnchor(0), inputs, axis);
  return GRAPH_SUCCESS;
}

bool CheckAndGetDims(const vector<Expression> &long_dims, const vector<Expression> &short_dims, vector<int64_t> &dims) {
  vector<bool> is_exist(long_dims.size(), false);
  size_t dims_idx = 0U;
  for (const auto &short_dim : short_dims) {
    bool is_find = false;
    string longdim_str;
    for (size_t i = dims_idx; i < long_dims.size(); i++) {
      longdim_str += " " + SymbolicUtils::ToString(long_dims[i]);
      if (long_dims[i] == short_dim && !is_exist[i]) {
        is_find = true;
        is_exist[i] = true;
        dims_idx = i;
        break;
      }
    }
    GE_WARN_ASSERT(is_find,
        "There are some axes in the short axis that do not exist in the long axis, short axes: %s, long dims: %s",
        SymbolicUtils::ToString(short_dim).c_str(), longdim_str.c_str());
  }

  for (size_t i = 0U; i < is_exist.size(); i++) {
    if (!is_exist[i] && long_dims[i] != Symbol(1)) {
      GELOGW("Axes that do not exist must be 1, Long axes: %zu, not equal than 1", i);
      return false;
    }
    if (!is_exist[i]) {
      dims.push_back(static_cast<int64_t>(i));
    }
  }
  return !dims.empty();
}

REGISTER_LOWERING(Reshape) {
  // Reshape只做attr为默认参数，且不进行轴转换，能进行unsqueeze/squeeze的情况。[3,4]->[1,3,4]/[2,1,3]->[2,3]
  const auto &op_desc = node->GetOpDesc();
  int64_t axis = 0;
  int64_t num_axes = -1L;
  GE_WARN_ASSERT(AttrUtils::GetInt(op_desc, "axis", axis), "Failed to get attr axis");
  GE_WARN_ASSERT(AttrUtils::GetInt(op_desc, "num_axes", num_axes), "Failed to get attr num_axes");
  GE_WARN_ASSERT(axis == 0 && num_axes == -1L, "Attr axis must be 0 and num_axes must be -1");
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  std::vector<Expression> output_dims;
  GE_WARN_ASSERT_GRAPH_SUCCESS(loop::GetBufferShape(node->GetOutDataAnchor(0), output_dims));
  auto x = loop::Load(node->GetInDataAnchor(0));
  vector<int64_t> dims_new;
  GE_WARN_ASSERT(dims.size() != output_dims.size(), "Input dims size equal than output dims");
  if (dims.size() > output_dims.size()) {
    GE_WARN_ASSERT(CheckAndGetDims(dims, output_dims, dims_new), "Reshape CheckAndGetDims failed");
    for (size_t i = 0; i < dims_new.size(); i++) {
      // -i为后续减轴，index维度有变化需要更新
      x = loop::Squeeze(x, dims_new[i] - static_cast<int64_t>(i));
    }
  } else {
    GE_WARN_ASSERT(CheckAndGetDims(output_dims, dims, dims_new), "Reshape CheckAndGetDims failed");
    for (const auto &new_dim : dims_new) {
      x = loop::Unsqueeze(x, new_dim);
    }
  }
  loop::Store(node->GetOutDataAnchor(0), x);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ExpandDims) {
  auto x = loop::Load(node->GetInDataAnchor(0));
  const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
  ge::Tensor axis_tensor;
  GE_WARN_ASSERT(op.GetInputConstData("axis", axis_tensor) == ge::SUCCESS,
                 "Force skip lowering node %s %s as dynamic axes", node->GetNamePtr(), node->GetTypePtr());

  int64_t dim = 0;
  const std::vector<int64_t> dims = axis_tensor.GetTensorDesc().GetShape().GetDims();
  GE_WARN_ASSERT(dims.size() <= 1U, "ExpandDims axis must be a scalar or vector");
  const int64_t num_axes = dims.empty() ? 1 : dims[0];
  GE_WARN_ASSERT(num_axes > 0, "Number of axes must be positive");
  GE_WARN_ASSERT(axis_tensor.GetData() != nullptr);
  ge::DataType tensor_dtype = axis_tensor.GetTensorDesc().GetDataType();
  for (int64_t i = 0; i < num_axes; i++) {
    if (tensor_dtype == ge::DT_INT32) {
      int32_t axis = *reinterpret_cast<const int32_t *>(axis_tensor.GetData() + i * sizeof(int32_t));
      dim = static_cast<int64_t>(axis);
    } else if (tensor_dtype == ge::DT_INT64) {
      dim = *reinterpret_cast<const int64_t *>(axis_tensor.GetData() + i * sizeof(int64_t));
    } else {
      GE_WARN_ASSERT(false, "ExpandDims must be int32 or int64");
    }
  }

  x = loop::Unsqueeze(x, dim);
  loop::Store(node->GetOutDataAnchor(0), x);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Select) {
  // 如果cond shape 只有一维且和input0的shape[0]相同时，先进行unsqueeze再和其他输入进行broadcast
  loop::Index broadcasted;
  std::vector<loop::Index> indices;

  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(2));
  auto cond = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  auto input0 = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  auto input1 = node->GetInDataAnchor(2)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(cond);
  GE_ASSERT_NOTNULL(input0);
  GE_ASSERT_NOTNULL(input1);
  auto cond_desc = cond->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(cond->GetIdx());
  auto input0_desc = input0->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(input0->GetIdx());
  auto input1_desc = input1->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(input1->GetIdx());
  GE_ASSERT_NOTNULL(cond_desc);
  GE_ASSERT_NOTNULL(input0_desc);
  GE_ASSERT_NOTNULL(input1_desc);
  std::vector<Expression> cond_dims;
  std::vector<Expression> input0_dims;
  std::vector<Expression> input1_dims;
  GE_WARN_ASSERT(loop::GetBufferShape(cond, cond_dims) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(input0, input0_dims) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(input1, input1_dims) == GRAPH_SUCCESS);

  auto cond_tensor = loop::Load(node->GetInDataAnchor(0));
  if (cond_dims.size() == 1 && input0_dims.size() > 1 && cond_dims[0] == input0_dims[0]) {
    for (size_t i = cond_dims.size(); i < input0_dims.size(); i++) {
      cond_tensor = loop::Unsqueeze(cond_tensor, static_cast<int64_t>(i));
      cond_dims.emplace_back(Symbol(1));
    }
  }
  indices.emplace_back(cond_dims);
  indices.emplace_back(input0_dims);
  indices.emplace_back(input1_dims);

  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));
  constexpr size_t input1_idx = 2U;
  auto cond_var = loop::Broadcast(cond_tensor, indices[0], broadcasted);
  auto input1_var = loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), indices[1], broadcasted);
  auto input2_var = loop::Broadcast(loop::Load(node->GetInDataAnchor(input1_idx)), indices[input1_idx], broadcasted);
  loop::Store(node->GetOutDataAnchor(0), loop::Where(cond_var, input1_var, input2_var));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ApplyAdagradD) {
  loop::Index broadcasted_var;
  std::vector<loop::Index> indices_var;
  vector<InDataAnchorPtr> indata_anchors_var;
  GE_WARN_ASSERT(node->GetAllInDataAnchorsSize() == 4U);
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    indata_anchors_var.emplace_back(in_anchor);
  }

  GE_WARN_ASSERT_GRAPH_SUCCESS(BroadCastByInDataAnchors(indata_anchors_var, indices_var, broadcasted_var));
   auto accum = loop::Load(node->GetInDataAnchor(1));
  auto grad = loop::Load(node->GetInDataAnchor(3));
  bool update_slots = false;
  (void)AttrUtils::GetBool(node->GetOpDesc(), "update_slots", update_slots);
  if (update_slots) {
    loop::Index broadcasted_accum;
    std::vector<loop::Index> indices_accum;
    vector<InDataAnchorPtr> indata_anchors_accum;
    indata_anchors_accum.emplace_back(node->GetInDataAnchor(1));
    indata_anchors_accum.emplace_back(node->GetInDataAnchor(3));
    GE_WARN_ASSERT_GRAPH_SUCCESS(BroadCastByInDataAnchors(indata_anchors_accum, indices_accum, broadcasted_accum));
    accum = loop::Add(loop::Broadcast(accum, indices_accum[0], broadcasted_accum),
                      loop::Broadcast(loop::Mul(grad, grad), indices_accum[1], broadcasted_accum));
    loop::Store(node->GetOutDataAnchor(1), accum);
    accum = loop::Broadcast(accum, broadcasted_accum, broadcasted_var);
  } else {
    loop::Store(node->GetOutDataAnchor(1), accum);
    accum = loop::Broadcast(accum, indices_var[1], broadcasted_var);
  }
  auto var = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices_var[0], broadcasted_var);
  auto lr = loop::Broadcast(loop::Load(node->GetInDataAnchor(2)), indices_var[2], broadcasted_var);
  auto update_step = loop::Mul(loop::Mul(lr, loop::Broadcast(grad, indices_var[3], broadcasted_var)), loop::Rsqrt(accum));
  var = loop::Sub(var, update_step);
  loop::Store(node->GetOutDataAnchor(0), var);
  return GRAPH_SUCCESS;
}

graphStatus CalculateApplyAdamDScalarStr(const NodePtr &node, string &sub_beta1, string &sub_beta2, string &lr_str) {
  const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
  ge::Tensor beta1_power, beta2_power, beta1, beta2, lr;
  GE_WARN_ASSERT(op.GetInputConstData("beta1_power", beta1_power) == ge::SUCCESS,
                 "Skip lowering node %s %s as failed to get tensor", node->GetNamePtr(), node->GetTypePtr());
  GE_WARN_ASSERT(op.GetInputConstData("beta2_power", beta2_power) == ge::SUCCESS,
                 "Skip lowering node %s %s as failed to get tensor", node->GetNamePtr(), node->GetTypePtr());
  GE_WARN_ASSERT(op.GetInputConstData("beta1", beta1) == ge::SUCCESS,
                 "Skip lowering node %s %s as failed to get tensor", node->GetNamePtr(), node->GetTypePtr());
  GE_WARN_ASSERT(op.GetInputConstData("beta2", beta2) == ge::SUCCESS,
                 "Skip lowering node %s %s as failed to get tensor", node->GetNamePtr(), node->GetTypePtr());
  GE_WARN_ASSERT(op.GetInputConstData("lr", lr) == ge::SUCCESS, "Skip lowering node %s %s as failed to get tensor",
                 node->GetNamePtr(), node->GetTypePtr());

  vector<ge::Tensor> inputs_sub1 = {beta1};
  vector<ge::Tensor> inputs_sub2 = {beta2};
  vector<ge::Tensor> inputs_lr = {lr, beta1_power, beta2_power};
  sub_beta1 = ProcessScalarTensor(inputs_sub1, [](const vector<TensorValue> &scalar_tensors) -> string {
    return std::visit(
        [](auto &&beta1) -> string {
          using tensor_type = std::decay_t<decltype(beta1)>;
          tensor_type result = static_cast<tensor_type>(1) - beta1;
          return std::to_string(result);
        },
        scalar_tensors[0]);
  });
  sub_beta2 = ProcessScalarTensor(inputs_sub2, [](const vector<TensorValue> &scalar_tensors) -> string {
    return std::visit(
        [](auto &&beta2) -> string {
          using tensor_type = std::decay_t<decltype(beta2)>;
          tensor_type result = static_cast<tensor_type>(1) - beta2;
          return std::to_string(result);
        },
        scalar_tensors[0]);
  });
  lr_str = ProcessScalarTensor(inputs_lr, [](const vector<TensorValue> &scalar_tensors) -> string {
    constexpr size_t beta2_power_idx = 2;
    return std::visit(
        [](auto &&lr, auto &&beta1_power, auto &&beta2_power) -> string {
          using tensor_type = std::decay_t<decltype(lr)>;
          if (static_cast<tensor_type>(beta1_power) - static_cast<tensor_type>(1) < 1e-7 &&
              static_cast<tensor_type>(beta1_power) - static_cast<tensor_type>(1) > -1e-7) {
            GELOGW("ApplyAdamD beta1_power must not be equal to 1");
            return "";
          }
          tensor_type result = lr * (std::sqrt(static_cast<tensor_type>(1) - beta2_power)) / (static_cast<tensor_type>(1) - beta1_power);
          return std::to_string(result);
        },
        scalar_tensors[0], scalar_tensors[1], scalar_tensors[beta2_power_idx]);
  });
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ApplyAdamD) {
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_WARN_ASSERT(src != nullptr);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_WARN_ASSERT(desc != nullptr);
  auto dtype = desc->GetDataType();
  std::vector<ge::Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  string sub_beta1_str, sub_beta2_str, lr_str;
  GE_WARN_ASSERT(CalculateApplyAdamDScalarStr(node, sub_beta1_str, sub_beta2_str, lr_str) == GRAPH_SUCCESS);;
  GE_WARN_ASSERT(!sub_beta1_str.empty() && !sub_beta2_str.empty() && !lr_str.empty());

  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  auto var =  loop::Load(node->GetInDataAnchor(0));
  auto m = loop::Load(node->GetInDataAnchor(1));
  auto v = loop::Load(node->GetInDataAnchor(2));
  auto beta1 = loop::Broadcast(loop::Load(node->GetInDataAnchor(6)), status);
  auto sub_beta1 = ScalarBroadcast2Size(sub_beta1_str, dtype, dims.size());
  auto sub_beta2 = ScalarBroadcast2Size(sub_beta2_str, dtype, dims.size());
  auto epsilon = loop::Broadcast(loop::Load(node->GetInDataAnchor(8)), status);
  auto grad = loop::Load(node->GetInDataAnchor(9));
  bool use_nesterov = false;
  (void)AttrUtils::GetBool(node->GetOpDesc(), "use_nesterov", use_nesterov);

  m = loop::Add(m, loop::Mul(sub_beta1, loop::Sub(grad, m)));
  auto lr = ScalarBroadcast2Size(lr_str, dtype, dims.size());
  v = loop::Add(v, loop::Mul(sub_beta2, loop::Sub(loop::Mul(grad, grad), v)));
  if (use_nesterov) {
    var = loop::Sub(var, loop::Mul(lr, loop::Div(loop::Add(loop::Mul(m, beta1), loop::Mul(sub_beta1, grad)), loop::Add(epsilon, loop::Sqrt(v)))));
  } else {
    var = loop::Sub(var, loop::Mul(lr, loop::Div(m, loop::Add(epsilon, loop::Sqrt(v)))));
  }

  loop::Store(node->GetOutDataAnchor(0), var);
  loop::Store(node->GetOutDataAnchor(1), m);
  loop::Store(node->GetOutDataAnchor(2), v);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ApplyGradientDescent) {
  loop::Index broadcasted;
  std::vector<loop::Index> indices;
  vector<InDataAnchorPtr> indata_anchors;
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    indata_anchors.emplace_back(in_anchor);
  }
  GE_WARN_ASSERT_GRAPH_SUCCESS(BroadCastByInDataAnchors(indata_anchors, indices, broadcasted));
  GE_WARN_ASSERT(indices.size() == 3);
  auto var = loop::Load(node->GetInDataAnchor(0));
  auto alpha = loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), indices[1], broadcasted);
  auto delta = loop::Broadcast(loop::Load(node->GetInDataAnchor(2)), indices[2], broadcasted);

  var = loop::Sub(var, loop::Mul(delta, alpha));
  loop::Store(node->GetOutDataAnchor(0), var);
  return GRAPH_SUCCESS;
}

constexpr size_t kFormatNHWCDimSize = 4U;
constexpr size_t kFormatNCHWDimMinSize = 2U;
constexpr size_t kFormatNCHWCDimIdx = 1U;
constexpr size_t kFormatNCHWDimMaxSize = 4U;
constexpr size_t kFormatNDHWCDimSize = 5U;
constexpr size_t kFormatNDC1HWC0DimSize = 6U;
constexpr size_t kFormatNCDHWDimSize = 5U;
REGISTER_LOWERING(BNTrainingReduce) {
  GE_WARN_ASSERT(node->GetInDataAnchor(0) != nullptr);
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_WARN_ASSERT(src != nullptr);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_WARN_ASSERT(desc != nullptr);
  auto format = desc->GetOriginFormat();
  std::vector<ge::Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  loop::LoopVar sum = loop::Load(node->GetInDataAnchor(0));
  loop::LoopVar square_sum = loop::Mul(sum, sum);
  std::vector<size_t> reduced_axis;
  size_t dim_num = dims.size();
  if (format == FORMAT_NHWC) {
    GE_WARN_ASSERT(dim_num == kFormatNHWCDimSize, "BNTrainingReduce Input x rank[%zu] can only support 4 when NHWC", dim_num);
    reduced_axis = {0, 1, 2}; // index of C is 3
  } else if (format == FORMAT_NCHW) {
    GE_WARN_ASSERT(dim_num >= kFormatNCHWDimMinSize && dim_num <= kFormatNCHWDimMaxSize,
          "BNTrainingReduce Input x rank[%zu] can only support 2 3 4 when NCHW", dim_num);
    for (size_t i = 0; i < dim_num; i++) { // index of C is 1
      if (i != kFormatNCHWCDimIdx) {
        reduced_axis.emplace_back(i);
      }
    }
  } else if (format == FORMAT_NDHWC) {
    GE_WARN_ASSERT(dim_num == kFormatNDHWCDimSize, "BNTrainingReduce Input x rank[%zu] can only support 5 when NDHWC", dim_num);
    reduced_axis = {0, 1, 2, 3}; // index of C is 4
  } else if (format == FORMAT_NDC1HWC0) {
    GE_WARN_ASSERT(dim_num == kFormatNDC1HWC0DimSize, "BNTrainingReduce Input x rank[%zu] can only support 6 when NDC1HWC0", dim_num);
    reduced_axis = {0, 1, 3, 4};
  } else if (format == FORMAT_NCDHW) {
    GE_WARN_ASSERT(dim_num == kFormatNCDHWDimSize, "BNTrainingReduce Input x rank[%zu] can only support 5 when NCDHW", dim_num);
    reduced_axis = {0, 2, 3, 4};
  } else {
    GELOGW("BNTrainingReduce origin_format only support NCHW, NHWC, NDHWC, NCDHW, NDC1HWC0, current origin_format %d", format);
    return GRAPH_FAILED;
  }

  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), sum, dims, reduced_axis);
  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(1), square_sum, dims, reduced_axis);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(BNTrainingUpdate) {
  GE_WARN_ASSERT(node->GetInDataAnchor(0) != nullptr);
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_WARN_ASSERT(src != nullptr && src->GetOwnerNode() != nullptr && src->GetOwnerNode()->GetOpDesc() != nullptr);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_WARN_ASSERT(desc != nullptr);
  auto format = desc->GetOriginFormat();
  auto dims = desc->GetShape().GetDims();
  GE_WARN_ASSERT(dims.size() == 4U);
  GE_WARN_ASSERT(format == FORMAT_NHWC || format == FORMAT_NCHW, "origin_format only support NHWC or NCHW");
  int64_t batch_size = (format == FORMAT_NHWC ? dims[0] * dims[1] * dims[2] : dims[0] * dims[2] * dims[3]);
  GE_WARN_ASSERT(desc->GetDataType() == DT_FLOAT, "BNTrainingUpdate lowering only support float");
  auto batch_n = ScalarBroadcast2Size(std::to_string(batch_size), DT_FLOAT, 1U);

  auto batch_mean = loop::Div(loop::Load(node->GetInDataAnchor(1)), batch_n);
  loop::Store(node->GetOutDataAnchor(3), batch_mean);
  auto square_sum = loop::Load(node->GetInDataAnchor(2));
  auto batch_variance = loop::Sub(loop::Div(square_sum, batch_n), loop::Mul(batch_mean, batch_mean));
  loop::Store(node->GetOutDataAnchor(4), batch_variance);

  float factor = 0.0f;
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "factor", factor);
  auto factor_scalar = ScalarBroadcast2Size(std::to_string(factor), DT_FLOAT, 1U);
  auto sub_scalar = ScalarBroadcast2Size(std::to_string(1.0f - factor), DT_FLOAT, 1U);
  auto mean = loop::Add(loop::Mul(batch_mean, factor_scalar), loop::Mul(loop::Load(node->GetInDataAnchor(5)), sub_scalar));
  loop::Store(node->GetOutDataAnchor(1), mean);

  float batch_var_scaler = (batch_size != 1) ? (static_cast<float>(batch_size) / (static_cast<float>(batch_size) - 1.0f)) : 0.0f;
  auto batch_var_scaler_scalar = ScalarBroadcast2Size(std::to_string(batch_var_scaler), DT_FLOAT, 1U);
  auto variance = loop::Load(node->GetInDataAnchor(6));
  variance = loop::Add(loop::Mul(loop::Mul(batch_variance, batch_var_scaler_scalar), factor_scalar), loop::Mul(variance, sub_scalar));
  loop::Store(node->GetOutDataAnchor(2), variance);

  loop::Index broadcasted;
  std::vector<loop::Index> indices;
  vector<InDataAnchorPtr> indata_anchors;
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    indata_anchors.emplace_back(in_anchor);
  }
  GE_WARN_ASSERT_GRAPH_SUCCESS(BroadCastByInDataAnchors(indata_anchors, indices, broadcasted));
  GE_ASSERT(indices.size() == 7U);
  auto x = loop::Load(node->GetInDataAnchor(0));
  auto scale = loop::Broadcast(loop::Load(node->GetInDataAnchor(3)), indices[3], broadcasted);
  auto offset = loop::Broadcast(loop::Load(node->GetInDataAnchor(4)), indices[4], broadcasted);
  batch_mean = loop::Broadcast(batch_mean, indices[1], broadcasted);
  batch_variance = loop::Broadcast(batch_variance, indices[2], broadcasted);
  float epsilon = 0;
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "epsilon", epsilon);
  auto epsilon_scalar = ScalarBroadcast2Size(std::to_string(epsilon), DT_FLOAT, indices[0].size());
  auto multiplier = loop::Div(scale, loop::Sqrt(loop::Add(batch_variance, epsilon_scalar)));
  auto y = loop::Add(loop::Mul(multiplier, x), loop::Sub(offset, loop::Mul(multiplier, batch_mean)));
  loop::Store(node->GetOutDataAnchor(0), y);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Elu) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  const auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  const auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  const auto dtype = desc->GetDataType();
  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  const auto x = loop::Load(node->GetInDataAnchor(0));
  float alpha = 1.0f;
  float scale = 1.0f;
  float input_scale = 1.0f;
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "alpha", alpha);
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "scale", scale);
  (void)AttrUtils::GetFloat(node->GetOpDesc(), "input_scale", input_scale);

  std::ostringstream oss;
  oss.precision(7);                     // 设置小数点后位数
  oss << std::fixed << alpha;  // 固定小数格式
  std::string alpha_str = oss.str();

  std::ostringstream oss1;
  oss1.precision(7);                     // 设置小数点后位数
  oss1 << std::fixed << scale;  // 固定小数格式
  std::string scale_str = oss1.str();

  std::ostringstream oss2;
  oss2.precision(7);                     // 设置小数点后位数
  oss2 << std::fixed << input_scale;  // 固定小数格式
  std::string input_scale_str = oss2.str();

  const loop::LoopVar scalar_zero_var = loop::Scalar("0", dtype);
  const loop::LoopVar scalar_one_var = loop::Scalar("1", dtype);
  const auto scalar_alpha_var = loop::Scalar(alpha_str, dtype);
  const auto scalar_scale_var = loop::Scalar(scale_str, dtype);
  const auto scalar_input_scale_var = loop::Scalar(input_scale_str, dtype);

  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  auto zero = loop::Broadcast(scalar_zero_var, status);
  auto one = loop::Broadcast(scalar_one_var, status);
  auto alpha_var = loop::Broadcast(scalar_alpha_var, status);
  auto scale_var = loop::Broadcast(scalar_scale_var, status);
  auto input_scale_var = loop::Broadcast(scalar_input_scale_var, status);

  auto negRes = loop::Sub(loop::Exp(loop::Mul(loop::Minimum(x, zero), input_scale_var)), one);
  const auto y = loop::Mul(loop::Add(loop::Mul(negRes, alpha_var), loop::Maximum(x, zero)), scale_var);
  loop::Store(node->GetOutDataAnchor(0), y);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(EluGrad) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  const auto grads = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(grads);
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  const auto activate = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(activate);
  GE_ASSERT_NOTNULL(activate->GetOwnerNode());
  GE_ASSERT_NOTNULL(activate->GetOwnerNode()->GetOpDesc());
  const auto desc = activate->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(activate->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  const auto dtype = desc->GetDataType();

  std::vector<Expression> grads_dims;
  std::vector<Expression> activate_dims;
  GE_WARN_ASSERT(loop::GetBufferShape(grads, grads_dims) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(activate, activate_dims) == GRAPH_SUCCESS);
  loop::Index broadcast;
  std::vector<loop::Index> indices;
  indices.emplace_back(grads_dims);
  indices.emplace_back(activate_dims);
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcast));
  const auto dims_size = std::max(grads_dims.size(), activate_dims.size());
  std::vector<loop::BroadcastOp::DimKind> status(dims_size, loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims_size, loop::BroadcastOp::DimKind::NEW_AXIS);
  const auto grads_var = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices[0], broadcast);
  const auto activate_var = loop::Broadcast(loop::Load( node->GetInDataAnchor(1)), indices[1], broadcast);
  const loop::LoopVar scalar_zero_var = loop::Scalar("0", dtype);
  const auto zero = loop::Broadcast(scalar_zero_var, status);

  const auto output = node->GetOutDataAnchor(0);
  loop::Store(output, loop::Where(loop::Le(activate_var, zero), loop::Mul(grads_var, activate_var), grads_var));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(Softplus) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  const auto input = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(input);
  GE_ASSERT_NOTNULL(input->GetOwnerNode());
  GE_ASSERT_NOTNULL(input->GetOwnerNode()->GetOpDesc());
  const auto desc = input->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(input->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  const auto dtype = desc->GetDataType();

  std::vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(input, dims) == GRAPH_SUCCESS);

  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  const auto x = loop::Load(node->GetInDataAnchor(0));
  const loop::LoopVar scalar_one_var = loop::Scalar("1", dtype);
  const auto one = loop::Broadcast(scalar_one_var, status);

  loop::Store(node->GetOutDataAnchor(0), loop::Ln(loop::Add(loop::Exp(x), one)));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(TanhGrad) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  const auto input_y = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  const auto input_dy = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(input_y);
  GE_ASSERT_NOTNULL(input_dy);
  GE_ASSERT_NOTNULL(input_y->GetOwnerNode());
  GE_ASSERT_NOTNULL(input_dy->GetOwnerNode());
  GE_ASSERT_NOTNULL(input_y->GetOwnerNode()->GetOpDesc());
  GE_ASSERT_NOTNULL(input_dy->GetOwnerNode()->GetOpDesc());
  const auto desc0 = input_y->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(input_y->GetIdx());
  const auto desc1 = input_dy->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(input_dy->GetIdx());
  GE_ASSERT_NOTNULL(desc0);
  GE_ASSERT_NOTNULL(desc1);
  const auto dtype0 = desc0->GetDataType();
  GE_ASSERT(dtype0 != DT_COMPLEX32 && dtype0 != DT_COMPLEX64 && dtype0 != DT_COMPLEX128);
  const auto dtype1 = desc1->GetDataType();
  GE_ASSERT(dtype1 != DT_COMPLEX32 && dtype1 != DT_COMPLEX64 && dtype1 != DT_COMPLEX128);
  GE_WARN_ASSERT(dtype0 == dtype1, "The shape of y and dy must the same.");

  std::vector<Expression> y_dims;
  std::vector<Expression> dy_dims;
  GE_WARN_ASSERT(loop::GetBufferShape(input_y, y_dims) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(input_dy, dy_dims) == GRAPH_SUCCESS);
  loop::Index broadcast;
  std::vector<loop::Index> indices;
  indices.emplace_back(y_dims);
  indices.emplace_back(dy_dims);
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcast));
  const auto y = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices[0], broadcast);
  const auto dy = loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), indices[1], broadcast);
  const auto dims_size = std::max(y_dims.size(), dy_dims.size());
  std::vector<loop::BroadcastOp::DimKind> status(dims_size, loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims_size, loop::BroadcastOp::DimKind::NEW_AXIS);

  const loop::LoopVar scalar_one_var = loop::Scalar("1", dtype0);
  const auto one = loop::Broadcast(scalar_one_var, status);

  loop::Store(node->GetOutDataAnchor(0), loop::Mul(dy, loop::Sub(one, loop::Mul(y, y))));
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(FusedMulAddN) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(2));
  auto input0 = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  auto input1 = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  auto input2 = node->GetInDataAnchor(2)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(input0);
  GE_ASSERT_NOTNULL(input1);
  GE_ASSERT_NOTNULL(input2);
  std::vector<Expression> input0_exp;
  std::vector<Expression> input1_exp;
  std::vector<Expression> input2_exp;
  GE_WARN_ASSERT(loop::GetBufferShape(input0, input0_exp) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(input1, input1_exp) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(input2, input2_exp) == GRAPH_SUCCESS);
  loop::Index broadcasted;
  std::vector<loop::Index> indices;
  indices.emplace_back(input0_exp);
  indices.emplace_back(input1_exp);
  indices.emplace_back(input2_exp);
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));
  auto x1 = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices[0], broadcasted);
  auto x2 = loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), indices[1], broadcasted);
  auto x3 = loop::Broadcast(loop::Load(node->GetInDataAnchor(2)), indices[2], broadcasted);
  auto mul_res = loop::Mul(x1, x3);
  auto add_res = loop::Add(mul_res, x2);
  loop::Store(node->GetOutDataAnchor(0), add_res);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(FloorMod) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(1));
  auto input0 = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  auto input1 = node->GetInDataAnchor(1)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(input0);
  GE_ASSERT_NOTNULL(input1);
  std::vector<Expression> input0_exp;
  std::vector<Expression> input1_exp;
  GE_WARN_ASSERT(loop::GetBufferShape(input0, input0_exp) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(loop::GetBufferShape(input1, input1_exp) == GRAPH_SUCCESS);
  loop::Index broadcasted;
  std::vector<loop::Index> indices;
  indices.emplace_back(input0_exp);
  indices.emplace_back(input1_exp);
  GE_ASSERT_GRAPH_SUCCESS(Broadcast(indices, broadcasted));
  auto x1 = loop::Broadcast(loop::Load(node->GetInDataAnchor(0)), indices[0], broadcasted);
  auto x2 = loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), indices[1], broadcasted);
  auto floor_div_res = loop::FloorDiv(x1, x2);
  auto mul_res = loop::Mul(floor_div_res, x2);
  auto sub_res = loop::Sub(x1, mul_res);
  loop::Store(node->GetOutDataAnchor(0), sub_res);
  return GRAPH_SUCCESS;
}

REGISTER_LOWERING(L2Loss) {
  GE_ASSERT_NOTNULL(node->GetInDataAnchor(0));
  auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  GE_ASSERT_NOTNULL(src->GetOwnerNode());
  GE_ASSERT_NOTNULL(src->GetOwnerNode()->GetOpDesc());
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto dtype = desc->GetDataType();
  auto x1 = loop::Load(node->GetInDataAnchor(0));
  auto square_res = loop::Mul(x1, x1);
  vector<Expression> dims;
  GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
  std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  status.resize(dims.size(), loop::BroadcastOp::DimKind::NEW_AXIS);
  loop::LoopVar scalar_value = loop::Scalar("0.5", dtype);
  auto scalar_value_brc = loop::Broadcast(scalar_value, status);
  auto mul_res = loop::Mul(square_res, scalar_value_brc);
  std::vector<size_t> reduced_axis;
  for (size_t i = 0U; i < dims.size(); i++) {
    reduced_axis.emplace_back(i);
  }
  loop::StoreReduction(loop::ReduceType::SUM, node->GetOutDataAnchor(0), mul_res, dims, reduced_axis);
  return GRAPH_SUCCESS;
}
}  // namespace ge
