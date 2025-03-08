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
#include "utils/autofuse_attrs.h"
#include "asc_overrides.h"
#include "loop_common.h"
#include "lowerings.h"

namespace ge {
REG_OP(AscBackend)
  .DYNAMIC_INPUT(inputs, TensorType::ALL())
  .DYNAMIC_OUTPUT(outputs, TensorType::ALL())
  .OP_END_FACTORY_REG(AscBackend);
namespace {
graphStatus FallbackLowering(const ge::NodePtr &node) {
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

graphStatus RealizeInputsAndLowering(const ge::NodePtr &node) {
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
  if (IsNodeHasControlEdges(node)) {  // todo: 添加对控制边处理的补充设计，当前处理策略较为简单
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
  if (kernel_box.NumLoads() == config.max_loop_loads) {
    return "num loads reach limited " + std::to_string(config.max_loop_loads);
  }
  if (kernel_box.StreamLabel().empty()) {
    return "";
  }
  for (auto &anchor : kernel_box.TargetBuffer()->GetPeerInDataAnchors()) {
    std::string stream_label;
    // todo: use metadef defined attr micro
    if (ge::AttrUtils::GetStr(anchor->GetOwnerNode()->GetOpDesc(), "_user_stream_label", stream_label) &&
        !stream_label.empty() && stream_label != kernel_box.StreamLabel()) {
      return "stream label " + kernel_box.StreamLabel() + " != " + stream_label + " of user node " +
             anchor->GetOwnerNode()->GetName();
    }
  }
  return "";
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
    if (kernel_box.IsRealized()) {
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

graphStatus MoveControlEdges(const ge::NodePtr &src, const ge::NodePtr &dst) {
  for (auto &n : src->GetInControlNodes()) {
    // never change any control or data input edge of src node
    GELOGD("Add new control edge %s->%s", loop::BufferName(n->GetOutControlAnchor()).c_str(),
           loop::BufferName(dst->GetInControlAnchor()).c_str());
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(n->GetOutControlAnchor(), dst->GetInControlAnchor()));
  }
  for (auto &n : src->GetOutControlNodes()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(src->GetOutControlAnchor()).c_str(),
           loop::BufferName(n->GetInControlAnchor()).c_str(), loop::BufferName(dst->GetOutControlAnchor()).c_str());
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(dst->GetOutControlAnchor(), n->GetInControlAnchor()));
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(src->GetOutControlAnchor(), n->GetInControlAnchor()));
  }
  return GRAPH_SUCCESS;
}

graphStatus GetUnusedInNodes(loop::KernelBox &kernel_box, const std::set<const ge::Node *> &used_in_nodes,
                             std::set<ge::NodePtr> &unused_in_nodes) {
  GELOGD("Start get unused in nodes for kernel box %s", kernel_box.Name().c_str());
  const std::vector<const ge::Node *> fused_nodes = kernel_box.GetAscendIrNodes();
  std::stack<ge::NodePtr> stack;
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

graphStatus LiftingAscBackendOp(const ge::NodePtr &node) {
  const auto asc_output = node->GetOutDataAnchor(0);
  const auto origin_output = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>()->GetOriginOutputBuffers()[0];
  for (auto &peer : asc_output->GetPeerAnchors()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(asc_output).c_str(), loop::BufferName(peer).c_str(),
           loop::BufferName(origin_output).c_str());
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(asc_output, peer->shared_from_this()));
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(origin_output->shared_from_this(), peer));
  }

  auto origin_control = origin_output->GetOwnerNode()->GetOutControlAnchor();
  auto asc_control = asc_output->GetOwnerNode()->GetOutControlAnchor();
  for (auto &peer : asc_control->GetPeerAnchors()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(asc_control).c_str(), loop::BufferName(peer).c_str(),
           loop::BufferName(origin_control).c_str());
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(asc_control, peer));
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(origin_control, peer));
  }
  return GRAPH_SUCCESS;
}

graphStatus LiftingAscBackendOps(const std::vector<ge::NodePtr> &nodes) {
  for (auto &node : nodes) {
    GE_ASSERT_GRAPH_SUCCESS(LiftingAscBackendOp(node));
  }
  return GRAPH_SUCCESS;
}

ge::OpDescPtr BuildOpDescForKernelBox(loop::KernelBox &kernel_box, std::vector<const ge::OutDataAnchor *> &origin_inputs) {
  auto *anchor = const_cast<ge::OutDataAnchor *>(kernel_box.TargetBuffer());
  GE_ASSERT_NOTNULL(anchor);
  std::string graph_name = loop::BufferName(anchor) + "_graph";
  auto asc_graph = kernel_box.Realize<loop::AscOverrides>(graph_name, true /*do cse*/);
  GE_WARN_ASSERT(asc_graph != nullptr, "Realize AscendC IR graph for kernel box %s failed", kernel_box.Name().c_str());
  origin_inputs = asc_graph->GetInputs();
  GELOGI("Realize AscendC IR graph %s for kernel box %s", graph_name.c_str(), kernel_box.DebugString().c_str());
  std::string asc_op_name = loop::BufferName(anchor) + "_asc";
  op::AscBackend asc_op(asc_op_name.c_str());
  asc_op.BreakConnect();
  asc_op.create_dynamic_input_inputs(asc_graph->GetInputs().size());
  asc_op.create_dynamic_output_outputs(1);
  GELOGI("Create fused asc backend op %s for kernel box %s", asc_op_name.c_str(), kernel_box.Name().c_str());
  auto asc_desc = ge::OpDescUtils::GetOpDescFromOperator(asc_op);
  GE_ASSERT_NOTNULL(asc_desc);
  auto fuse_attrs = asc_desc->GetOrCreateAttrsGroup<AutoFuseAttrs>();
  GE_ASSERT_NOTNULL(fuse_attrs);
  GE_ASSERT_NOTNULL(asc_graph->SharedGraph());
  fuse_attrs->SetAscGraph(asc_graph->SharedGraph(), kernel_box.Type());
  fuse_attrs->SetOriginOutputBuffers({anchor});
  fuse_attrs->SetOriginNodes(kernel_box.GetAscendIrNodes());
  const auto buffer_desc = loop::GetBufferDesc(anchor);
  GE_ASSERT_NOTNULL(buffer_desc);
  GE_ASSERT_GRAPH_SUCCESS(asc_desc->UpdateOutputDesc(0, *buffer_desc));
  const auto sym_attr = asc_desc->MutableOutputDesc(0)->GetOrCreateAttrsGroup<SymbolicDescAttr>();
  GE_ASSERT_NOTNULL(sym_attr);
  GE_ASSERT_GRAPH_SUCCESS(
      loop::GetBufferShape(anchor, sym_attr->symbolic_tensor.MutableOriginSymbolShape().MutableDims()));
  ge::ComputeGraphPtr origin_compute_graph = LoweringManager::GetFusedOriginComputeGraph(*fuse_attrs);
  GE_ASSERT_NOTNULL(origin_compute_graph, "Failed to cut fused compute graph for kernel box %s",
                    kernel_box.Name().c_str());
  return asc_desc;
}

void RealizeUnusedBuffers(loop::KernelBox &kernel_box) {
  auto &used_buffers = kernel_box.GetInputAscendBuffers();
  auto &fused_nodes = kernel_box.GetAscendIrNodes();
  const auto rend = fused_nodes.rend();
  for (auto iter = fused_nodes.rbegin(); iter != rend; ++iter) {
    for (const auto &anchor : (*iter)->GetAllInDataAnchors()) {
      auto anchor_src = anchor->GetPeerOutAnchor();
      if (anchor_src == nullptr) {
        continue;  // optional input with no feed
      }
      if (std::find(iter, rend, anchor_src->GetOwnerNode().get()) != rend) {
        continue;  // anchor src is from inner fused nodes
      }
      if (used_buffers.find(anchor_src.get()) != used_buffers.end()) {
        continue;  // anchor src is used by kernel box
      }
      GELOGI("Unused buffer %s after lowering %s", loop::BufferName(anchor_src).c_str(),
             loop::BufferName(kernel_box.TargetBuffer()).c_str());
      loop::GetKernelBox(anchor_src).Realize();
    }
  }
}

std::vector<loop::KernelBox> GetNodeKernelBoxes(const ge::NodePtr &node) {
  std::vector<loop::KernelBox> kernel_boxes;
  for (auto &anchor : node->GetAllOutDataAnchors()) {
    kernel_boxes.push_back(loop::GetKernelBox(anchor));
  }
  return kernel_boxes;
}

bool IsNodeShouldLowering(const ge::NodePtr &node) {
  std::string super_kernel_scope;
  if (ge::AttrUtils::GetStr(node->GetOpDesc(), "_super_kernel_scope", super_kernel_scope)) {
    GELOGI("Skip lowering node %s because it is in super kernel scope %s", node->GetName().c_str(),
           super_kernel_scope.c_str());
    return false;
  }
  return true;
}

bool IsAnyKernelBoxIsExtern(const std::vector<loop::KernelBox> &kernel_boxes) {
  return std::any_of(kernel_boxes.begin(), kernel_boxes.end(),
                     [](const loop::KernelBox &box) { return box.IsExternKernel(); });
}

bool IsAnyKernelBoxOversize(std::vector<loop::KernelBox> &kernel_boxes, const LoweringConfig &config) {
  for (auto &kernel_box : kernel_boxes) {
    if (kernel_box.NumOps() > config.max_loop_ops) {
      GELOGI("Kernel box %s num loop ops %zu > %zu", kernel_box.Name().c_str(), kernel_box.NumOps(),
             config.max_loop_ops);
      return true;
    }
    if (kernel_box.NumLoads() > config.max_loop_loads) {
      GELOGI("Kernel box %s num loads %zu > %zu", kernel_box.Name().c_str(), kernel_box.NumLoads(),
             config.max_loop_loads);
      return true;
    }
  }
  return false;
}

void RealizeKernelBoxesByCategory(const ge::NodePtr &node, std::vector<loop::KernelBox> &kernel_boxes,
                                  const LoweringConfig &config) {
  auto node_realize_reason = WhyRealizeByNodeCategory(node);
  if (!node_realize_reason.empty()) {
    for (auto &kernel_box : kernel_boxes) {
      GELOGI("Realize persistent kernel box %s because node %s %s. loop graph:\n%s", kernel_box.Name().c_str(),
             node->GetName().c_str(), node_realize_reason.c_str(), kernel_box.Readable().c_str());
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
      GELOGI("Realize persistent kernel box %s because %s. loop graph:\n%s", kernel_box.Name().c_str(),
             realize_reason.c_str(), kernel_box.Readable().c_str());
      kernel_box.Realize();
    }
  }
}

graphStatus AddDataEdgesForAscNode(const ge::NodePtr &asc_node, const std::vector<const ge::OutDataAnchor *> &inputs,
                                   ge::OutDataAnchor *origin_output, std::set<const ge::Node *> &used_in_nodes) {
  const auto asc_out_anchor = asc_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(asc_out_anchor);
  for (const auto &dst_anchor : origin_output->GetPeerInDataAnchors()) {
    GELOGD("Replace src of edge %s->%s to %s", loop::BufferName(origin_output).c_str(),
           loop::BufferName(dst_anchor).c_str(), loop::BufferName(asc_out_anchor).c_str());
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(origin_output->shared_from_this(), dst_anchor));
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(asc_out_anchor, dst_anchor));
  }

  for (size_t i = 0U; i < inputs.size(); i++) {
    const auto ascend_out = const_cast<ge::OutDataAnchor *>(inputs[i]);
    GE_ASSERT_NOTNULL(ascend_out);
    used_in_nodes.insert(ascend_out->GetOwnerNode().get());
    auto asc_input_anchor = asc_node->GetInDataAnchor(static_cast<int32_t>(i));
    GELOGD("Add new data edge %s->%s", loop::BufferName(ascend_out).c_str(),
           loop::BufferName(asc_input_anchor).c_str());
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(ascend_out->shared_from_this(), asc_input_anchor));
  }
  return GRAPH_SUCCESS;
}

graphStatus LowerConcat(const NodePtr &node) {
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
  GE_WARN_ASSERT(concat_dim >= 0, "Concat dim %ld must >= 0", concat_dim);

  std::vector<InDataAnchorPtr> inputs;
  int64_t input_index = 0;
  for (const auto &in_anchor : node->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(in_anchor);
    if ((concat_dim_tensor_index != -1L) && (input_index++ == concat_dim_tensor_index)) {
      continue;
    }
    loop::GetKernelBox(in_anchor->GetPeerOutAnchor()).Realize();
    inputs.emplace_back(in_anchor);
  }
  loop::StoreConcat(node->GetOutDataAnchor(0), inputs, static_cast<size_t>(concat_dim));
  return GRAPH_SUCCESS;
}
}  // namespace

graphStatus LoweringManager::Lowering(const ge::NodePtr &node) {
  GE_ASSERT_NOTNULL(node);
  GELOGD("Start lowering node %s(%s)", node->GetTypePtr(), node->GetNamePtr());
  return Instance().LowerImpl(node);
}

ge::ComputeGraphPtr LoweringManager::GetFusedOriginComputeGraph(const AutoFuseAttrs &attrs) {
  GE_ASSERT_NOTNULL(attrs.GetAscGraph());
  std::string name = attrs.GetAscGraph()->GetName() + "_origin";
  GELOGI("Cut origin compute graph %s for asc graph %s", name.c_str(), attrs.GetAscGraph()->GetName().c_str());
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(name);
  std::map<const ge::OutDataAnchor *, ge::OutDataAnchorPtr> origin_to_replaced;
  std::set<const ge::Node *> origin_ge_node;
  for (auto &node : attrs.GetOriginNodes()) {
    origin_ge_node.insert(node);
  }
  for (auto &node : origin_ge_node) {
    GE_ASSERT_NOTNULL(node);
    GELOGD("Copy node %s to graph %s", node->GetName().c_str(), name.c_str());
    for (uint32_t i = 0U; i < node->GetAllInDataAnchorsSize(); i++) {
      auto origin_input = node->GetInDataAnchor(static_cast<int32_t>(i));
      auto peer_out = origin_input->GetPeerOutAnchor().get();
      if (peer_out == nullptr) {
        continue;
      }
      auto iter = origin_to_replaced.find(origin_input->GetPeerOutAnchor().get());
      if (iter == origin_to_replaced.end()) {
        GE_ASSERT_NOTNULL(peer_out->GetOwnerNode());
        GE_ASSERT_NOTNULL(peer_out->GetOwnerNode()->GetOpDesc());
        GELOGD("Graph %s add data for source %s", name.c_str(), peer_out->GetOwnerNode()->GetName().c_str());
        const auto op_desc = std::make_shared<ge::OpDesc>(loop::BufferName(peer_out), ge::DATA);
        op_desc->AddOutputDesc(peer_out->GetOwnerNode()->GetOpDesc()->GetOutputDesc(peer_out->GetIdx()));
        ge::NodePtr data = graph->AddNode(op_desc);
        origin_to_replaced[peer_out] = data->GetOutDataAnchor(0);
      }
    }
    const auto copied = graph->AddNode(ge::GraphUtils::CopyOpDesc(node->GetOpDesc()));
    for (uint32_t i = 0U; i < node->GetAllInDataAnchorsSize(); i++) {
      auto copied_input = copied->GetInDataAnchor(static_cast<int32_t>(i));
      auto origin_input = node->GetInDataAnchor(static_cast<int32_t>(i));
      auto peer_out = origin_input->GetPeerOutAnchor().get();
      if (peer_out != nullptr) {
        GELOGD("Graph %s add edge %s->%s", name.c_str(), loop::BufferName(peer_out).c_str(),
               loop::BufferName(copied_input).c_str());
        GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(origin_to_replaced[peer_out], copied_input));
      }
    }
    for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); i++) {
      origin_to_replaced[node->GetOutDataAnchor(static_cast<int32_t>(i)).get()] =
          copied->GetOutDataAnchor(static_cast<int32_t>(i));
    }
  }
  for (auto target_buffer : attrs.GetOriginOutputBuffers()) {
    auto iter = origin_to_replaced.find(target_buffer);
    GE_ASSERT(iter != origin_to_replaced.end());
    auto desc = std::make_shared<ge::OpDesc>(loop::BufferName(target_buffer), ge::NETOUTPUT);
    desc->AddInputDesc(ge::GeTensorDesc());
    const auto net_output = graph->AddNode(desc);
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(iter->second, net_output->GetInDataAnchor(0)));
  }
  GE_DUMP(graph, "After reconstruct graph");
  return graph;
}

graphStatus LoweringManager::FusedLoopToAscBackendOp(const ge::ComputeGraphPtr &graph, const AscBackendFuseConfig &config) {
  GE_ASSERT_NOTNULL(graph);
  GELOGI("Start fuse lowered graph %s to AscendC IR", graph->GetName().c_str());
  std::map<const ge::OutDataAnchor *, ge::OutDataAnchor *> ascend_out_to_asc_out;
  for (auto &node : graph->GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    std::vector<loop::KernelBox> kernel_boxes = GetRealizedKernelBoxes(node, config);
    ge::NodePtr expect_position = node;  // Start position for Asc op
    for (auto &kernel_box : kernel_boxes) {
      auto *target_buffer = const_cast<ge::OutDataAnchor *>(kernel_box.TargetBuffer());
      GE_ASSERT_NOTNULL(target_buffer);
      std::vector<const ge::OutDataAnchor *> inputs;
      auto asc_node = graph->InsertNode(expect_position, BuildOpDescForKernelBox(kernel_box, inputs));
      if (asc_node == nullptr) {  // Maybe trigger by unsupported asc dtype, we never failed lowering
        GELOGW("Drop kernel box %s for buffer %s as failed to build AscendC IR node", kernel_box.Name().c_str(),
               loop::BufferName(target_buffer).c_str());
        continue;
      }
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

      std::set<ge::NodePtr> unused_in_nodes;
      GE_ASSERT_GRAPH_SUCCESS(GetUnusedInNodes(kernel_box, used_in_nodes, unused_in_nodes));
      for (auto &ctl_node : unused_in_nodes) {
        GELOGI("Unused input %s(\"%s\") after lowering %s, add control edge to asc node %s", ctl_node->GetTypePtr(),
               ctl_node->GetNamePtr(), kernel_box.Name().c_str(), asc_node->GetName().c_str());
        GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(ctl_node->GetOutControlAnchor(), asc_node->GetInControlAnchor()));
      }
      GE_ASSERT_GRAPH_SUCCESS(MoveControlEdges(node, asc_node));
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus LoweringManager::LiftingOneNodeAscBackendOp(const ge::ComputeGraphPtr &graph) {
  GE_ASSERT_NOTNULL(graph);
  std::map<ge::NodePtr, std::vector<ge::NodePtr>> node_maybe_lifting_outputs;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetType() != "AscBackend") {
      continue;
    }
    auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
    if (fuse_attrs == nullptr) {
      GELOGD("Skip lifting node %s as no autofuse attrs", node->GetName().c_str());
      continue;
    }
    static constexpr size_t kMinComputeNodes = 2U;
    if (fuse_attrs->GetOriginNodes().size() >= kMinComputeNodes) {
      GELOGD("Skip lifting node %s as num fused nodes num %zu >= %zu", node->GetName().c_str(),
             fuse_attrs->GetOriginNodes().size(), kMinComputeNodes);
      continue;
    }
    if (fuse_attrs->GetOriginOutputBuffers().size() > 1U) {
      GELOGD("Skip lifting node %s as num origin output anchors %zu > 1", node->GetName().c_str(),
             fuse_attrs->GetOriginOutputBuffers().size());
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
               loop::StrJoin(maybe_lifting, [](const ge::NodePtr &n) { return n->GetName(); }).c_str(),
               fuse_attrs->GetOriginNodes().size(), kMinComputeNodes,
               loop::StrJoin(fuse_attrs->GetOriginNodes(), [](const ge::Node *n) {
                 return n->GetType() + "(" + n->GetName() + ")";
               }).c_str());
        GE_ASSERT_GRAPH_SUCCESS(LiftingAscBackendOps(maybe_lifting));
        maybe_lifting.clear();
      }
      continue;
    }

    GELOGI("Lift AscBackend node %s as num fused nodes %zu < %zu [%s]", node->GetName().c_str(),
           fuse_attrs->GetOriginNodes().size(), kMinComputeNodes,
           loop::StrJoin(fuse_attrs->GetOriginNodes(), [](const ge::Node *n) {
             return n->GetType() + "(" + n->GetName() + ")";
           }).c_str());
    GE_ASSERT_GRAPH_SUCCESS(LiftingAscBackendOp(node));
  }
  return GRAPH_SUCCESS;
}

graphStatus LoweringManager::SetDataDumpAttrForAscBc(ge::NodePtr &node) {
  auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
  std::vector<const ge::Node *> original_nodes;
  std::set<const ge::Node *> original_nodes_set;
  for (const ge::Node * ge_node : fuse_attrs->GetOriginNodes()) {
    original_nodes_set.insert(ge_node);
  }
  for (auto ge_node : original_nodes_set) {
    original_nodes.emplace_back(ge_node);
  }
  std::vector<std::string> original_names;
  std::vector<std::string> original_types;
  for (const ge::Node * ge_node : original_nodes) {
    std::vector<std::string> origin_op_names;
    std::vector<std::string> origin_op_types;
    ge::OpDescPtr op_desc = ge_node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    bool is_has_attr = ge::AttrUtils::GetListStr(op_desc, ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, origin_op_names);
    ge::AttrUtils::GetListStr(op_desc, ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_op_types);
    if (is_has_attr) {
      if (!origin_op_names.empty()) {
        for (auto &node_name : origin_op_names) {
          if (!node_name.empty()) {
            original_names.push_back(node_name);
          }
        }
      }
      if (!origin_op_types.empty()) {
        for (auto &node_type : origin_op_types) {
          if (!node_type.empty()) {
            original_types.push_back(node_type);
          }
        }
      }
    } else {
      original_names.push_back(op_desc->GetName());
      original_types.push_back(op_desc->GetType());
    }
  }
  GE_ASSERT_TRUE(ge::AttrUtils::SetListStr(node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, original_names),
                 "Fail to set ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES fail.");
  GE_ASSERT_TRUE(ge::AttrUtils::SetListStr(node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, original_types),
                 "Fail to set ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES fail.");

  bool is_multi_op = false;
  for (const ge::Node *ge_node : original_nodes) {
    if (ge::AttrUtils::GetBool(ge_node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_IS_MULTIOP, is_multi_op)) {
      (void) ge::AttrUtils::SetBool(node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_IS_MULTIOP, is_multi_op);
      break;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus LoweringManager::DfxForAscBackendOp(const ge::ComputeGraphPtr &graph) {
  GE_ASSERT_NOTNULL(graph);
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetType() != "AscBackend") {
      continue;
    }
    auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
    if (fuse_attrs == nullptr) {
      continue;
    }
    // Reconstruct the original computation graph structure
    ge::ComputeGraphPtr origin_compute_graph = GetFusedOriginComputeGraph(*fuse_attrs);
    GE_ASSERT_NOTNULL(origin_compute_graph, "Failed to reconstruct original compute graph for ascBackend node");
    // set data dump attr for ascbackend node
    GE_ASSERT_SUCCESS(SetDataDumpAttrForAscBc(node));
  }
  return ge::SUCCESS;
}

bool LoweringManager::IsLoweringRegistered(const std::string &op_type) const {
  return lowerings_.find(op_type) != lowerings_.end();
}

void LoweringManager::Register(const std::string &op_type, const std::function<graphStatus(const ge::NodePtr &)> &lower) {
  Instance().RegisterImpl(op_type, lower);
}

LoweringManager &LoweringManager::Instance() {
  static LoweringManager instance;
  return instance;
}

void LoweringManager::RegisterImpl(const std::string &op_type,
                                   const std::function<graphStatus(const ge::NodePtr &)> &lower) {
  lowerings_[op_type] = lower;
}

graphStatus LoweringManager::LowerImpl(const ge::NodePtr &node) {
  auto op_type = node->GetType();
  auto iter = lowerings_.find(op_type);
  if (iter == lowerings_.end()) {
    GELOGD("No lowering registered for op %s", op_type.c_str());
    return FallbackLowering(node);
  }
  return iter->second(node);
}

graphStatus LoweringManager::LoweringGraph(const ge::ComputeGraphPtr &graph, const LoweringConfig &config) {
  GE_ASSERT_NOTNULL(graph);
  GELOGI("Start lowering graph %s", graph->GetName().c_str());
  for (auto &node : graph->GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    GE_ASSERT_NOTNULL(node->GetOpDesc());
    if (!IsNodeShouldLowering(node) || Lowering(node) != GRAPH_SUCCESS) {
      GELOGI("Fallback lowering for node %s", node->GetName().c_str());
      (void)FallbackLowering(node);
      continue;
    }
    std::vector<loop::KernelBox> kernel_boxes = GetNodeKernelBoxes(node);
    // Fallback just like realize all output kernel box persistent if any kernel box is invalid
    if (IsAnyKernelBoxIsExtern(kernel_boxes)) {
      GELOGI("Fallback lowering for node %s as has external kernel box", node->GetName().c_str());
      FallbackLowering(node);  // Run origin ascend ir kernel
      continue;
    }

    if (IsAnyKernelBoxOversize(kernel_boxes, config)) {
      GELOGI("Try re-lowering for node %s after realize inputs as kernel box is oversize", node->GetName().c_str());
      if (RealizeInputsAndLowering(node) != GRAPH_SUCCESS) {
        GELOGI("Fallback lowering for node %s as lowered failed after realize inputs", node->GetName().c_str());
        (void)FallbackLowering(node);
        continue;
      }
      kernel_boxes = GetNodeKernelBoxes(node);
      if (IsAnyKernelBoxOversize(kernel_boxes, config)) {
        GELOGI("Fallback lowering for node %s as kernel box oversize after realize inputs", node->GetName().c_str());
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

graphStatus LoweringManager::LoweringGraphToAscBackend(const ge::ComputeGraphPtr &graph, const LoweringConfig &config,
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
  broadcasted.resize(max_rank, ge::Symbol(1));
  for (size_t current_dim = max_rank; current_dim > 0U; --current_dim) {
    size_t idx = current_dim - 1U;
    for (const auto &index : indices) {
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

graphStatus LowerPointwise(const ge::NodePtr &node,
                           const std::function<loop::LoopVar(const std::vector<loop::LoopVar> &)> &kernel) {
  std::vector<loop::Index> indices;
  std::vector<ge::DataType> dtypes;
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    auto src = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(src);
    auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    auto sym_attr = desc->GetAttrsGroup<ge::SymbolicDescAttr>();
    GE_WARN_ASSERT(sym_attr != nullptr, "No symbolic desc attr for node %s", node->GetName().c_str());
    indices.emplace_back(sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims());
    dtypes.emplace_back(desc->GetDataType());
  }

  std::vector<loop::LoopVar> vars;
  if (dtypes.size() > 1U) {
    loop::Index broadcasted;
    GE_WARN_ASSERT(  // todo: 添加类型提升支持，当前对输入类型不一致的场景不进行Lowering融合
        std::all_of(dtypes.begin(), dtypes.end(), [&dtypes](ge::DataType dtype) { return dtype == dtypes[0]; }),
        "Lowering dtype promote is not support now, fallback lowering node %s", node->GetName().c_str());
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

graphStatus GetReduceDims(const ge::NodePtr &node, std::vector<int64_t> &reduce_axes, const std::string &input = "axes",
                          const std::string &attr = "axes") {
  size_t num_inputs = node->GetAllInDataAnchorsSize();
  if (num_inputs == 1U) {
    GE_WARN_ASSERT(ge::AttrUtils::GetListInt(node->GetOpDesc(), attr, reduce_axes));
    return GRAPH_SUCCESS;
  }
  GE_ASSERT(num_inputs == 2U);
  const auto op = ge::OpDescUtils::CreateOperatorFromNode(node);
  ge::Tensor axes_tensor;
  if (op.GetInputConstData(input.c_str(), axes_tensor) != ge::SUCCESS) {
    GELOGI("Force skip lowering node %s %s as failed to get axes", node->GetNamePtr(), node->GetTypePtr());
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

graphStatus LowerReduction(const ge::NodePtr &node, loop::ReduceType reduce_type) {
  std::vector<int64_t> reduce_axes;
  GE_WARN_ASSERT(GetReduceDims(node, reduce_axes) == GRAPH_SUCCESS);
  GE_WARN_ASSERT(reduce_axes.size() == 1U, "Only support reduce sum with one axis now");
  const int64_t axis = reduce_axes[0];

  auto reduce_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(reduce_anchor);

  auto src = reduce_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src);
  auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
  GE_ASSERT_NOTNULL(desc);
  auto sym_attr = desc->GetAttrsGroup<ge::SymbolicDescAttr>();
  GE_WARN_ASSERT(sym_attr != nullptr, "No symbolic desc attr for node %s", node->GetName().c_str());
  const auto &src_dims = sym_attr->symbolic_tensor.GetOriginSymbolShape().GetDims();
  GE_WARN_ASSERT(axis >= 0 && static_cast<size_t>(axis) < src_dims.size(),
                 "Reduce axis %ld must >=0 and within rank %zu", axis, src_dims.size());

  auto out_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_anchor);

  (void)loop::StoreReduction(reduce_type, out_anchor, loop::Load(reduce_anchor), src_dims, {static_cast<size_t>(axis)});

  return GRAPH_SUCCESS;
}

REGISTER_POINTWISE_LOWER(Add, loop::Add);
REGISTER_POINTWISE_LOWER(Log, loop::Log);
REGISTER_POINTWISE_LOWER(Div, loop::Div);
REGISTER_POINTWISE_LOWER(Exp, loop::Exp);
REGISTER_POINTWISE_LOWER(Abs, loop::Abs);
REGISTER_POINTWISE_LOWER(Mul, loop::Mul);
REGISTER_POINTWISE_LOWER(IsNan, loop::IsNan);
REGISTER_POINTWISE_LOWER(Rsqrt, loop::Rsqrt);
REGISTER_POINTWISE_LOWER(Sigmoid, loop::Sigmoid);
REGISTER_POINTWISE_LOWER(Sign, loop::Sign);
REGISTER_POINTWISE_LOWER(Select, loop::Where);
REGISTER_POINTWISE_LOWER(LogicalAnd, loop::LogicalAnd);
REGISTER_POINTWISE_LOWER(LogicalOr, loop::LogicalOr);
REGISTER_POINTWISE_LOWER(LessEqual, loop::Le);
REGISTER_POINTWISE_LOWER(LogicalNot, loop::LogicalNot);
REGISTER_POINTWISE_LOWER(Neg, loop::Neg);
REGISTER_POINTWISE_LOWER(Sqrt, loop::Sqrt);
REGISTER_POINTWISE_LOWER(Sub, loop::Sub);
REGISTER_POINTWISE_LOWER(RealDiv, loop::TrueDiv);
REGISTER_POINTWISE_LOWER(Equal, loop::Eq);
REGISTER_POINTWISE_LOWER(NotEqual, loop::Ne);
REGISTER_POINTWISE_LOWER(Greater, loop::Gt);
REGISTER_POINTWISE_LOWER(Maximum, loop::Maximum);
REGISTER_POINTWISE_LOWER(Minimum, loop::Minimum);
REGISTER_POINTWISE_LOWER(Relu, loop::Relu);
REGISTER_POINTWISE_LOWER(Tanh, loop::Tanh);

REGISTER_REDUCTION_LOWER(ReduceSum, loop::ReduceType::kSum);
REGISTER_REDUCTION_LOWER(ReduceSumD, loop::ReduceType::kSum);
REGISTER_REDUCTION_LOWER(ReduceMean, loop::ReduceType::kMean);
REGISTER_REDUCTION_LOWER(ReduceMeanD, loop::ReduceType::kMean);
REGISTER_REDUCTION_LOWER(ReduceMax, loop::ReduceType::kMax);
REGISTER_REDUCTION_LOWER(ReduceMaxD, loop::ReduceType::kMax);
REGISTER_REDUCTION_LOWER(ReduceMin, loop::ReduceType::kMin);
REGISTER_REDUCTION_LOWER(ReduceMinD, loop::ReduceType::kMin);

REGISTER_LOWERING_WITH_EXISTED(Concat, LowerConcat);
REGISTER_LOWERING_WITH_EXISTED(ConcatD, LowerConcat);
REGISTER_LOWERING_WITH_EXISTED(ConcatV2, LowerConcat);
REGISTER_LOWERING_WITH_EXISTED(ConcatV2D, LowerConcat);

REGISTER_LOWERING(BiasAdd) {
    std::vector<ge::Expression> dims;
    auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(src);
    GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);
    std::string data_format;
    GE_ASSERT(ge::AttrUtils::GetStr(node->GetOpDesc(), "data_format", data_format));

    int32_t offset = -1;
    if (data_format == "NHWC") {
      offset = dims.size() - 3;
    } else if (data_format == "NCHW") {
      offset = dims.size() - 1;
    } else {
      GELOGI("biasAdd data format can only be NHCW or NCHW.");
      return GRAPH_FAILED;
    }

    std::vector<loop::BroadcastOp::DimKind> status;
    status.resize(dims.size(), loop::BroadcastOp::DimKind::kNewAxis);
    status[offset] = loop::BroadcastOp::DimKind::kNormal;
    std::vector<loop::LoopVar> vars = {loop::Load(node->GetInDataAnchor(0)),
          loop::Broadcast(loop::Load(node->GetInDataAnchor(1)), status)};
    auto out_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(out_anchor);
    (void)loop::Store(out_anchor, loop::Add(vars));
    return GRAPH_SUCCESS;
}

REGISTER_LOWERING(ZerosLike) {
    auto src = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(src);
    auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
    GE_ASSERT_NOTNULL(desc);
    auto dtype = desc->GetDataType();
    std::vector<ge::Expression> dims;
    GE_WARN_ASSERT(loop::GetBufferShape(src, dims) == GRAPH_SUCCESS);

    loop::LoopVar scalar_var = loop::Scalar("0", dtype);
    std::vector<loop::BroadcastOp::DimKind> status(dims.size(), loop::BroadcastOp::DimKind::kNewAxis);
    status.resize(dims.size(), loop::BroadcastOp::DimKind::kNewAxis);
    (void)loop::Store(node->GetOutDataAnchor(0), loop::Broadcast(scalar_var, status));
    return GRAPH_SUCCESS;
}

REGISTER_LOWERING(AddN) {
    loop::Index broadcasted;
    std::vector<loop::Index> indices;
    for (auto &in_anchor : node->GetAllInDataAnchors()) {
      auto src = in_anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(src);
      auto desc = src->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src->GetIdx());
      GE_ASSERT_NOTNULL(desc);
      auto sym_attr = desc->GetAttrsGroup<ge::SymbolicDescAttr>();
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
    loop::Store(node->GetOutDataAnchor(0), loop::Cast(x, static_cast<ge::DataType>(data_type)));
    return GRAPH_SUCCESS;
}
}  // namespace ge
